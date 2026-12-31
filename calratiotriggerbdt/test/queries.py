import awkward as ak
import numpy as np
import uproot
from servicex import Sample, dataset as sx_dataset

from calratiotriggerbdt.core.config import FetchConfig, parse_dataset
from calratiotriggerbdt.core.events import MIN_JET_PT_GEV, TRACK_JET_DR_CUT, event_decisions, event_query
from calratiotriggerbdt.core.query import deliver_all, servicex_name


def get_full_query(config: FetchConfig, is_signal: bool = False):
    if not config.active_trigger:
        raise ValueError("Run 3 scoring requires a trigger")
    return event_query(config, is_signal, scoring=True)


def dataset_name(index: int, tag: str, input_format: str) -> str:
    return servicex_name(f"{index:04d}_{tag}", input_format, step="test")


def scoring_file_limit(config: FetchConfig, dataset: str, all_events: bool):
    """Only limited runs apply file caps."""
    return None if all_events else config.num_files_for(dataset)


def build_samples(config: FetchConfig, *, all_events: bool = True) -> list[Sample]:
    samples = []
    for i, (dataset, is_signal) in enumerate(config.datasets(), 1):
        info = parse_dataset(dataset, is_signal)
        samples.append(
            Sample(
                Name=dataset_name(i, info.tag, config.input_format),
                Dataset=sx_dataset.Rucio(dataset, num_files=scoring_file_limit(config, dataset, all_events)),
                Query=get_full_query(config, info.is_signal),
            )
        )
    return samples


def _weighted_efficiency(files, dataset, weight_branch, pass_branch):
    total = selected = 0.0
    for file in sorted(set(files), key=str):
        with uproot.open(file) as handle:
            tree = handle["atlas_xaod_tree"]
            if pass_branch not in tree:
                # Legacy scoring files contain only selected events.
                return None
            for batch in tree.iterate([weight_branch, pass_branch], library="np"):
                weights = batch[weight_branch]
                total += weights.sum(dtype=np.float64)
                selected += weights[batch[pass_branch].astype(bool)].sum(dtype=np.float64)
    if total <= 0:
        raise ValueError(f"No positive preselection denominator for {dataset}")
    return selected / total


def background_preselection_efficiencies(config: FetchConfig, scoring_files: dict) -> dict[str, float]:
    """Measure the selected fraction of generator weight before the held-out window."""
    trigger = config.active_trigger
    if not trigger:
        return dict.fromkeys(scoring_files, 1.0)

    efficiencies = {}
    missing = []
    for index, dataset in enumerate(config.background):
        if dataset not in scoring_files:
            continue
        if dataset in config.results_preselection_efficiencies:
            efficiencies[dataset] = float(config.results_preselection_efficiencies[dataset])
            continue
        efficiency = _weighted_efficiency(scoring_files[dataset], dataset, "mcEventWeight", "passedPreselection")
        if efficiency is not None:
            efficiencies[dataset] = efficiency
            continue
        query = event_decisions(config).Select(lambda d: {
            "weight": d["event"].EventInfo("EventInfo").mcEventWeight(0),
            "passed": d["passed"],
        })
        sample = Sample(
            Name=servicex_name(str(index), config.input_format, step="preselection"),
            Dataset=sx_dataset.Rucio(dataset),
            Query=query,
        )
        missing.append((dataset, sample))

    if missing:
        print(f"Measuring preselection efficiency for {len(missing)} background dataset(s) with ServiceX")
        delivered = deliver_all([s for _, s in missing], config, fail_if_incomplete=True, progress_bar="none")
        for dataset, sample in missing:
            efficiencies[dataset] = _weighted_efficiency(delivered[sample.Name], dataset, "weight", "passed")

    for dataset, efficiency in efficiencies.items():
        if not 0 <= efficiency <= 1:
            raise ValueError(f"Invalid weighted preselection efficiency {efficiency} for {dataset}")
    return efficiencies


def iter_data(config: FetchConfig, all_events: bool = True, on_dataset=None):
    results = deliver_all(build_samples(config, all_events=all_events), config)
    from calratiotriggerbdt.test.split import heldout_files, selected_batches

    for i, (dataset, is_signal) in enumerate(config.datasets(), 1):
        info = parse_dataset(dataset, is_signal)
        name = dataset_name(i, info.tag, config.input_format)
        if on_dataset is not None:
            on_dataset(name)
        batches = [rows for file, entries in heldout_files(results[name], config.output_dir, dataset, all_events)
                   for rows in selected_batches(file, entries)]
        if batches:
            rows = ak.concatenate(batches)
            rows = ak.with_field(rows, info.dsid, "dsid")
            yield is_signal, ak.with_field(rows, info.tag, "tag")
