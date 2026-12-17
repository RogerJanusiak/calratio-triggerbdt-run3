import awkward as ak
import numpy as np
import uproot
from servicex import Sample

from func_adl_servicex_xaodr25 import FuncADLQueryPHYS
from func_adl_servicex_xaodr25.trigger import tdt_chain_fired

from calratiotriggerbdt.core.config import FetchConfig, parse_dataset
from calratiotriggerbdt.core.event_query import MIN_JET_PT_GEV, TRACK_JET_DR_CUT, build_event_query
from calratiotriggerbdt.core.query import deliver_all, servicex_dataset, servicex_name, tdt_jet_passed


def get_full_query(config: FetchConfig, is_signal: bool = False):
    return build_event_query(config, is_signal, scoring=True)


def dataset_name(index: int, tag: str, input_format: str) -> str:
    return servicex_name(f"{index:04d}_{tag}", input_format, step="test")


def build_samples(config: FetchConfig) -> list[Sample]:
    samples = []
    for i, (dataset, is_signal) in enumerate(config.datasets(), 1):
        info = parse_dataset(dataset, is_signal)
        samples.append(
            Sample(
                Name=dataset_name(i, info.tag, config.input_format),
                Dataset=servicex_dataset(dataset, config),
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
    jet_container = config.containers.jets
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
        if config.input_format == "daod":
            query = FuncADLQueryPHYS().Select(lambda e: {
                "weight": e.EventInfo("EventInfo").mcEventWeight(0),
                "passed": tdt_chain_fired(trigger),
            })
        else:
            query = FuncADLQueryPHYS().Select(lambda e: {
                "weight": e.EventInfo("EventInfo").mcEventWeight(0),
                "passed": e.Jets(jet_container, calibrate=False)
                    .Where(lambda j: j.pt() / 1000.0 >= MIN_JET_PT_GEV)
                    .Where(lambda j: tdt_jet_passed(trigger, j, jet_container)).Count() > 0,
            })
        sample = Sample(
            Name=servicex_name(str(index), config.input_format, step="preselection"),
            Dataset=servicex_dataset(dataset, config),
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
    results = deliver_all(build_samples(config), config)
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
