from calratiotriggerbdt import __version__

from unittest.mock import patch

import numpy as np

from calratiotriggerbdt.core.config import FetchConfig, load_study_config
from calratiotriggerbdt.fetch.query import build_sample
import calratiotriggerbdt.test.queries as queries


def test_legacy_scoring_files_use_fallback_only_for_missing_efficiencies(tmp_path):
    import uproot

    output = tmp_path / "weights.root"
    with uproot.recreate(output) as handle:
        tree = handle.mktree("atlas_xaod_tree", {"weight": "float64", "passed": "bool"})
        tree.extend({"weight": np.array([3., 2., -1.]), "passed": np.array([True, False, True])})
    cfg = FetchConfig(background=["user.test:known", "user.test:unknown"], results_preselection_efficiencies={"user.test:known": 0.1})
    cfg.file_lists["user.test:unknown"] = ["training.root"]
    legacy = tmp_path / "selected_only.root"
    with uproot.recreate(legacy) as handle:
        handle.mktree("atlas_xaod_tree", {"mcEventWeight": "float64"})
    scoring_files = dict.fromkeys(cfg.background, [legacy])
    with patch.object(queries, "deliver_all", return_value={f"run3_triggerbdt_AOD_{__version__}_preselection_1": [output]}) as deliver:
        assert queries.background_preselection_efficiencies(cfg, scoring_files) == {"user.test:known": 0.1, "user.test:unknown": 0.5}
    samples, _ = deliver.call_args.args
    assert samples[0].Name == f"run3_triggerbdt_AOD_{__version__}_preselection_1"
    assert [s.Dataset.dataset for s in samples] == ["user.test:unknown"]
    assert samples[0].Dataset.num_files is None
    selection = samples[0].Query.generate_selection_string()
    for expected in (cfg.active_trigger, cfg.containers.jets, "mcEventWeight", "tdt_jet_passed", "30.0"):
        assert expected in selection
    assert deliver.call_args.kwargs["fail_if_incomplete"]


def test_scoring_sample_names_have_run3_triggerbdt_prefix():
    config = FetchConfig(signal=["mc:mc.mH125_mS55_ct5320"], background=["mc:mc.801167.JZ2"])
    samples = queries.build_samples(config)
    assert [sample.Name for sample in samples] == [
        f"run3_triggerbdt_AOD_{__version__}_test_0001_mH125_mS55_ct5320",
        f"run3_triggerbdt_AOD_{__version__}_test_0002_JZ2",
    ]


def test_aod_fetch_stays_pinned_while_scoring_requests_full_rucio_datasets():
    config = load_study_config(None, False)
    config.signal = config.signal[:1]
    full = queries.build_samples(config)
    limited = queries.build_samples(config, all_events=False)
    for i, (did, signal) in enumerate(config.datasets()):
        limit = [2, 24, 4][i]
        assert full[i].Dataset.dataset == limited[i].Dataset.dataset == did
        assert full[i].Dataset.num_files is None
        assert limited[i].Dataset.num_files == limit
        fetch = build_sample(str(i), did, signal, config)
        assert fetch.Dataset.files == config.file_lists[did][:limit]
