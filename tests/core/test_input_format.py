import pytest

from calratiotriggerbdt.core.config import FetchConfig


def test_default_is_aod():
    c = FetchConfig().containers
    assert c == FetchConfig(input_format="aod").containers
    assert c.llps == "TruthParticles"


def test_aod_uses_hlt_containers():
    c = FetchConfig(input_format="AOD").containers
    assert c.jets == "HLT_AntiKt4EMTopoJets_subjesIS"
    assert c.tracks == "HLT_IDTrack_FS_FTF"


def test_jet_container_override():
    assert FetchConfig(input_format="aod", jet_container="X").containers.jets == "X"


def test_bad_format():
    with pytest.raises(ValueError):
        FetchConfig(input_format="raw")


def test_trigger_defaults_and_opt_out():
    assert FetchConfig(input_format="daod").active_trigger == "L1_jJ160"
    assert FetchConfig(input_format="daod", trigger=None).active_trigger is None
    assert FetchConfig(input_format="aod").active_trigger == "HLT_j0_L1jJ160"
    assert FetchConfig(input_format="aod", trigger=None).active_trigger is None


def test_queries_build_for_both_formats():
    from calratiotriggerbdt.fetch.query import build_query
    from calratiotriggerbdt.test.queries import get_full_query

    for fmt in ("daod", "aod"):
        for sig in (True, False):
            cfg = FetchConfig(input_format=fmt)
            fetch = build_query(cfg, sig).generate_selection_string()
            score = get_full_query(cfg, sig).generate_selection_string()
            for query in (fetch, score):
                assert cfg.active_trigger in query
                assert ("tdt_chain_fired" in query) == (fmt == "daod")
                assert ("tdt_jet_passed" in query) == (fmt == "aod")
            assert "(call Where " in fetch  # training preselection discards failing events
            assert "(call Where " not in score
            assert "passedPreselection" in score
            assert "0.41" not in fetch and "0.41" in score


@pytest.mark.parametrize("is_signal", [True, False])
def test_daod_scoring_gates_objects_without_dropping_events(is_signal):
    from calratiotriggerbdt.test.queries import get_full_query

    cfg = FetchConfig(input_format="daod")
    selection = get_full_query(cfg, is_signal).generate_selection_string()
    assert "(call Where " not in selection  # no top-level event filter
    assert "(attr e 'passed_l1')" in selection
    for field in ("jets", "tracks", "truth_jets"):
        assert f"(attr (attr e '{field}') 'Where')" in selection
    assert ("(attr (attr e 'llps') 'Where')" in selection) == is_signal
    assert "0.41" in selection  # the track cone stays in the scoring query
    assert "'passedPreselection'" in selection
    assert "'mcEventWeight'" in selection


def test_missing_width_becomes_nan():
    import awkward as ak
    import numpy as np
    from calratiotriggerbdt.core.config import MISSING_JET_WIDTH
    from calratiotriggerbdt.core.processing import build_jets

    chunk = ak.Array({"jet_pt": [[40.0]], "jet_eta": [[0.1]], "jet_phi": [[0.2]],
                      "jet_timing": [[1.0]], "jet_width": [[MISSING_JET_WIDTH]], "jet_emf": [[0.1]]})
    assert np.isnan(ak.to_numpy(ak.flatten(build_jets(chunk).width))[0])


@pytest.mark.parametrize("input_format", ["aod", "daod"])
@pytest.mark.parametrize("is_signal", [True, False])
def test_queries_only_request_available_and_used_truth(input_format, is_signal):
    from calratiotriggerbdt.fetch.query import build_query
    from calratiotriggerbdt.test.queries import get_full_query

    cfg = FetchConfig(input_format=input_format)
    for build in (build_query, get_full_query):
        selection = build(cfg, is_signal).generate_selection_string()
        assert ("AntiKt4TruthJets" in selection) == (input_format == "daod")
        assert ("truth_jet_pt" in selection) == (input_format == "daod")
        assert (cfg.containers.llps in selection) == is_signal
        assert ("llp_Lxy" in selection) == is_signal
        assert "llp_Lz" not in selection


def test_daod_selects_offline_samples_without_aod_file_lists():
    from calratiotriggerbdt.core.config import load_study_config

    config = load_study_config(None, True)
    assert config.active_trigger == "L1_jJ160"
    assert config.signal and config.background
    assert all(".deriv.DAOD_LLP1." in did for did, _ in config.datasets())
    assert not config.file_lists
    assert [did.split("_jj_")[1].split(".")[0] for did in config.background] == ["JZ2", "JZ3"]
    assert set(config.background_xsec) == {801167, 801168}
    assert set(config.num_files_overrides) <= set(config.signal + config.background)
    assert load_study_config(None, False).file_lists


def test_daod_matches_aod_signal_points_and_background_slices():
    from calratiotriggerbdt.core.config import load_study_config, parse_dataset

    aod = load_study_config(None, False)
    daod = load_study_config(None, True)
    assert all("_s4159_" in did for did in daod.signal)
    assert len({parse_dataset(did, True).tag for did in daod.signal}) == 14
    assert [(parse_dataset(did, sig).tag, sig) for did, sig in daod.datasets()] == [
        (parse_dataset(did, sig).tag, sig) for did, sig in aod.datasets()
    ]


def test_daod_rejects_explicit_aod_sample_list():
    import typer
    from calratiotriggerbdt.core.config import DEFAULT_CONFIG_FILE, load_study_config

    with pytest.raises(typer.BadParameter, match="AOD dataset"):
        load_study_config(DEFAULT_CONFIG_FILE, True)
