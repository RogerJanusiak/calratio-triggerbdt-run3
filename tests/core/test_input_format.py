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
                # One TopLevelEvent projection and one output dictionary.
                assert query.count("(call Select ") == 2
                assert cfg.active_trigger in query
                assert ("tdt_chain_fired" in query) == (fmt == "daod")
                assert ("tdt_jet_passed" in query) == (fmt == "aod")
            assert "passedPreselection" in score


@pytest.mark.parametrize("is_signal", [True, False])
def test_daod_scoring_gates_objects_without_dropping_events(is_signal):
    from calratiotriggerbdt.test.queries import get_full_query

    cfg = FetchConfig(input_format="daod")
    selection = get_full_query(cfg, is_signal).generate_selection_string()
    assert "(call Where " not in selection  # no top-level event filter
    # L1 gates jets, tracks and truth jets, but never the signal LLP collection.
    assert selection.count("(call tdt_chain_fired ") == 4
    if is_signal:
        assert "(lambda (list t) (== (call (attr t 'absPdgId')) 35))" in selection
        for field in ("llp_pt", "llp_eta", "llp_phi", "llp_Lxy"):
            assert f"'{field}'" in selection
    assert "DeltaR" in selection and "0.41" in selection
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


def test_daod_reads_the_offline_truth_jet_container():
    c = FetchConfig(input_format="daod").containers

    assert c.truth_jets == "AntiKt4TruthJets"
    assert c.truth_jet_source == "AntiKt4TruthJets"
    assert c.truth_jet_pt_floor < 0  # every real truth jet is kept


def test_aod_has_no_truth_jet_container_so_the_stream_is_always_empty():
    c = FetchConfig(input_format="aod").containers

    assert c.truth_jets is None
    assert c.truth_jet_source == c.jets  # nothing new is requested from the file
    assert c.truth_jet_pt_floor > 1e20  # no jet can pass, so truth_jet_pt is []


def test_daod_selects_offline_samples():
    from calratiotriggerbdt.core.config import load_study_config

    config = load_study_config(None, True)
    assert config.active_trigger == "L1_jJ160"
    assert config.signal and config.background
    assert all(".deriv.DAOD_LLP1." in did for did, _ in config.datasets())
    assert [did.split("_jj_")[1].split(".")[0] for did in config.background] == ["JZ2", "JZ3", "JZ4"]
    assert set(config.background_xsec) == {801167, 801168, 801169}
    assert set(config.num_files_overrides) <= set(config.signal + config.background)


def test_daod_skips_empty_signal_and_keeps_aod_background_slices():
    from calratiotriggerbdt.core.config import load_study_config, parse_dataset

    aod = load_study_config(None, False)
    daod = load_study_config(None, True)
    assert all("_s4369_r17072_" in did for did in daod.signal)
    assert daod.background_xsec[801169] == aod.background_xsec[801169]
    for config, count in ((aod, 14), (daod, 13)):
        assert config.max_events == 10_000
        assert [config.num_files_for(did) for did, _ in config.datasets()] == [1] * count + [12, 4, 1]
    aod_tags = [parse_dataset(did, True).tag for did in aod.signal]
    assert len(set(aod_tags)) == 14
    aod_tags.remove("mH125_mS35_ct2630")
    assert [parse_dataset(did, True).tag for did in daod.signal] == aod_tags
    assert [parse_dataset(did, False).tag for did in daod.background] == [
        parse_dataset(did, False).tag for did in aod.background
    ]


def test_daod_rejects_explicit_aod_sample_list():
    import typer
    from calratiotriggerbdt.core.config import DEFAULT_CONFIG_FILE, load_study_config

    with pytest.raises(typer.BadParameter, match="AOD dataset"):
        load_study_config(DEFAULT_CONFIG_FILE, True)


@pytest.mark.parametrize("fmt", ["aod", "daod"])
@pytest.mark.parametrize("is_signal", [True, False])
def test_only_fetch_allows_no_trigger(fmt, is_signal):
    from calratiotriggerbdt.fetch.query import build_query
    from calratiotriggerbdt.test.queries import get_full_query

    cfg = FetchConfig(input_format=fmt, trigger=None)
    selection = build_query(cfg, is_signal).generate_selection_string()
    assert selection.count("(call Select ") == 2
    assert "tdt_jet_passed" not in selection
    assert "tdt_chain_fired" not in selection

    with pytest.raises(ValueError, match="scoring requires a trigger"):
        get_full_query(cfg, is_signal)
