import awkward as ak
import numpy as np
import pytest
from typer.testing import CliRunner

from calratiotriggerbdt.core.study_features import FeatureSet, standard, flatten_inputs
from calratiotriggerbdt.core.processing import build_jets, build_tracks, match_tracks_to_jets
from calratiotriggerbdt.study import app


def test_formats():
    import json
    for fmt, count in [("aod", 13), ("daod", 14)]:
        result = CliRunner().invoke(app, ["capabilities", "--json", "--format", fmt])
        names = json.loads(result.stdout)["features"]
        assert len(names) == count
        assert names[-4:] == ["lead_frac", "soft_max", "cone05_pt", "soft_core"]
    assert "jet_width" in standard(True) and "jet_width" not in standard(False)


@pytest.mark.parametrize("names", [[], ["jet_pt", "jet_pt"], ["signal"], ["jet_width"]])
def test_bad_selection(names):
    with pytest.raises(ValueError):
        FeatureSet(False).validate(names)


def test_shared_track_feature(tmp_path):
    module = tmp_path / "custom.py"
    module.write_text("""import awkward as ak
FEATURES = {"high": (["track_pileup_score"], lambda scores: ak.sum(scores > .5, axis=-1))}
""")
    fs = FeatureSet(False, module)
    sample = ak.Array(dict(jet_pt=[[60., 40.]], jet_eta=[[0., 1.]], jet_phi=[[0., 1.]],
                           jet_width=[[.1, .2]], jet_emf=[[.1, .2]], jet_timing=[[0., .1]],
                           **{"track_"+key: [[val]] for key, val in
                              dict(pt=3., eta=.1, phi=.1, z0=0., vz=0., pv_z=0., theta=.5,
                                   qOverP=.1, d0=.1).items()}))
    jets = build_jets(sample)
    near, dr = match_tracks_to_jets(jets, build_tracks(sample, ak.Array([[.7]])), .4)
    flat = flatten_inputs(jets, near, dr)
    frame = ak.Array(flat)
    ak.to_parquet(frame, tmp_path / "training.parquet")
    training = fs.evaluate(ak.from_parquet(tmp_path / "training.parquet"))
    scored = fs.evaluate(flat)
    np.testing.assert_allclose(scored["lead_frac"], [.05, np.nan])
    np.testing.assert_allclose(scored["soft_max"], [.9, np.nan])
    np.testing.assert_allclose(scored["cone05_pt"], [0., 0.])
    np.testing.assert_allclose(scored["soft_core"], [.9, 0.])
    assert scored["high"].tolist() == [1, 0]
    assert np.isnan(scored["mean_track_score"][1])
    for name in fs.names:
        np.testing.assert_allclose(training[name], scored[name], equal_nan=True)


def test_forbid_labels(tmp_path):
    p = tmp_path / "feat.py"
    p.write_text("FEATURES={'leak': (['signal'], lambda x: x)}")
    with pytest.raises(ValueError):
        FeatureSet(False, p)



def test_daod_explicit_and_legacy_training(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import calratiotriggerbdt.train.training as training

    n = 400
    data = pd.DataFrame({k: np.arange(n) * 0.01 for k in standard(True)})
    data["signal"] = np.arange(n) % 2
    data["eventNumber"] = np.arange(n)
    data["dsid"], data["runNumber"] = 1, 1
    data["is_signal"] = data.signal
    monkeypatch.setattr(training, "load_data", lambda *a, **kw: data.copy())
    monkeypatch.setattr(training, "compute_training_weights", lambda *a, **kw: np.ones(n))
    monkeypatch.setattr(training, "NUM_BOOST_ROUND", 2)
    config = tmp_path / "features.json"
    config.write_text(json.dumps({"protocol_version": 2, "features": ["jet_width", "jet_eta"]}))
    model = training.train(tmp_path, tmp_path / "custom.json", daod=True, feature_config=config)
    assert model.feature_names == ["jet_width", "jet_eta"]
    assert not (tmp_path / "custom_without_width.json").exists()
    assert (tmp_path / "custom.study.json").exists()
    model = training.train(tmp_path, tmp_path / "legacy.json", daod=True)
    assert model.feature_names == standard(True)
    assert (tmp_path / "legacy_without_width.json").exists()


def test_signal_totals_count_fiducial_events_once_before_seed(monkeypatch):
    import pandas as pd
    from calratiotriggerbdt import study
    from calratiotriggerbdt.core.config import FetchConfig
    from calratiotriggerbdt.test import split

    rows = ak.Array(dict(
        runNumber=[1, 1, 1], eventNumber=[10, 11, 12],
        mcEventWeight=[1., 2., 3.], passedPreselection=[0, 1, 1],
        llp_Lxy=[[3000.], [500.], [2500., 3000.]],
        llp_pt=[[40.], [40.], [40., 50.]], llp_eta=[[0.], [0.], [0., 0.]],
    ))
    monkeypatch.setattr(split, "heldout_files", lambda *args, **kwargs: [("file", None)])
    monkeypatch.setattr(split, "selected_batches", lambda *args: [rows])
    monkeypatch.setattr(study, "score_batch", lambda batch, *args: pd.DataFrame(index=range(len(batch))))
    frame, totals = study.process_group(["file"], "sig", True, FetchConfig(), None, None, {}, None, False)
    assert totals == [4., 0.]
    assert frame.eventNumber.tolist() == [12]
