import numpy as np
import pandas as pd
import pytest

from calratiotriggerbdt.core.processing import LABEL
from calratiotriggerbdt.train.training import compute_training_weights

BACKGROUND_XSEC = {
    1: {"cross_section_pb": 0.01, "filter_efficiency": 0.5, "k_factor": 1.0, "sum_of_weights": 10.0},
    2: {"cross_section_pb": 0.02, "filter_efficiency": 1.0, "k_factor": 2.0, "sum_of_weights": 20.0},
}


def test_compute_training_weights_weights_signal_flat_at_one():
    df = pd.DataFrame({
        "dsid": [999, 999],
        "mcEventWeight": [1.5, 2.0],
        LABEL: [1, 1],
    })

    weight = compute_training_weights(df, BACKGROUND_XSEC)

    assert weight.tolist() == [1.0, 1.0]


def test_compute_training_weights_applies_cross_section_weight_to_background():
    df = pd.DataFrame({
        "dsid": [1, 1, 2],
        "mcEventWeight": [2.0, 3.0, 5.0],
        LABEL: [0, 0, 0],
    })

    weight = compute_training_weights(df, BACKGROUND_XSEC, luminosity_fb=1.0)

    # dsid 1: mcEventWeight * (0.01 * 1000 * 0.5 * 1.0) / 10.0 = mcEventWeight * 0.5
    # dsid 2: mcEventWeight * (0.02 * 1000 * 1.0 * 2.0) / 20.0 = mcEventWeight * 2.0
    assert weight.tolist() == pytest.approx([1.0, 1.5, 10.0])


def test_compute_training_weights_mixed_signal_and_background():
    df = pd.DataFrame({
        "dsid": [1, 999],
        "mcEventWeight": [2.0, 7.0],
        LABEL: [0, 1],
    })

    weight = compute_training_weights(df, BACKGROUND_XSEC)

    assert weight.tolist() == pytest.approx([1.0, 1.0])  # dsid 1 -> 2.0*0.5; signal always 1.0


def test_compute_training_weights_no_background_rows_skips_cross_section_lookup():
    """Regression guard: an all-signal df must not raise even though none of
    its dsids are in background_xsec - the background branch has to be
    skipped entirely, not attempted and caught."""
    df = pd.DataFrame({
        "dsid": [999, 999],
        "mcEventWeight": [1.0, 1.0],
        LABEL: [1, 1],
    })

    weight = compute_training_weights(df, background_xsec={})

    assert weight.tolist() == [1.0, 1.0]


def test_compute_training_weights_weight_background_false_flattens_background():
    df = pd.DataFrame({
        "dsid": [1, 1, 2],
        "mcEventWeight": [2.0, 3.0, 5.0],
        LABEL: [0, 0, 0],
    })

    weight = compute_training_weights(df, BACKGROUND_XSEC, weight_background=False)

    assert weight.tolist() == [1.0, 1.0, 1.0]


def test_compute_training_weights_weight_background_false_skips_xsec_lookup():
    """With weight_background=False, a background dsid missing from
    background_xsec must not raise - the cross-section lookup should be
    skipped entirely, not attempted and caught."""
    df = pd.DataFrame({
        "dsid": [42],
        "mcEventWeight": [1.0],
        LABEL: [0],
    })

    weight = compute_training_weights(df, background_xsec={}, weight_background=False)

    assert weight.tolist() == [1.0]


def test_compute_training_weights_raises_for_background_dsid_missing_from_xsec():
    df = pd.DataFrame({
        "dsid": [42],
        "mcEventWeight": [1.0],
        LABEL: [0],
    })

    with pytest.raises(KeyError):
        compute_training_weights(df, background_xsec={})


def test_compute_training_weights_signal_dataset_background_rows_stay_flat():
    # Jets near non-fiducial LLPs: label 0, but from a signal dataset with no xsec.
    df = pd.DataFrame({
        "dsid": [999, 999, 1],
        "is_signal": [1, 1, 0],
        "mcEventWeight": [1.5, 2.0, 1.0],
        LABEL: [1, 0, 0],
    })

    weight = compute_training_weights(df, BACKGROUND_XSEC)

    assert weight[:2].tolist() == [1.0, 1.0]
    assert weight[2] == pytest.approx(1.0 * 0.01 * 1000 * 0.5 / 10.0)


@pytest.mark.parametrize("daod", [False, True])
def test_model_features_follow_input_format(monkeypatch, tmp_path, daod):
    from calratiotriggerbdt.core.processing import FEATURES
    from calratiotriggerbdt.train import training

    df = pd.DataFrame({name: range(100) for name in FEATURES})
    df["dsid"] = df["runNumber"] = df["mcEventWeight"] = 1
    df["eventNumber"] = range(100)
    df[LABEL] = df["is_signal"] = df.index % 2
    monkeypatch.setattr(training, "load_data", lambda *args, **kwargs: df.copy())
    monkeypatch.setattr(training, "NUM_BOOST_ROUND", 2)
    model = training.train(tmp_path, tmp_path / "model.json", background_xsec=BACKGROUND_XSEC, daod=daod)
    assert "jet_timing" in model.feature_names
    assert ("jet_width" in model.feature_names) == daod
    assert model.feature_names == [f for f in FEATURES if daod or f != "jet_width"]
    assert model.num_features() == (14 if daod else 13)

    if daod:
        df["jet_width"] = float("nan")
        with pytest.raises(ValueError, match="finite jet_width"):
            training.train(tmp_path, tmp_path / "bad.json", background_xsec=BACKGROUND_XSEC, daod=True)


def test_daod_pair_shares_training_split_and_scoring_delivery(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from typer.testing import CliRunner
    import xgboost as xgb

    from calratiotriggerbdt.cli import app
    from calratiotriggerbdt.core.processing import FEATURES
    from calratiotriggerbdt.test import queries, report, scan, veto_emulation
    from calratiotriggerbdt.train import training

    df = pd.DataFrame({name: range(200) for name in FEATURES})
    df["dsid"] = df["runNumber"] = df["mcEventWeight"] = 1
    df["eventNumber"] = range(200)
    df[LABEL] = df["is_signal"] = df["jet_pt"] = df.index % 2
    load = Mock(return_value=df)
    fit = Mock(wraps=training._fit_model)
    monkeypatch.setattr(training, "load_data", load)
    monkeypatch.setattr(training, "_fit_model", fit)
    monkeypatch.setattr(training, "NUM_BOOST_ROUND", 2)
    primary = tmp_path / "custom.json"
    companion = tmp_path / "custom_without_width.json"
    report_path = tmp_path / "train.html"
    training.train(tmp_path, primary, report_path=report_path, background_xsec=BACKGROUND_XSEC, daod=True)
    load.assert_called_once()
    first, second = fit.call_args_list
    assert first.args[0] is second.args[0] and first.args[1] is second.args[1]
    model = xgb.Booster()
    model.load_model(str(companion))
    assert model.feature_names == [name for name in FEATURES if name != "jet_width"]
    document = report_path.read_text()
    for label in ("With jet width", "Without jet width"):
        assert f"{label} — feature importance" in document
        assert f"{label} — Val ROC AUC" in document

    deliver = Mock(return_value={})
    monkeypatch.setattr(queries, "deliver_all", deliver)
    monkeypatch.setattr(veto_emulation, "track_model_path", primary)
    monkeypatch.setattr(veto_emulation, "veto_model_path", primary)
    monkeypatch.setattr(veto_emulation, "_veto_bdt", None)
    scans = Mock(side_effect=lambda *args, **kwargs: veto_emulation.veto_model_path)
    monkeypatch.setattr(scan, "run_scan", scans)
    render = Mock()
    monkeypatch.setattr(report, "render_report", render)
    output = tmp_path / "test.html"
    result = CliRunner().invoke(app, ["test", "--daod", "--model", str(primary), "-r", str(output)])
    assert result.exit_code == 0, result.exception
    deliver.assert_called_once()
    samples, config = deliver.call_args.args
    assert [s.Dataset.dataset for s in samples] == [did for did, _ in config.datasets()]
    assert all(s.Dataset.num_files is None for s in samples)
    first, second = scans.call_args_list
    assert first.args[2] is second.args[2] is deliver.return_value
    assert first.kwargs["checkpoint_dir"] != second.kwargs["checkpoint_dir"]
    render.assert_called_once_with(primary, output, without_width=companion)


@pytest.mark.parametrize("legacy", [True, False])
def test_daod_feature_pair_validation(tmp_path, legacy):
    import typer
    import xgboost as xgb
    from calratiotriggerbdt.core.processing import FEATURES, LEGACY_FEATURES
    from calratiotriggerbdt.test.test import _validate_pair

    def save(name, columns):
        path = tmp_path / name
        data = xgb.DMatrix(np.zeros((2, len(columns))), label=[0, 1], feature_names=columns)
        xgb.train({}, data, num_boost_round=1).save_model(path)
        return path

    full = LEGACY_FEATURES if legacy else FEATURES
    other = FEATURES if legacy else LEGACY_FEATURES
    primary = save("full.json", full)
    companion = save("reduced.json", [f for f in full if f != "jet_width"])
    _validate_pair(primary, companion)
    mixed = save("mixed.json", [f for f in other if f != "jet_width"])
    with pytest.raises(typer.BadParameter, match="Unexpected features"):
        _validate_pair(primary, mixed)
