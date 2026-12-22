import json
from calratiotriggerbdt.core.study_features import VERSION, selection, digest, fingerprint, training_digest
import contextlib
import io
import logging
import re
import sys
from pathlib import Path
from typing import Optional

import awkward as ak
import numpy as np
import pandas as pd
import xgboost as xgb

from calratiotriggerbdt.core.config import JZ2_DSID, without_width_path
from calratiotriggerbdt.core.processing import AOD_FEATURES, FEATURES, LABEL, track_features, track_momentum_features
from calratiotriggerbdt.core.weighting import cross_section_weight, sum_of_weights_from_fetch_output, with_sum_of_weights

logger = logging.getLogger(__name__)


class _Tee(io.TextIOBase):

    def __init__(self, *streams):
        self._streams = streams

    def write(self, s: str) -> int:
        for stream in self._streams:
            stream.write(s)
        return len(s)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()

VAL_FRAC = 0.2
SAMPLE_SIZE = 2_000_000
RANDOM_STATE = 42
METRIC = "auc"
NUM_BOOST_ROUND = 1000
EARLY_STOPPING_ROUNDS = 20

PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": METRIC,
    "learning_rate": 0.1,
    "max_depth": 6,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": RANDOM_STATE,
    "tree_method": "hist",
    "min_child_weight": 0,
}


def load_data(
    input_dir: Path,
    apply_gev_cut: bool = False,
    apply_calratio_cut: bool = False,
    include_momentum: bool = False,
    feature_set=None,
) -> pd.DataFrame:
    files = sorted(input_dir.glob("*.parquet"))
    if not files:
        raise ValueError(f"No parquet files found in {input_dir}")
    logger.info("Reading %d files from %s", len(files), input_dir)

    data = ak.concatenate([ak.from_parquet(f) for f in files])
    logger.info("%d total jet rows before selection", len(data))

    if apply_gev_cut:
        data = data[ak.to_numpy(data["passes_gev"])]
        logger.info("%d jet rows passing GEV cut", len(data))
    if apply_calratio_cut:
        data = data[ak.to_numpy(data["passes_calratio"])]
        logger.info("%d jet rows passing CalRatio cut", len(data))

    fields = ["event_idx", "dsid", "is_signal", "runNumber", "eventNumber",
              "jet_pt", "jet_eta", "jet_timing", "jet_width", "jet_emf", "mcEventWeight", LABEL]
    columns = {name: data[name] for name in fields}
    if feature_set:
        columns.update(feature_set.evaluate(data))
    else:
        columns.update(track_features(data["track_pileup_score"], data["track_dr"]))
    if include_momentum:
        columns.update(track_momentum_features(
            data["jet_pt"], data["track_pt"], data["track_pileup_score"], data["track_dr"],
        ))
    df = pd.DataFrame({name: ak.to_numpy(values) for name, values in columns.items()})

    logger.info("Class counts:\n%s", df[LABEL].value_counts())

    return df


def train(
    input_dir: Path,
    output_model: Path,
    plot_dir: Optional[Path] = None,
    report_path: Optional[Path] = None,
    apply_gev_cut: bool = False,
    apply_calratio_cut: bool = False,
    background_xsec: Optional[dict[int, dict]] = None,
    luminosity_fb: float = 1.0,
    weight_background: bool = False,
    daod: bool = False,
    model_seed: Optional[int] = None,
    feature_config: Optional[Path] = None,
) -> xgb.Booster:
    log_buffer = io.StringIO()
    log_handler = logging.StreamHandler(log_buffer)
    log_handler.setFormatter(logging.Formatter("%(message)s"))
    log_handler.setLevel(logging.INFO)
    logger.addHandler(log_handler)
    previous_level = logger.level
    logger.setLevel(min(logger.getEffectiveLevel(), logging.INFO))

    try:
        with contextlib.redirect_stdout(_Tee(sys.stdout, log_buffer)):
            runs = _run_training(
                input_dir, output_model, apply_gev_cut, apply_calratio_cut,
                background_xsec or {}, luminosity_fb, weight_background, daod=daod,
                model_seed=model_seed, feature_config=feature_config,
            )
    finally:
        logger.removeHandler(log_handler)
        logger.setLevel(previous_level)

    if plot_dir is not None or report_path is not None:
        from .report import (
            build_auc_curve_figure,
            build_feature_importance_figure,
            build_roc_figure,
            build_score_distribution_figure,
            weighted_roc_curve,
        )

        plots_by_metric = {}
        rows_by_metric = {}
        for label, (model, report_context, output_model) in runs.items():
            prefix = f"{label} — " if label else ""
            background_acceptance, signal_efficiency, auc = weighted_roc_curve(
                report_context["y_val"], report_context["val_scores"], report_context["w_val"]
            )
            diagnostics = {
                f"{METRIC} curve": build_auc_curve_figure(report_context["evals_result"], METRIC),
                "score distribution (overtraining check)": build_score_distribution_figure(
                    report_context["y_train"], report_context["train_scores"],
                    report_context["y_val"], report_context["val_scores"],
                ),
                "ROC (val split)": build_roc_figure(background_acceptance, signal_efficiency, auc),
                "feature importance": build_feature_importance_figure(model),
            }

            for name, fig in diagnostics.items():
                plots_by_metric.setdefault(name, {})[prefix + name] = fig
            rows = [
                ("Model seed", str(PARAMS["seed"] if model_seed is None else model_seed)),
                ("Train rows", f"{report_context['n_train']:,}"),
                ("Val rows", f"{report_context['n_val']:,}"),
                ("Background weighted for training", str(weight_background)),
                ("scale_pos_weight", f"{report_context['scale_pos_weight']:.6g}"),
                ("Best iteration", str(model.best_iteration)),
                (f"Best val {METRIC}", f"{model.best_score:.6g}"),
                ("Val ROC AUC (background acceptance vs signal efficiency)", f"{auc:.6g}"),
                ("Model output", str(output_model)),
            ]
            for name, value in rows:
                rows_by_metric.setdefault(name, []).append((prefix + name, value))

        figures = {key: fig for group in plots_by_metric.values() for key, fig in group.items()}
        summary_rows = [row for group in rows_by_metric.values() for row in group]
        if plot_dir is not None:
            plot_dir.mkdir(parents=True, exist_ok=True)
            for name, fig in figures.items():
                slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
                fig.savefig(plot_dir / f"{slug}.png", bbox_inches="tight")
            logger.info("Plots saved to %s", plot_dir)

        if report_path is not None:
            from .report import render_training_report

            render_training_report(log_buffer.getvalue(), summary_rows, figures, report_path,
                                   contexts={label: run[1] for label, run in runs.items()})
            logger.info("Training report written to %s", report_path)
        elif plot_dir is not None:
            import matplotlib.pyplot as plt

            for fig in figures.values():
                plt.close(fig)

    return runs["With jet width" if daod and not feature_config else ""][0]


def compute_training_weights(
    df: pd.DataFrame,
    background_xsec: dict[int, dict],
    luminosity_fb: float = 1.0,
    weight_background: bool = True,
) -> np.ndarray:
    """Only rows from background datasets get cross-section weights."""
    is_background = (df[LABEL] == 0).to_numpy()
    if "is_signal" in df:
        is_background = is_background & ~df["is_signal"].astype(bool).to_numpy()
    weight = np.ones(len(df))
    if weight_background and is_background.any():
        background_rows = ak.Array({
            "dsid": df.loc[is_background, "dsid"].to_numpy(),
            "mcEventWeight": df.loc[is_background, "mcEventWeight"].to_numpy(),
        })
        weight[is_background] = cross_section_weight(background_rows, background_xsec, luminosity_fb)
    return weight


def _run_training(
    input_dir: Path,
    output_model: Path,
    apply_gev_cut: bool,
    apply_calratio_cut: bool,
    background_xsec: dict[int, dict],
    luminosity_fb: float = 1.0,
    weight_background: bool = False,
    daod: bool = False,
    model_seed: Optional[int] = None,
    feature_config: Optional[Path] = None,
) -> dict[str, tuple[xgb.Booster, dict, Path]]:
    fs, selected = selection(feature_config, daod) if feature_config else (None, None)
    df = load_data(input_dir, apply_gev_cut=apply_gev_cut, apply_calratio_cut=apply_calratio_cut,
                   **({"feature_set": fs} if fs else {"include_momentum": not daod}))
    background_xsec = with_sum_of_weights(background_xsec, sum_of_weights_from_fetch_output(input_dir))

    df["weight"] = compute_training_weights(
        df, background_xsec, luminosity_fb, weight_background=weight_background
    )
    df["eval_weight"] = compute_training_weights(
        df, background_xsec, luminosity_fb, weight_background=True
    )

    n_before = len(df)
    df = df[(df["weight"] > 0) & (df["eval_weight"] > 0)]
    if len(df) < n_before:
        logger.info(
            "Dropped %d/%d rows with non-positive weight (XGBoost requires "
            "weight > 0)", n_before - len(df), n_before,
        )

    event_ids = df[["dsid", "runNumber", "eventNumber"]].drop_duplicates()
    train_ids = event_ids.sample(frac=1 - VAL_FRAC, random_state=RANDOM_STATE)
    val_ids = event_ids.drop(train_ids.index)

    train_df = df.merge(train_ids, on=["dsid", "runNumber", "eventNumber"])
    val_df = df.merge(val_ids, on=["dsid", "runNumber", "eventNumber"])

    if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(train_df):
        train_df = train_df.sample(SAMPLE_SIZE, random_state=RANDOM_STATE)

    logger.info(
        "%d train rows, %d val rows (background_weighted=%s for training; "
        "validation is always cross-section-weighted)",
        len(train_df), len(val_df), weight_background,
    )

    if daod and not np.isfinite(train_df["jet_width"]).any():
        raise ValueError("DAOD training requires finite jet_width values. Check the fetch directory and --daod.")
    reduced = [name for name in FEATURES if name != "jet_width"]
    variants = {"": (output_model, AOD_FEATURES)}
    if selected:
        variants = {"": (output_model, selected)}
    elif daod:
        variants = {
            "With jet width": (output_model, FEATURES),
            "Without jet width": (without_width_path(output_model), reduced),
        }
    seed = PARAMS["seed"] if model_seed is None else model_seed
    runs = {}
    for label, (path, features) in variants.items():
        logger.info("Training %s", path)
        model, context = _fit_model(train_df, val_df, features, seed=seed)
        for split, frame in (("train", train_df), ("val", val_df)):
            background = ~frame["is_signal"].astype(bool)
            jz2 = frame["dsid"] == JZ2_DSID
            context[f"jz2_{split}"] = (background & jz2).to_numpy()
            if split == "val":
                context["other_background"] = (background & ~jz2).any()
        runs[label] = (model, context, path)
    for model, _, path in runs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        model.save_model(str(path))
        if fs:
            def ids(frame):
                keys = frame[["dsid", "runNumber", "eventNumber"]].drop_duplicates()
                return fingerprint(keys.to_numpy().tolist())

            meta = dict(protocol_version=VERSION, format="daod" if daod else "aod",
                        features=selected, model_sha256=digest(path), module_sha256=fs.module_hash,
                        training_digest=training_digest(input_dir), train_ids=ids(train_df),
                        validation_ids=ids(val_df), params={**PARAMS, "seed": seed}, seed=seed,
                        scale_pos_weight=float(context["scale_pos_weight"]),
                        rounds=NUM_BOOST_ROUND, patience=EARLY_STOPPING_ROUNDS,
                        weighted=weight_background, gev=apply_gev_cut, calratio=apply_calratio_cut,
                        normalization=fingerprint([background_xsec, luminosity_fb]),
                        xgboost=xgb.__version__)
            path.with_suffix(".study.json").write_text(json.dumps(meta, indent=2))
        logger.info("Model saved to %s", path)
    return runs


def _fit_model(train_df, val_df, features, *, seed=None):
    logger.info("Training features: %s", ", ".join(features))
    X_train, y_train, w_train = train_df[features], train_df[LABEL], train_df["weight"]
    X_val, y_val, w_val = val_df[features], val_df[LABEL], val_df["eval_weight"]

    dtrain = xgb.DMatrix(X_train, label=y_train, weight=w_train)
    dval = xgb.DMatrix(X_val, label=y_val, weight=w_val)

    sum_w = w_train.groupby(y_train).sum()
    scale_pos_weight = sum_w.loc[0] / sum_w.loc[1]
    counts = y_train.value_counts()
    logger.info(
        "scale_pos_weight=%.6g (sum_w_neg=%.6g, sum_w_pos=%.6g, n_neg=%d, n_pos=%d)",
        scale_pos_weight, sum_w.loc[0], sum_w.loc[1], counts.loc[0], counts.loc[1],
    )
    params = {**PARAMS, "scale_pos_weight": scale_pos_weight}
    if seed is not None:
        params["seed"] = seed

    evals_result: dict = {}

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=NUM_BOOST_ROUND,
        evals=[(dtrain, "train"), (dval, "val")],
        evals_result=evals_result,
        verbose_eval=10,
        callbacks=[
            xgb.callback.EarlyStopping(
                rounds=EARLY_STOPPING_ROUNDS,
                metric_name=METRIC,
                data_name="val",
                maximize=(METRIC == "auc"),
                save_best=True,
            )
        ],
    )

    report_context = {
        "evals_result": evals_result,
        "y_train": y_train.to_numpy(),
        "train_scores": model.predict(dtrain),
        "y_val": y_val.to_numpy(),
        "val_scores": model.predict(dval),
        "w_val": w_val.to_numpy(),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "scale_pos_weight": scale_pos_weight,
    }
    return model, report_context
