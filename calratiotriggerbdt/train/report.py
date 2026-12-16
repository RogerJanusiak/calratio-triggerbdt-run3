import html
from pathlib import Path

import numpy as np
import xgboost as xgb
from matplotlib.figure import Figure

from calratiotriggerbdt.core.report import figure_to_data_uri, write_report

SIGNAL_COLOR = "#DD8452"
BACKGROUND_COLOR = "#4C72B0"


def build_auc_curve_figure(evals_result: dict, metric: str) -> Figure:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(evals_result["train"][metric], label="train")
    ax.plot(evals_result["val"][metric], label="val")
    ax.set_xlabel("boosting round")
    ax.set_ylabel(metric)
    ax.legend()
    fig.tight_layout()
    return fig


def build_score_distribution_figure(
    y_train: np.ndarray,
    train_scores: np.ndarray,
    y_val: np.ndarray,
    val_scores: np.ndarray,
) -> Figure:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.2))
    bins = np.linspace(0.0, 1.0, 51)
    series = [
        ("train signal", train_scores[y_train == 1], SIGNAL_COLOR, True),
        ("train background", train_scores[y_train == 0], BACKGROUND_COLOR, True),
        ("val signal", val_scores[y_val == 1], SIGNAL_COLOR, False),
        ("val background", val_scores[y_val == 0], BACKGROUND_COLOR, False),
    ]
    for label, values, color, filled in series:
        if len(values) == 0:
            continue
        if filled:
            ax.hist(values, bins=bins, density=True, alpha=0.35, color=color, label=label)
        else:
            ax.hist(
                values, bins=bins, density=True, histtype="step",
                linewidth=1.8, color=color, label=label,
            )
    ax.set_yscale("log")
    ax.set_xlabel("model score")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def weighted_roc_curve(
    y_true: np.ndarray, scores: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return background acceptance, signal efficiency, and weighted AUC."""
    is_signal = y_true.astype(bool)
    order = np.argsort(-scores, kind="stable")
    sorted_is_signal = is_signal[order]
    sorted_weights = weights[order]

    total_signal_weight = sorted_weights[sorted_is_signal].sum()
    total_background_weight = sorted_weights[~sorted_is_signal].sum()

    cum_signal = np.cumsum(np.where(sorted_is_signal, sorted_weights, 0.0))
    cum_background = np.cumsum(np.where(~sorted_is_signal, sorted_weights, 0.0))

    signal_efficiency = (
        cum_signal / total_signal_weight if total_signal_weight > 0 else np.zeros_like(cum_signal)
    )
    background_acceptance = (
        cum_background / total_background_weight
        if total_background_weight > 0
        else np.zeros_like(cum_background)
    )

    background_acceptance = np.concatenate([[0.0], background_acceptance])
    signal_efficiency = np.concatenate([[0.0], signal_efficiency])

    auc = float(np.trapezoid(signal_efficiency, background_acceptance))
    return background_acceptance, signal_efficiency, auc


def build_roc_figure(
    background_acceptance: np.ndarray, signal_efficiency: np.ndarray, auc: float
) -> Figure:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot(
        background_acceptance, signal_efficiency, color=SIGNAL_COLOR,
        linewidth=2, label=f"val (AUC={auc:.4f})",
    )
    ax.plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1, label="random")
    ax.set_xlabel("background acceptance")
    ax.set_ylabel("signal efficiency")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def build_feature_importance_figure(model: xgb.Booster) -> Figure:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.2))
    xgb.plot_importance(model, ax=ax)
    fig.tight_layout()
    return fig


def _validation_views(contexts, figures):
    """Compare diagnostics on the same event split and fixed fitted models."""
    panels = []
    for key, title in (("without-jz2", "All datasets without JZ2"), ("all", "All datasets with JZ2")):
        scores, rocs, metrics = [], [], []
        for label, ctx in contexts.items():
            prefix = f"{label} — " if label else ""
            train = ~ctx["jz2_train"] if key != "all" else slice(None)
            val = ~ctx["jz2_val"] if key != "all" else slice(None)
            y, pred = ctx["y_val"][val], ctx["val_scores"][val]
            x, eff, auc = weighted_roc_curve(y, pred, ctx["w_val"][val])
            metrics.append(f"<p>{html.escape(prefix)}Val ROC AUC {auc:.6g} · "
                           f"{len(ctx['y_train'][train]):,} train rows · {len(y):,} validation rows</p>")
            score_name = prefix + "score distribution (overtraining check)"
            roc_name = prefix + "ROC (val split)"
            if key == "all":
                score, roc = figures.pop(score_name), figures.pop(roc_name)
            else:
                score = build_score_distribution_figure(
                    ctx["y_train"][train], ctx["train_scores"][train], y, pred)
                roc = build_roc_figure(x, eff, auc)
            for group, name, fig in ((scores, score_name, score), (rocs, roc_name, roc)):
                caption = html.escape(name)
                group.append(f'<figure><img src="{figure_to_data_uri(fig)}" alt="{caption}">'
                             f'<figcaption>{caption}</figcaption></figure>')
        hidden = " hidden" if key == "all" else ""
        panels.append(f'<section class="card" data-validation="{key}"{hidden}><h2>{title}</h2>'
                      + "".join(metrics) + '<div class="plots">' + "".join(scores + rocs) + '</div></section>')
    return ("""<label for="train-dataset">Dataset </label><select id="train-dataset">
        <option value="without-jz2">All datasets without JZ2</option>
        <option value="all">All datasets with JZ2</option></select>
        <p>The selection changes the score distributions and validation ROC. The fit summary,
        boosting history, feature importance and training log describe the original fit with JZ2.</p>"""
        + "".join(panels) + """<script>
        (() => {
          const root = document.currentScript.parentElement;
          const picker = root.querySelector('#train-dataset');
          const show = () => root.querySelectorAll('[data-validation]').forEach(panel => {
            panel.hidden = panel.dataset.validation !== picker.value;
          });
          picker.addEventListener('change', show);
          show();
        })();
        </script>""")


def render_training_report(
    log_text: str,
    summary_rows: list[tuple[str, str]],
    figures: dict[str, Figure],
    report_path: Path,
    *,
    contexts=None,
) -> None:
    views = ""
    if contexts:
        ctx = next(iter(contexts.values()))
        if ctx["other_background"] and (ctx["jz2_val"].any() or ctx["jz2_train"].any()):
            figures = figures.copy()
            views = _validation_views(contexts, figures)
            summary_rows = [(k, v) for k, v in summary_rows if "Val ROC AUC" not in k]
    write_report(report_path, "train", "Training report", summary_rows, figures,
                 log_text=log_text, extra_section=views)
