import html
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from calratiotriggerbdt.core.report import figure_to_data_uri, write_report
from calratiotriggerbdt.test.utils import WeightedCounter, colors
from calratiotriggerbdt.core.config import parse_dataset


def build_roc_figure(
    signal, background, current_signal, current_background, preselection, *,
    title="After preselection", x_window=0.001, without_width=None,
) -> Figure:
    import matplotlib.pyplot as plt

    signal_efficiency, signal_efficiency_error = signal.efficiency()
    background_acceptance, background_acceptance_error = background.efficiency()
    current_trigger_signal_efficiency, current_trigger_signal_efficiency_error = current_signal.efficiency()
    current_trigger_background_acceptance, current_trigger_background_acceptance_error = current_background.efficiency()

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.errorbar(
        background_acceptance,
        signal_efficiency,
        xerr=background_acceptance_error,
        yerr=signal_efficiency_error,
        fmt="o-",
        color=colors["track"],
        linewidth=2,
        markersize=5,
        capsize=3,
        label="Veto BDT scan" if without_width is None else "With jet width",
    )

    if without_width is not None:
        other_signal, other_background = without_width
        y, dy = other_signal.efficiency()
        x, dx = other_background.efficiency()
        ax.errorbar(x, y, xerr=dx, yerr=dy, fmt="s--", color=colors["calratio"],
                    markersize=4, capsize=2, label="Without jet width")

    ax.errorbar(
        [current_trigger_background_acceptance[0]],
        [current_trigger_signal_efficiency[0]],
        xerr=[current_trigger_background_acceptance_error[0]],
        yerr=[current_trigger_signal_efficiency_error[0]],
        fmt="*",
        color=colors["l1"],
        markersize=15,
        capsize=3,
        zorder=6,
        label="Current trigger (GEV+CalRatio+track veto)",
    )

    trigger_upper = current_trigger_background_acceptance[0] + current_trigger_background_acceptance_error[0]
    ax.set_xlim(0, max(x_window, 1.1 * trigger_upper))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("Background acceptance after preselection" if preselection else "Background acceptance")
    ax.set_ylabel("Fiducial signal event efficiency")
    ax.set_title(f"{title} ROC (held-out data)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def build_summary_rows(scan: dict) -> list[tuple[str, str]]:
    current_trigger_signal_efficiency, current_trigger_signal_efficiency_error = scan[
        "current_trigger_signal"
    ].efficiency()
    current_trigger_background_acceptance, current_trigger_background_acceptance_error = scan[
        "current_trigger_background"
    ].efficiency()

    rows = [
        (
            "Current trigger background acceptance after preselection" if scan.get("preselection_trigger") else "Current trigger background acceptance",
            f"{current_trigger_background_acceptance[0]:.4%} +/- {current_trigger_background_acceptance_error[0]:.4%}",
        ),
        (
            "Current trigger fiducial signal efficiency after preselection",
            f"{current_trigger_signal_efficiency[0]:.4%} +/- {current_trigger_signal_efficiency_error[0]:.4%}",
        ),
    ]
    seed = scan.get("preselection_trigger")
    if seed and not scan.get("event_only_trigger"):
        seed = f"a ≥30 GeV jet matched to {seed}"
    if seed and scan["inclusive_background_yield"] > 0:
        full_acceptance = scan["current_trigger_background"].fired_weight[0] / scan["inclusive_background_yield"]
        rows.extend([
            ("Background preselection", seed),
            ("Background acceptance including preselection (scored datasets)", f"{100 * full_acceptance:.5g}%"),
        ])
    full_signal, full_signal_error = scan["full_trigger"]["current_trigger_signal"].efficiency()
    rows.append(("Full-trigger fiducial signal efficiency", f"{full_signal[0]:.4%} +/- {full_signal_error[0]:.4%}"))
    window = "All eligible events" if scan["all_events"] else "Up to 10,000 eligible events per dataset"
    rows.append(("Held-out sample", window + ", excluding fetch-reserved training IDs by dataset, run and event."))
    fid = scan["fiducial"]
    seed_requirement = (f"The after-preselection denominator also requires {seed}. "
                        if seed else "No trigger preselection is applied. ")
    rows.append(("Signal efficiency definition",
                 "The full-trigger denominator includes all held-out signal events with at least one LLP satisfying "
                 f"{fid['lxy_min']:g} < Lxy < {fid['lxy_max']:g} mm, "
                 f"pT > {fid['pt_min']:g} GeV and |η| < {fid['abs_eta_max']:g}. "
                 f"{seed_requirement}Both numerators count preselected events with a passing jet within ΔR < {fid['matched_jet_delta_r']:g} of a fiducial LLP. "
                 "The aggregate gives equal weight to each contributing signal dataset."))
    return rows


def build_coverage_section(scan: dict) -> tuple[str, str]:
    """Describe the actual inputs before presenting any aggregate ROC."""
    statuses = scan["dataset_status"]
    coverage = scan.get("file_coverage", {})
    included = scan["per_dataset"]
    missing = partial = unknown = 0
    rows = []
    for did, status in statuses.items():
        contributes = did in included
        missing += not contributes
        delivered, requested = coverage.get(did, (None, None))
        is_partial = delivered is not None and requested is not None and delivered < requested
        partial += bool(is_partial)
        unknown += requested is None
        counts = f"{delivered if delivered is not None else 'not recorded'} / {requested if requested is not None else 'unknown'}"
        detail = status
        if is_partial:
            detail += "; partially delivered" if delivered else "; no usable files delivered"
        elif requested is None:
            detail += "; file coverage unverified"
        else:
            detail += "; full delivery"
        kind = "signal" if did in scan["signal_datasets"] else "background"
        cells = (did, kind, counts, "Included" if contributes else "Excluded", detail)
        rows.append('<tr>' + ''.join(f'<td>{html.escape(cell)}</td>' for cell in cells) + '</tr>')

    incomplete = missing or partial
    label = ("Contributing datasets (incomplete coverage)" if incomplete else
             "Contributing datasets (coverage unverified)" if unknown else "All datasets")
    warning = ""
    if incomplete:
        warning = ('<div class="warnings" role="status"><strong>Incomplete dataset coverage.</strong> '
                   f'{missing} configured dataset(s) excluded; {partial} dataset(s) delivered fewer files than requested. '
                   'The aggregate ROC and uncertainties use only the contributing inputs below; '
                   'missing or partially delivered samples can change the background composition.</div>')
    if unknown:
        warning += ('<div class="warnings" role="status"><strong>File coverage unverified.</strong> '
                    f'Requested file counts are unknown for {unknown} dataset(s); '
                    'complete delivery cannot be confirmed.</div>')
    section = (f'<div class="dataset-coverage"><h3>Dataset coverage</h3>{warning}'
               f'<p>{len(included)} of {len(statuses)} configured datasets included in the aggregate before filtering. '
               'File counts describe ServiceX delivery before the held-out event selection.</p>'
               '<div style="overflow-x:auto"><table style="max-width:none">'
               '<thead><tr><th scope="col">Dataset</th><th scope="col">Kind</th>'
               '<th scope="col">Files delivered / requested</th><th scope="col">Before filtering</th>'
               '<th scope="col">Status / reason</th></tr></thead>'
               f'<tbody>{"".join(rows)}</tbody></table></div></div>')
    return section, label


def _without_jz2(view):
    """Sum normalized counters, retaining their squared weights for errors."""
    background = WeightedCounter(len(view["score_cuts"]))
    current = WeightedCounter()
    for did, (signal, base, veto) in view["per_dataset"].items():
        if not signal and parse_dataset(did, False).tag != "JZ2":
            background += veto
            current += base
    return background, current


def _roc_counters(view, did, exclusion):
    signal, background = view["veto_signal"], view["veto_background"]
    current_signal, current_background = view["current_trigger_signal"], view["current_trigger_background"]
    if exclusion == "JZ2":
        background, current_background = _without_jz2(view)
    elif exclusion == "JZ1":
        background, current_background = view["background_without_jz1"]
    elif did is not None:
        is_signal, current, veto = view["per_dataset"][did]
        if is_signal:
            signal, current_signal = veto, current
        else:
            background, current_background = veto, current
    return signal, background, current_signal, current_background


def _width_comparison(stage, cuts, primary, companion):
    current_signal, current_background = primary[2:]
    limit = current_background.efficiency()[0][0]
    baseline = current_signal.efficiency()[0][0]
    rows = []
    efficiencies = []
    for label, (signal, background) in [("With jet width", primary[:2]), ("Without jet width", companion)]:
        acceptance = background.efficiency()[0]
        efficiency, error = signal.efficiency()
        eligible = np.flatnonzero(acceptance <= limit)
        if not eligible.size:
            return f"<p>{stage} comparison unavailable. No scanned cut meets the background limit for the model {label.lower()}.</p>"
        i = eligible[np.argmax(efficiency[eligible])]
        efficiencies.append(efficiency[i])
        rows.append(f"<tr><td>{label}</td><td>{cuts[i]:.6g}</td><td>{acceptance[i]:.5%}</td>"
                    f"<td>{efficiency[i]:.4%} ± {error[i]:.4%}</td>"
                    f"<td>{100 * (efficiency[i] - baseline):+.4f} pp</td></tr>")
    delta = 100 * (efficiencies[0] - efficiencies[1])
    return (f"<h3>{stage} · Jet width effect {delta:+.4f} percentage points</h3>"
            f"<p>With minus without jet width. Each row uses the highest scanned signal efficiency "
            f"at or below the current trigger’s background acceptance ({limit:.5%}). "
            f"Current signal efficiency is {baseline:.4%}.</p>"
            '<div style="overflow-x:auto"><table style="max-width:none"><thead><tr>'
            '<th>Model</th><th>Score cut</th><th>Background acceptance</th>'
            '<th>Signal efficiency</th><th>Gain vs current</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def render_report(scan, report_path: Path, *, without_width=None):
    if without_width is not None:
        if any(scan[key] != without_width[key] for key in ("heldout_digest", "event_counts", "inclusive_counts")):
            raise ValueError("Jet width scans must use identical held-out events")
    options = []
    panels = []
    coverage_section, aggregate_label = build_coverage_section(scan)

    def plot(did, stage, exclusion):
        conditional = stage == "After preselection"
        view = scan if conditional else scan["full_trigger"]
        counters = _roc_counters(view, did, exclusion)
        signal, background, current_signal, current_background = counters
        if signal.total_weight <= 0 or background.total_weight <= 0:
            return f"<p>{stage} ROC requires positive signal and background totals.</p>"
        window = 0.001
        if not conditional:
            selected = _roc_counters(scan, did, exclusion)[1]
            if selected.total_weight > 0:
                window *= selected.total_weight / background.total_weight
        companion = None
        comparison = ""
        if without_width is not None:
            other = without_width if conditional else without_width["full_trigger"]
            companion = _roc_counters(other, did, exclusion)[:2]
            comparison = _width_comparison(stage, view["score_cuts"], counters, companion)
        fig = build_roc_figure(signal, background, current_signal, current_background,
                               conditional, title=stage, x_window=window, without_width=companion)
        return comparison + f'<figure><img src="{figure_to_data_uri(fig)}" alt="{stage} ROC"></figure>'

    def add_panel(label, description, did=None, *, available=True, exclusion=None):
        key = len(options)
        options.append(f'<option value="{key}">{html.escape(label)}</option>')
        images = ""
        if available:
            images = plot(did, "Full trigger", exclusion) + plot(did, "After preselection", exclusion)
            if compare:
                rates = []
                for title, view in (("Full trigger", scan["full_trigger"]), ("After preselection", scan)):
                    counter = _roc_counters(view, did, exclusion)[3]
                    if counter.total_weight > 0:
                        value, error = counter.efficiency()
                        rates.append(f"{title} {100 * value[0]:.5g}% ± {100 * error[0]:.4g}%")
                images = "<p>Current trigger background acceptance · " + " · ".join(rates) + "</p>" + images
        hidden = "" if key == 0 else " hidden"
        panels.append(f'<div data-roc-panel="{key}"{hidden}><p>{html.escape(description)}</p>{images}</div>')

    tags = {parse_dataset(did, False).tag for did, (signal, _, _) in scan["per_dataset"].items()
            if not signal}
    compare = "JZ2" in tags and len(tags) > 1
    inclusive_label = aggregate_label
    if compare:
        add_panel(aggregate_label.replace("datasets", "datasets without JZ2", 1),
                  "All contributing signals and all backgrounds except JZ2.", exclusion="JZ2")
        aggregate_label = aggregate_label.replace("datasets", "datasets with JZ2", 1)
    add_panel(aggregate_label, "Contributing signal and background datasets listed in the coverage table above.")
    if "background_without_jz1" in scan:
        add_panel(inclusive_label.replace("datasets", "datasets except JZ1", 1),
                  "All contributing signals, with JZ1 excluded from background acceptance.", exclusion="JZ1")
    for did, status in scan["dataset_status"].items():
        is_signal = did in scan["signal_datasets"]
        kind = "signal" if is_signal else "background"
        tag = parse_dataset(did, is_signal).tag
        label = f"{tag if tag != 'unknown' else did} ({kind})"
        if did not in scan["per_dataset"]:
            add_panel(label, f"{did} — {status}.", available=False)
        else:
            description = (f"{did} against all contributing backgrounds." if is_signal
                           else f"All contributing signals against {did}.")
            add_panel(label, description, did)

    section = (f'<section class="card"><h2>Event-level ROC</h2>'
               f'{coverage_section}'
               f'<label for="roc-dataset">Dataset </label><select id="roc-dataset">{"".join(options)}</select>'
               f'{"".join(panels)}'
               """<script>
               (() => {
                 const section = document.currentScript.parentElement;
                 const select = section.querySelector("#roc-dataset");
                 function showDataset() {
                   section.querySelectorAll("[data-roc-panel]").forEach(panel => {
                     panel.hidden = panel.dataset.rocPanel !== select.value;
                   });
                 }
                 select.addEventListener("change", showDataset);
                 showDataset();
               })();
               </script></section>""")
    rows = build_summary_rows(scan)
    if compare:
        rows = [(name, value) for name, value in rows if "background acceptance" not in name.lower()]
    write_report(report_path, "results", "Veto BDT results report", rows, {}, extra_section=section)
