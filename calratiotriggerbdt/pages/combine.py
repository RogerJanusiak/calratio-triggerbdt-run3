import html
from pathlib import Path
from typing import NamedTuple, Optional


RUN_SWITCH_SCRIPT = """
    const studyLink = document.querySelector('[data-study-link]');
    function syncStudyLink() {
      studyLink.hash = location.hash;
    }
    const runButton = document.querySelector('.run-switch');
    // Run 4 currently publishes AOD only.
    runButton.hidden = document.body.dataset.study === 'daod' ||
      location.protocol !== 'https:' || location.hostname !== 'rogerjanusiak.github.io';
    const alternate = runButton.dataset.other;
    const host = window.frameElement;
    if (host?.id === 'alternate-report') {
      runButton.addEventListener('click', () => {
        host.dispatchEvent(new CustomEvent('return-to-report', {detail: location.hash}));
      });
    } else if (!runButton.hidden) {
      runButton.addEventListener('click', () => {
        const frame = document.createElement('iframe');
        frame.id = 'alternate-report';
        frame.title = runButton.textContent;
        frame.src = '/calratio-triggerbdt-' + alternate + '/' + location.hash;
        const content = document.querySelector('#local-report');
        const status = document.querySelector('#run-status');
        status.textContent = 'Loading Run ' + alternate.slice(-1) + '…';
        status.hidden = false;
        frame.hidden = true;
        runButton.disabled = true;
        function restore(hash) {
          frame.remove();
          content.hidden = false;
          runButton.disabled = false;
          status.hidden = true;
          if (hash !== location.hash) {
            history.replaceState(null, '', location.pathname + location.search + hash);
            showReport();
            window.scrollTo(0, 0);
          }
          runButton.focus({preventScroll: true});
        }
        frame.addEventListener('return-to-report', event => restore(event.detail));
        frame.addEventListener('load', () => {
          if (frame.contentDocument?.body?.dataset.run !== alternate ||
              (frame.contentDocument.body.dataset.study || 'aod') !== document.body.dataset.study) {
            restore(location.hash);
            status.textContent = 'Could not load the other report. Try again later.';
            status.hidden = false;
            return;
          }
          status.hidden = true;
          content.hidden = true;
          frame.hidden = false;
          frame.focus();
        }, {once: true});
        document.body.append(frame);
      });
    }
"""


class ReportPage(NamedTuple):
    key: str
    title: str
    description: str


PAGES: list[ReportPage] = [
    ReportPage(
        key="fetch",
        title="Fetch report",
        description=(
            "Validates rjbdt fetch's output: per-dataset event/jet counts, the signal/background "
            "split, GEV and CalRatio trigger pass rates, and any sanity-check warnings, plus an "
            "choice of aggregate views when JZ2 and other backgrounds are available."
        ),
    ),
    ReportPage(
        key="train",
        title="Training report",
        description=(
            "Summarizes one rjbdt train run: the eval-metric curve across boosting rounds, an "
            "overtraining check (train vs held-out score distributions), a weighted ROC curve, "
            "XGBoost's feature importances, and the full training log."
        ),
    ),
    ReportPage(
        key="results",
        title="Results report",
        description=(
            "Compares the veto BDT and current trigger on held-out events. Select a combined sample "
            "or a single signal or background dataset to view its event-level ROC."
        ),
    ),
]

_MAIN_WRAP_ANCHOR = '<main>\n  <div class="wrap">'


def _blurb_card(description: str) -> str:
    return f'<details class="card"><summary>About this page</summary><p>{html.escape(description)}</p></details>'


def _inject_blurb(document: str, description: str) -> str:
    if _MAIN_WRAP_ANCHOR not in document:
        raise ValueError(
            "Expected '<main>\\n  <div class=\"wrap\">' in the report HTML - "
            "has the shared template in calratiotriggerbdt/core/report.py changed?"
        )
    return document.replace(_MAIN_WRAP_ANCHOR, _MAIN_WRAP_ANCHOR + "\n" + _blurb_card(description), 1)


def _extract_section(document: str) -> str:
    body = document.split("<body>", 1)[1].split("</body>", 1)[0]
    navbar_start = body.find('<div class="navbar">')
    if navbar_start != -1:
        navbar_end = body.find("</div>", navbar_start) + len("</div>")
        body = body[:navbar_start] + body[navbar_end:]
    return body.strip()


def _combined_html(sections: list[tuple[ReportPage, str]], *, daod: bool = False) -> str:
    from calratiotriggerbdt.core.report import HTML_STYLE, PLOT_ACTIONS_SCRIPT, REPORT_TOOLS_SCRIPT

    study = "DAOD" if daod else "AOD"
    study_links = "".join(
        f'<span aria-current="true">{name}</span>' if name == study else
        f'<a href="{path}" target="_top" data-study-link>{name}</a>'
        for name, path in (("AOD", "aod.html"), ("DAOD", "daod.html"))
    )
    nav_links = "".join(
        f'<a href="#{page.key}" data-report-link="{page.key}" aria-controls="{page.key}" aria-label="{html.escape(page.title)}">'
        f'{html.escape(page.title.removesuffix(" report"))}</a>' for page, _body in sections
    )
    sections_html = "\n".join(
        f'<section id="{page.key}" data-report-page{hidden}>\n{body}\n</section>'
        for index, (page, body) in enumerate(sections)
        for hidden in ["" if index == 0 else " hidden"]
    )
    if not sections:
        sections_html = f"""
<main class="pending">
  <div class="card">
    <span class="pending-label">Pending</span>
    <h1>Run 3 · {study} study</h1>
    <p>The final {study} report hasn’t been published yet.</p>
    <p>Select AOD above to view the current Run 3 results.</p>
  </div>
</main>"""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CalRatio BDT · Run 3 · {study}</title>
<style>{HTML_STYLE}
  [hidden] {{ display: none !important; }}
  #alternate-report {{ position: fixed; inset: 0; width: 100%; height: 100%; border: 0; }}
  .report-navigation strong {{ margin-right: auto; white-space: nowrap; }}
  .report-navigation {{
    position: sticky; top: 0; z-index: 100;
    background: var(--surface-alt); border-bottom: 1px solid var(--line);
    padding: 0.65rem 1rem; display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap;
  }}
  .report-navigation a {{
    color: var(--text); text-decoration: none; padding: 0.4rem 0.75rem;
    border: 1px solid var(--line); border-radius: var(--radius);
  }}
  .report-navigation a[aria-current="page"] {{ background: var(--brand); }}
  .report-navigation a:focus-visible {{ outline: 2px solid var(--brand); outline-offset: 2px; }}
  .stage-links {{ display: flex; gap: .5rem; }}
  .stage-links:empty {{ display: none; }}
  [data-report-page] {{ scroll-margin-top: var(--nav-height, 4rem); }}
  .study-switch {{ display: flex; background: var(--bg); border: 1px solid var(--line);
    border-radius: var(--radius); padding: 3px; font-size: .86rem; font-weight: 650; }}
  .study-switch :is(a, span) {{ padding: .3rem .7rem; border: 0; border-radius: 6px; }}
  .study-switch span {{ background: #b8ddff; color: #10273d; }}
  .study-switch a:hover {{ background: var(--line); }}
  .pending {{ max-width: 38rem; margin: 8vh auto; }}
  .pending .card {{ padding: clamp(1.25rem, 4vw, 2.25rem); }}
  .pending-label {{ color: #ffda92; font-size: .8rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }}
  .pending p {{ color: var(--muted); }}
  @media (max-width: 980px) {{
    .report-navigation {{ padding: .45rem .6rem; gap: .3rem; }}
    .report-navigation a {{ flex: 1; font-size: .8rem; padding: .25rem; text-align: center; }}
    .report-navigation strong {{ flex: 1 0 auto; }}
    .stage-links {{ flex: 1 0 100%; gap: .3rem; }}
    .run-switch {{ font-size: .8rem; padding: .4rem; }}
    .study-switch :is(a, span) {{ font-size: .8rem; padding: .25rem .45rem; }}
  }}
</style>
</head>
<body data-run="run3" data-study="{study.lower()}">
<div id="local-report">
<nav class="report-navigation" aria-label="Reports">
  <strong>CalRatio BDT · Run 3</strong>
  <div class="study-switch" role="group" aria-label="Study format">{study_links}</div>
  <button class="run-switch" data-other="run4" hidden>Switch to Run 4</button>
  <span id="run-status" role="status" hidden>Loading Run 4…</span>
  <div class="stage-links">{nav_links}</div>
</nav>
{sections_html}
</div>
<script>{PLOT_ACTIONS_SCRIPT}{REPORT_TOOLS_SCRIPT}</script>
<script>
  (() => {{
    const pages = Array.from(document.querySelectorAll('[data-report-page]'));
    const links = document.querySelectorAll('[data-report-link]');
    function showReport() {{
      syncStudyLink();
      const selected = pages.find(page => '#' + page.id === location.hash) || pages[0];
      pages.forEach(page => {{ page.hidden = page !== selected; }});
      links.forEach(link => {{
        if (link.dataset.reportLink === selected.id) link.setAttribute('aria-current', 'page');
        else link.removeAttribute('aria-current');
      }});
    }}
    links.forEach(link => link.addEventListener('click', event => {{
      event.preventDefault();
      if (location.hash !== link.hash) history.pushState(null, '', link.hash);
      showReport();
      window.scrollTo(0, 0);
    }}));
{RUN_SWITCH_SCRIPT}
    window.addEventListener('hashchange', showReport);
    window.addEventListener('popstate', showReport);
    showReport();
  }})();
</script>
</body>
</html>
"""


def combine_reports(
    fetch_report: Optional[Path],
    train_report: Optional[Path],
    results_report: Optional[Path],
    output_path: Path,
    *,
    daod: bool = False,
) -> list[str]:
    inputs = {"fetch": fetch_report, "train": train_report, "results": results_report}

    sections: list[tuple[ReportPage, str]] = []
    catalog = ""
    for page in PAGES:
        path = inputs[page.key]
        if path is None or not path.exists():
            continue
        document = path.read_text(encoding="utf-8")
        if page.key == "fetch":
            # Carry the exact fetch snapshot, even when combining reports on another machine.
            before, marker, rest = document.partition('<template id="dataset-catalog">')
            if marker:
                catalog, end, after = rest.partition("</template>")
                if not end:
                    raise ValueError("Incomplete dataset catalog in fetch report")
                document = before + after
        description = page.description
        if daod:
            description = {
                "fetch": "Both DAOD models share these samples. The jet_width distributions describe the extra input.",
                "train": "Compare models trained with and without jet width on the same training and validation events.",
                "results": "Compare both models with the current trigger on the same held-out DAOD events.",
            }[page.key]
        document = _inject_blurb(document, description)
        sections.append((page, _extract_section(document)))

    if catalog:
        sections.append((ReportPage("datasets", "Datasets", ""), catalog))

    if not sections:
        return []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_combined_html(sections, daod=daod), encoding="utf-8")
    # Bootstrap the DAOD destination once. Subsequent AOD builds preserve it.
    pending = output_path.with_name("daod.html")
    if not daod and output_path == Path("pages/site/aod.html") and not pending.exists():
        pending.write_text(_combined_html([], daod=True), encoding="utf-8")
    return [page.key for page, _body in sections]
