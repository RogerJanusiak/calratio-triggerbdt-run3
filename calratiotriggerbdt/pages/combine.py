import html
from pathlib import Path
from typing import NamedTuple, Optional


RUN_SWITCH_SCRIPT = """
    const runButton = document.querySelector('.run-switch');
    runButton.hidden = location.protocol !== 'https:' || location.hostname !== 'rogerjanusiak.github.io';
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
          if (frame.contentDocument?.body?.dataset.run !== alternate) {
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
            "aggregate view pooling every dataset fetched so far."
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
            "Compares the veto BDT and current trigger on held-out events. Select all datasets "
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


def _combined_html(sections: list[tuple[ReportPage, str]]) -> str:
    from calratiotriggerbdt.core.report import HTML_STYLE, PLOT_ACTIONS_SCRIPT, REPORT_TOOLS_SCRIPT

    nav_links = "".join(
        f'<a href="#{page.key}" data-report-link="{page.key}" aria-controls="{page.key}" aria-label="{html.escape(page.title)}">'
        f'{html.escape(page.title.removesuffix(" report"))}</a>' for page, _body in sections
    )
    sections_html = "\n".join(
        f'<section id="{page.key}" data-report-page{hidden}>\n{body}\n</section>'
        for index, (page, body) in enumerate(sections)
        for hidden in ["" if index == 0 else " hidden"]
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CalRatio BDT · Run 3</title>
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
  @media (max-width: 780px) {{
    .report-navigation {{ padding: .45rem .6rem; gap: .3rem; }}
    .report-navigation a {{ flex: 1; font-size: .8rem; padding: .25rem; text-align: center; }}
    .report-navigation strong {{ flex: 1 0 50%; }}
  }}
</style>
</head>
<body data-run="run3">
<div id="local-report">
<nav class="report-navigation" aria-label="Reports">
  <strong>CalRatio BDT · Run 3</strong>
  <button class="run-switch" data-other="run4" hidden>Switch to Run 4</button>
  <span id="run-status" role="status" hidden>Loading Run 4…</span>
  {nav_links}
</nav>
{sections_html}
</div>
<script>{PLOT_ACTIONS_SCRIPT}{REPORT_TOOLS_SCRIPT}</script>
<script>
  (() => {{
    const pages = Array.from(document.querySelectorAll('[data-report-page]'));
    const links = document.querySelectorAll('[data-report-link]');
    function showReport() {{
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
        document = _inject_blurb(document, page.description)
        sections.append((page, _extract_section(document)))

    if catalog:
        sections.append((ReportPage("datasets", "Datasets", ""), catalog))

    if not sections:
        return []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(_combined_html(sections), encoding="utf-8")
    return [page.key for page, _body in sections]
