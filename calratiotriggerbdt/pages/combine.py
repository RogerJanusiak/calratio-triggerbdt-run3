import html
from pathlib import Path
from typing import NamedTuple, Optional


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
    return f'    <div class="card">\n      <h2>About this page</h2>\n      <p>{html.escape(description)}</p>\n    </div>\n'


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
    from calratiotriggerbdt.core.report import HTML_STYLE, PLOT_ACTIONS_SCRIPT

    nav_links = "".join(
        f'<a href="#{page.key}" data-report-link="{page.key}" aria-controls="{page.key}">'
        f'{html.escape(page.title)}</a>' for page, _body in sections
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
<title>CalRatio BDT reports</title>
<style>{HTML_STYLE}
  [hidden] {{ display: none !important; }}
  .report-navigation {{
    position: sticky; top: 0; z-index: 100;
    background: var(--surface-alt); border-bottom: 1px solid var(--line);
    padding: 0.65rem 1rem; display: flex; gap: 0.5rem; flex-wrap: wrap;
  }}
  .report-navigation a {{
    color: var(--text); text-decoration: none; padding: 0.4rem 0.75rem;
    border: 1px solid var(--line); border-radius: var(--radius);
  }}
  .report-navigation a[aria-current="page"] {{ background: var(--brand); }}
  .report-navigation a:focus-visible {{ outline: 2px solid var(--brand); outline-offset: 2px; }}
</style>
</head>
<body>
<nav class="report-navigation" aria-label="Reports">{nav_links}</nav>
<div class="navbar">CalRatio BDT <span class="sub">reports</span></div>
<div class="hero">
  <div class="wrap">
    <h1>CalRatio BDT reports</h1>
  </div>
</div>
{sections_html}
<script>{PLOT_ACTIONS_SCRIPT}</script>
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
