"""Add a version menu to the deployed copies of Run 3 reports."""

from pathlib import Path
import re
import shutil
import sys


def discover(site):
    versions = {}
    for path in site.glob("*.html"):
        match = re.fullmatch(r"(aod|daod|index)-([0-9]+\.[0-9]+\.[0-9]+)\.html", path.name)
        if match:
            study, version = match.groups()
            versions.setdefault(version, {})[study] = path.name

    catalog = {}
    main = {study: f"{study}.html" for study in ("aod", "daod")
            if (site / f"{study}.html").is_file()}
    if main:
        catalog["Main"] = main
    for version in sorted(versions, key=lambda v: tuple(map(int, v.split("."))), reverse=True):
        files = versions[version]
        if "index" in files and len(files) > 1:
            raise ValueError(f"Choose either index or AOD/DAOD reports for {version}")
        catalog[version] = files
    return catalog


def selector(catalog, current, study):
    options = []
    for version, files in catalog.items():
        target = files.get(study) or files.get("aod") or files["index"]
        selected = " selected" if version == current else ""
        options.append(f'<option value="{target}"{selected}>{version}</option>')
    legacy = " · Single report" if study == "index" else ""
    return f"""
<label style="display:inline-flex;align-items:center;gap:.4rem;font-size:.9rem">
  Version
  <select id="report-release" style="font:inherit;padding:.25rem;border-radius:.3rem"
          onchange="location.assign(this.value + location.search + location.hash)">
    {''.join(options)}
  </select>{legacy}
</label>
<script>
  window.addEventListener('pageshow', () => {{
    const menu = document.getElementById('report-release');
    menu.selectedIndex = Array.from(menu.options).findIndex(option => option.defaultSelected);
  }});
</script>
""".encode()


def decorate(data, control):
    # Keep the native study, stage and Run 4 controls in the same toolbar.
    nav = re.search(rb'<nav class="report-navigation"[^>]*>(?:\s*<strong>[^<]*</strong>)?', data)
    if nav:
        return data[:nav.end()] + control + data[nav.end():]
    # The original 1.0.0 report has no stage toolbar.
    body = re.search(rb"<body\b[^>]*>", data, re.I)
    if not body:
        raise ValueError("Missing report body")
    bar = (b'<div style="position:sticky;top:0;z-index:100;background:var(--bg);padding:.6rem 1rem">'
           b'Run 3 &nbsp; ' + control + b'</div>')
    return data[:body.end()] + bar + data[body.end():]


def missing_report(version, study, other):
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Run 3 · {study.upper()} · {version}</title>
<style>body {{font:1rem/1.6 system-ui;max-width:60rem;margin:2rem auto;padding:0 1rem}}
nav {{display:flex;gap:1rem;align-items:center;flex-wrap:wrap}}</style></head>
<body><nav class="report-navigation"><strong>Run 3</strong>
<a href="{other}.html" data-study-link>Open {other.upper()} {version}</a></nav>
<main><h1>{study.upper()} · {version}</h1>
<p>No {study.upper()} report was generated for this version.</p></main>
<script>document.querySelector('[data-study-link]').href += location.search + location.hash;</script>
</body></html>""".encode()


def build(site, output):
    catalog = discover(site)
    if not catalog:
        raise ValueError("No reports found")
    # Choose a real release before adding pages for missing formats.
    latest = next((files["aod"] for version, files in catalog.items()
                   if version != "Main" and "aod" in files), None)
    if not latest:
        latest = catalog.get("Main", {}).get("aod") or next(
            name for files in catalog.values() for name in files.values()
        )

    for version, files in catalog.items():
        if "index" not in files:
            suffix = "" if version == "Main" else f"-{version}"
            for study in ("aod", "daod"):
                files.setdefault(study, f"{study}{suffix}.html")

    index = (site / "index.html").read_text()
    if not index.strip():
        raise ValueError("Empty index.html")
    shutil.copytree(site, output)
    (output / "index.html").write_text(index.replace("aod.html", latest))
    for version, files in catalog.items():
        for study, name in files.items():
            other = "daod" if study == "aod" else "aod"
            path = site / name
            data = path.read_bytes() if path.exists() else missing_report(version, study, other)
            if not data.strip():
                raise ValueError(f"Empty {name}")
            control = selector(catalog, version, study)
            if study == "index":
                (output / name).write_bytes(decorate(data, control))
                continue
            if b" data-study-link" in data:
                data = data.replace(f'href="{other}.html"'.encode(), f'href="{files[other]}"'.encode())
            else:
                control += f'<a href="{files[other]}">{other.upper()}</a>'.encode()
            (output / name).write_bytes(decorate(data, control))


if __name__ == "__main__":
    build(Path(__file__).with_name("site"), Path(sys.argv[1]))
