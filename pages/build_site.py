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

    catalog = {"Main": {"aod": "aod.html", "daod": "daod.html"}}
    for version in sorted(versions, key=lambda v: tuple(map(int, v.split("."))), reverse=True):
        files = versions[version]
        if "index" in files and len(files) > 1:
            raise ValueError(f"Choose either index or AOD/DAOD reports for {version}")
        catalog[version] = files
    return catalog


def selector(catalog, current, study):
    options = []
    for version, files in catalog.items():
        target = files.get(study) or files.get("aod") or next(iter(files.values()))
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


def build(site, output):
    catalog = discover(site)
    for name in ("index.html", "aod.html", "daod.html"):
        if not (site / name).stat().st_size:
            raise ValueError(f"Empty {name}")
    shutil.copytree(site, output)
    for version, files in catalog.items():
        for study, name in files.items():
            data = (site / name).read_bytes()
            control = selector(catalog, version, study)
            other = "daod" if study == "aod" else "aod"
            if other not in files:
                # Keep the element for the original study-link hash handler.
                data = data.replace(b' data-study-link>', b' data-study-link style="display:none">')
            elif b" data-study-link" in data:
                data = data.replace(f'href="{other}.html"'.encode(), f'href="{files[other]}"'.encode())
            else:
                control += f'<a href="{files[other]}">{other.upper()}</a>'.encode()
            (output / name).write_bytes(decorate(data, control))


if __name__ == "__main__":
    build(Path(__file__).with_name("site"), Path(sys.argv[1]))
