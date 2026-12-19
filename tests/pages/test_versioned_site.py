from pathlib import Path

import pytest

from pages.build_site import build


@pytest.fixture
def site(tmp_path):
    folder = tmp_path / "site"
    folder.mkdir()
    template = Path(__file__).resolve().parents[2] / "pages/site/index.html"
    (folder / "index.html").write_bytes(template.read_bytes())
    for study, other in (("aod", "daod"), ("daod", "aod")):
        (folder / f"{study}.html").write_text(
            f'<body><nav class="report-navigation"><a href="{other}.html" '
            f'target="_top" data-study-link>{other}</a></nav></body>')
    return folder


def test_version_navigation(site, tmp_path):
    for name in ("aod-1.3.3", "daod-1.3.3", "daod-1.10.0"):
        (site / f"{name}.html").write_bytes((site / f"{name.split('-')[0]}.html").read_bytes())
    (site / "index-1.0.0.html").write_text("<body>Legacy</body>")
    (site / "backup.html").write_text("untouched")
    out = tmp_path / "out"
    build(site, out)
    main = (out / "daod.html").read_text()
    assert main.index("1.10.0") < main.index("1.3.3") < main.index("1.0.0")
    assert main.count(">1.3.3</option>") == 1
    assert 'value="daod-1.3.3.html"' in main
    pair = (out / "aod-1.3.3.html").read_text()
    assert 'href="daod-1.3.3.html"' in pair
    assert 'value="aod.html"' in pair and 'value="aod-1.10.0.html"' in pair
    assert 'value="index-1.0.0.html"' in pair
    assert 'href="aod-1.10.0.html"' in (out / "daod-1.10.0.html").read_text()
    assert "Single report" in (out / "index-1.0.0.html").read_text()
    assert (out / "index.html").read_text().count("aod-1.3.3.html") == 3
    assert (out / "backup.html").read_text() == "untouched"
    assert "report-release" not in (site / "aod-1.3.3.html").read_text()


def test_conflicting_formats(site, tmp_path):
    for name in ("aod", "index"):
        (site / f"{name}-1.3.3.html").write_text("<body>Report</body>")
    with pytest.raises(ValueError, match="Choose either"):
        build(site, tmp_path / "out")


def test_latest_aod_without_main(site, tmp_path):
    for study, versions in (("aod", ["1.9.0", "1.10.0"]), ("daod", ["2.0.0"])):
        source = site / f"{study}.html"
        for version in versions:
            (site / f"{study}-{version}.html").write_bytes(source.read_bytes())
        source.unlink()
    out = tmp_path / "out"
    build(site, out)
    index = (out / "index.html").read_text()
    assert "location.replace('aod-1.10.0.html' + location.search + location.hash)" in index
    assert 'url=aod-1.10.0.html' in index
    assert 'href="aod-1.10.0.html"' in index
    aod = (out / "aod-1.10.0.html").read_text()
    assert ">Main</option>" not in aod
    assert 'href="daod-1.10.0.html"' in aod
    missing = (out / "daod-1.10.0.html").read_text()
    assert "No DAOD report was generated for this version." in missing
    assert 'href="aod-1.10.0.html"' in missing
    assert 'value="daod-2.0.0.html"' in missing
    assert "No AOD report" in (out / "aod-2.0.0.html").read_text()
    assert not (site / "daod-1.10.0.html").exists()


def test_main_only(site, tmp_path):
    out = tmp_path / "out"
    build(site, out)
    assert (out / "index.html").read_bytes() == (site / "index.html").read_bytes()


@pytest.mark.parametrize("study, other", [("aod", "daod"), ("daod", "aod")])
def test_missing_report_uses_release_theme(site, tmp_path, study, other):
    theme = "<style>:root { --brand: #2468ae; }</style>"
    (site / f"{other}-1.2.0.html").write_text(
        f"<head>{theme}</head><body>Study results<script>plot()</script></body>"
    )
    out = tmp_path / "out"
    build(site, out)
    page = (out / f"{study}-1.2.0.html").read_text()
    assert theme in page
    assert "Study results" not in page and "plot()" not in page
    assert '<strong>CalRatio BDT · Run 3</strong>' in page
    assert 'class="study-switch"' in page
    assert f'<span aria-current="true">{study.upper()}</span>' in page
    assert 'class="pending"' in page and 'class="card"' in page
    assert page.count(f'href="{other}-1.2.0.html"') == 2
    assert f'value="{study}-1.2.0.html" selected' in page


def test_run4_homepage_on_published_and_missing_reports(tmp_path):
    site = Path(__file__).resolve().parents[2] / "pages/site"
    out = tmp_path / "out"
    build(site, out)
    for study in ("aod", "daod"):
        reports = list(out.glob(f"{study}-*.html"))
        assert reports
        for report in reports:
            page = report.read_text()
            assert page.count('href="https://rogerjanusiak.github.io/calratio-triggerbdt-run4/"') == 1
            assert 'target="_top">Go to Run 4</a>' in page
            assert "runButton.hidden" not in page
