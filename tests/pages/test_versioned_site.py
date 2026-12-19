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
