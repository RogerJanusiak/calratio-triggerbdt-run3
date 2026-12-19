import pytest

from pages.build_site import build


@pytest.fixture
def site(tmp_path):
    folder = tmp_path / "site"
    folder.mkdir()
    (folder / "index.html").write_text("redirect")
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
    assert 'value="aod.html"' in pair and 'value="daod-1.10.0.html"' in pair
    assert 'value="index-1.0.0.html"' in pair
    assert 'display:none' in (out / "daod-1.10.0.html").read_text()
    assert "Single report" in (out / "index-1.0.0.html").read_text()
    assert (out / "index.html").read_text() == "redirect"
    assert (out / "backup.html").read_text() == "untouched"
    assert "report-release" not in (site / "aod-1.3.3.html").read_text()


def test_conflicting_formats(site, tmp_path):
    for name in ("aod", "index"):
        (site / f"{name}-1.3.3.html").write_text("<body>Report</body>")
    with pytest.raises(ValueError, match="Choose either"):
        build(site, tmp_path / "out")
