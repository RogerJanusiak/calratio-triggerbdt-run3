import html as html_module

import pytest

from calratiotriggerbdt.pages.combine import PAGES, _inject_blurb, combine_reports

_FAKE_REPORT = """<!DOCTYPE html>
<html>
<head><title>Fake report</title></head>
<body>
<div class="navbar">CalRatio BDT <span class="sub">fake</span></div>
<div class="hero">
  <div class="wrap">
    <h1>Fake report</h1>
  </div>
</div>
<main>
  <div class="wrap">
    <p>real content</p>
  </div>
</main>
</body>
</html>
"""


def test_inject_blurb_adds_a_card_right_after_the_wrap_div():
    result = _inject_blurb(_FAKE_REPORT, "some description")

    assert "About this page" in result
    assert "some description" in result
    assert "real content" in result
    # the blurb card comes before the original content, not after
    assert result.index("some description") < result.index("real content")


def test_inject_blurb_escapes_html_in_the_description():
    result = _inject_blurb(_FAKE_REPORT, "<script>alert(1)</script>")

    assert "<script>alert(1)</script>" not in result
    assert "&lt;script&gt;" in result


def test_inject_blurb_raises_when_template_anchor_is_missing():
    with pytest.raises(ValueError, match="has the shared template"):
        _inject_blurb("<html><body>no main here</body></html>", "desc")


def test_combine_reports_writes_one_file_with_all_three_sections(tmp_path):
    fetch = tmp_path / "fetch_report.html"
    train = tmp_path / "train_report.html"
    results = tmp_path / "results_report.html"
    for path in (fetch, train, results):
        path.write_text(_FAKE_REPORT, encoding="utf-8")

    output = tmp_path / "public" / "index.html"
    written = combine_reports(fetch, train, results, output)

    assert set(written) == {"fetch", "train", "results"}
    assert output.exists()
    combined = output.read_text(encoding="utf-8")
    for page in PAGES:
        assert f'id="{page.key}"' in combined
        assert page.title in combined
        assert html_module.escape(page.description) in combined
    # only one shared navbar, not one per section
    assert combined.count('<nav class="report-navigation"') == 1
    assert combined.count("real content") == 3
    assert 'href="https://rogerjanusiak.github.io/calratio-triggerbdt-run4/" target="_top"' in combined
    assert 'Download debug log' not in combined
    assert 'Download training log' in combined
    assert 'class="navbar"' not in combined


def test_combine_reports_skips_missing_inputs_without_erroring(tmp_path):
    fetch = tmp_path / "fetch_report.html"
    fetch.write_text(_FAKE_REPORT, encoding="utf-8")
    missing_train = tmp_path / "does_not_exist.html"

    output = tmp_path / "public" / "index.html"
    written = combine_reports(fetch, missing_train, None, output)

    assert written == ["fetch"]
    combined = output.read_text(encoding="utf-8")
    assert 'id="fetch"' in combined
    assert 'id="train"' not in combined
    assert 'id="results"' not in combined


def test_combine_reports_writes_nothing_when_no_inputs_found(tmp_path):
    output = tmp_path / "public" / "index.html"
    written = combine_reports(None, None, None, output)

    assert written == []
    assert not output.exists()


def test_study_pages_keep_reports_separate(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from calratiotriggerbdt.cli import app

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    pages = tmp_path / "pages"
    pages.mkdir()
    index = pages / "site/index.html"
    index.parent.mkdir()
    index.write_text("root redirect")
    aod = pages / "site/aod.html"
    daod = pages / "site/daod.html"
    for stage in ("fetch", "train", "test"):
        (pages / f"run3_aod_{stage}_report.html").write_text(_FAKE_REPORT.replace("real content", f"aod-{stage}"))
        (pages / f"{stage}_report.html").write_text(_FAKE_REPORT.replace("real content", "legacy"))
    assert runner.invoke(app, ["pages"]).exit_code == 0
    first = aod.read_text()
    assert 'data-study="aod"' in first and 'href="daod.html"' in first
    assert "legacy" not in first
    assert runner.invoke(app, ["pages", "--daod"]).exit_code != 0
    pending = daod.read_text()
    assert "Pending" in pending and 'href="aod.html"' in pending
    assert "aod-fetch" not in pending and "legacy" not in pending
    for stage in ("fetch", "train", "test"):
        (pages / f"run3_daod_{stage}_report.html").write_text(_FAKE_REPORT.replace("real content", f"offline-{stage}"))
    assert runner.invoke(app, ["pages", "--daod"]).exit_code == 0
    final = daod.read_text()
    assert 'data-study="daod"' in final and "Pending" not in final
    for stage in ("fetch", "train", "test"):
        assert f"offline-{stage}" in final and f"aod-{stage}" not in final
        assert f"aod-{stage}" in first and f"offline-{stage}" not in first
    assert aod.read_text() == first
    assert runner.invoke(app, ["pages"]).exit_code == 0
    assert daod.read_text() == final
    assert index.read_text() == "root redirect"
