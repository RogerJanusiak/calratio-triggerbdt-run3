from argparse import Namespace
from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from pages import releases as r


REPORT = (b'<body><nav class="report-navigation"><a href="daod.html" data-study-link>DAOD</a></nav>'
          b'<section id="fetch"></section><section id="train"></section>'
          b'<section id="results"></section></body>')


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "ROOT", tmp_path)
    monkeypatch.setattr(r, "ARCHIVE", tmp_path / "pages/reruns")
    monkeypatch.setattr(r, "commit", lambda tag: "abc")
    site = tmp_path / "pages/site"
    site.mkdir(parents=True)
    for name in ("index", "aod", "daod"):
        (site / f"{name}.html").write_bytes(REPORT)
    return tmp_path


@pytest.mark.parametrize("tag,study", [("1.0.0", "aod"), ("1.2.0", "aod"), ("1.3.3", "daod")])
def test_run_isolated(repo, monkeypatch, tag, study):
    package = "calratiobdt" if tag == "1.0.0" else "calratiotriggerbdt"
    archive = repo / "code.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(package + "/__init__.py", "")
    def git(*args):
        assert package in args and "pages" not in args and "models" not in args
        return archive.read_bytes()
    monkeypatch.setattr(r, "git", git)
    folder = repo / "run"
    track = repo / "track"
    track.write_bytes(b"model")
    calls = []

    def execute(cmd, check, cwd=None):
        assert check
        if str(cmd[0]).endswith("/rjbdt"):
            assert cwd == folder / "source"
            calls.append(cmd[1])
            assert ("--daod" in cmd) == (study == "daod")
            if cmd[1] == "test":
                assert "--all-events" in cmd
            if cmd[1] == "pages":
                (cwd / "combined.html").write_bytes(REPORT)

    monkeypatch.setattr(r.subprocess, "run", execute)
    args = Namespace(tag=tag, study=study, directory=folder, track_model=track, dry_run=False)
    r.run(args)
    assert calls == ["fetch", "train", "test", "pages"]
    assert json.loads((folder / "run.json").read_text())["track_model_sha256"] == sha256(b"model").hexdigest()
    with pytest.raises(FileExistsError):
        r.run(args)


def test_publish_and_build(repo):
    source = repo / "source"
    source.mkdir()
    (source / "combined.html").write_bytes(REPORT)
    metadata = dict(tag="1.3.3", commit="abc", study="aod", report_sha256=sha256(REPORT).hexdigest())
    (repo / "run.json").write_text(json.dumps(metadata))
    r.publish(repo, False)
    with pytest.raises(FileExistsError):
        r.publish(repo, False)
    site = repo / "preview"
    r.build(site)
    assert b"./versions/1.3.3/aod.html" in (site / "aod.html").read_bytes()
    page = (site / "versions/1.3.3/aod.html").read_bytes()
    assert b"../../aod.html" in page and b'data-study-link style="display:none"' in page
    assert not (site / "versions/1.3.3/daod.html").exists()
    (source / "combined.html").write_bytes(REPORT + b"changed")
    with pytest.raises(ValueError, match="changed"):
        r.publish(repo, True)


def test_missing_stages_and_legacy_format():
    with pytest.raises(ValueError, match="train"):
        r.check_stages(b'<section id="fetch">')
    with pytest.raises(ValueError, match="DAOD"):
        r.release("1.2.0", "daod")
    assert b"MENU" in r.decorate(b"<body>old</body>", b"MENU")


def test_direct_reports_discovered_without_tags(repo, monkeypatch):
    monkeypatch.setattr(r, "commit", lambda tag: pytest.fail("Unexpected tag lookup"))
    site = repo / "pages/site"
    for name in ("aod-1.3.3", "daod-1.3.3", "daod-1.10.0", "index-1.0.0", "backup-2.0.0"):
        (site / f"{name}.html").write_bytes(b"<body>Report</body>")
    output = repo / "output"
    r.build(output)
    main = (output / "daod.html").read_text()
    assert main.index("1.10.0") < main.index("1.3.3") < main.index("1.0.0")
    assert main.count(">1.3.3</option>") == 1
    assert "./versions/1.3.3/daod.html" in main and "2.0.0" not in main
    assert "versions/1.3.3/aod.html" in (output / "aod-1.3.3.html").read_text()
    pair = (output / "versions/1.3.3/aod.html").read_text()
    assert 'href="daod.html"' in pair and "Run details" not in pair
    assert "../../versions/1.0.0/index.html" in pair
    assert "daod.html" in (output / "versions/1.10.0/index.html").read_text()
    assert "Single report" in (output / "versions/1.0.0/index.html").read_text()


def test_conflicting_sources_fail(repo):
    site = repo / "pages/site"
    (site / "aod-1.3.3.html").write_bytes(REPORT)
    archive = r.ARCHIVE / "1.3.3"
    archive.mkdir(parents=True)
    (archive / "aod.html.gz").touch()
    with pytest.raises(ValueError, match="Duplicate"):
        r.discover(site)
    (site / "index-1.3.3.html").write_bytes(REPORT)
    with pytest.raises(ValueError, match="Choose either"):
        r.discover(site)
