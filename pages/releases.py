"""Run tagged Run 3 code locally and stage reviewed reports for Pages."""

import argparse
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "pages/reruns"
MODEL = "models/track_pileup_xgb.json"


def release(tag, study):
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", tag):
        raise ValueError("Expected a numeric X.Y.Z release")
    version = tuple(map(int, tag.split(".")))
    if study not in ("aod", "daod") or (study == "daod" and version < (1, 3, 0)):
        raise ValueError("Separate DAOD studies require 1.3.0 or later")
    return version


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def commit(tag):
    return git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}").decode().strip()


def commands(study):
    flags = ["--daod"] if study == "daod" else []
    return [["fetch", *flags], ["train", *flags], ["test", *flags, "--all-events"],
            ["pages", *flags, "--output", "combined.html"]]


def extract(source, revision, version, track):
    first = version == (1, 0, 0)
    package = "calratiobdt" if first else "calratiotriggerbdt"
    sibling = "calratio-trackbdt" if first else "calratio-trackbdt-run3"
    # Never extract the saved reports, checkpoints or pretrained veto models.
    archive = git("archive", "--format=zip", revision, package, "pyproject.toml", "README.md")
    with ZipFile(BytesIO(archive)) as files:
        files.extractall(source)
    for name in ("pages", "models"):
        (source / name).mkdir()
    target = source.parent / sibling / MODEL
    target.parent.mkdir(parents=True)
    shutil.copyfile(track, target)
    return sha256(target.read_bytes()).hexdigest()


def check_stages(data):
    for stage in (b"fetch", b"train", b"results"):
        if b'<section id="' + stage + b'"' not in data:
            raise ValueError(f"Missing {stage.decode()} section")


def run(args):
    version = release(args.tag, args.study)
    revision = commit(args.tag)
    folder = args.directory.resolve()
    print(args.tag, revision, args.study, folder, flush=True)
    for command in commands(args.study):
        print("rjbdt", *command, flush=True)
    if args.dry_run:
        return
    if not args.track_model.is_file():
        raise FileNotFoundError(f"Pass --track-model PATH. Missing {args.track_model}")
    folder.mkdir(parents=True, exist_ok=False)
    source = folder / "source"
    digest = extract(source, revision, version, args.track_model)
    config = ROOT / "servicex.yaml"
    if config.is_file():
        (source / config.name).symlink_to(config)
    env = folder / "venv"
    subprocess.run([sys.executable, "-m", "venv", env], check=True)
    subprocess.run([env / "bin/python", "-m", "pip", "install", "-e", ".[dev]"],
                   cwd=source, check=True)
    for command in commands(args.study):
        subprocess.run([env / "bin/rjbdt", *command], cwd=source, check=True)
    report = source / "combined.html"
    data = report.read_bytes()
    check_stages(data)
    metadata = dict(tag=args.tag, commit=revision, study=args.study,
                    track_model_sha256=digest, report_sha256=sha256(data).hexdigest(),
                    finished=datetime.now(timezone.utc).isoformat())
    (folder / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Review input coverage, results and embedded logs before publishing:", report)


def verify(metadata, data, tag, study):
    release(tag, study)
    if (metadata["tag"], metadata["study"], metadata["commit"]) != (tag, study, commit(tag)):
        raise ValueError("Run does not match the release")
    if sha256(data).hexdigest() != metadata["report_sha256"]:
        raise ValueError("Report changed since the run")
    check_stages(data)


def publish(folder, replace):
    manifest = folder / "run.json"
    metadata = json.loads(manifest.read_text())
    tag, study = metadata["tag"], metadata["study"]
    data = (folder / "source/combined.html").read_bytes()
    verify(metadata, data, tag, study)
    target = ARCHIVE / tag
    target.mkdir(parents=True, exist_ok=True)
    path = target / f"{study}.html.gz"
    if path.exists() and not replace:
        raise FileExistsError(f"{path} already exists. Use --replace after review.")
    path.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
    shutil.copyfile(manifest, target / f"{study}.json")
    print(f"Commit {target.relative_to(ROOT)} and merge its PR to deploy.")


def selector(catalog, current, page):
    root = "./" if current == "Main" else "../../"
    options = []
    for version, files in catalog.items():
        folder = "" if version == "Main" else f"versions/{version}/"
        target = page if page in files else "index.html"
        selected = " selected" if version == current else ""
        options.append(f'<option value="{root}{folder}{target}"{selected}>{version}</option>')
    legacy = " · Legacy AOD" if current != "Main" and release(current, "aod") < (1, 3, 0) else ""
    details = "" if current == "Main" else f'<a href="{Path(page).stem}.json">Run details</a>'
    return f"""
<label style="display:inline-flex;align-items:center;gap:.4rem;font-size:.9rem">
  Release
  <select id="report-release" style="font:inherit;padding:.25rem;border-radius:.3rem"
          onchange="location.assign(this.value + location.search + location.hash)">
    {''.join(options)}
  </select>{legacy}{details}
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
    body = re.search(rb"<body\b[^>]*>", data)
    if not body:
        raise ValueError("Missing report body")
    bar = (b'<div style="position:sticky;top:0;z-index:100;background:var(--bg);padding:.6rem 1rem">'
           b'Run 3 &nbsp; ' + control + b'</div>')
    return data[:body.end()] + bar + data[body.end():]


def build(output):
    output.mkdir(parents=True, exist_ok=False)
    catalog = {"Main": {"aod.html", "daod.html"}}
    tags = [p.name for p in ARCHIVE.glob("*") if p.is_dir()]
    for tag in sorted(tags, key=lambda t: release(t, "aod"), reverse=True):
        files = {p.stem for p in (ARCHIVE / tag).glob("*.html.gz")}
        if files:
            catalog[tag] = files
    shutil.copyfile(ROOT / "pages/site/index.html", output / "index.html")
    for tag, files in catalog.items():
        directory = output if tag == "Main" else output / "versions" / tag
        directory.mkdir(parents=True, exist_ok=True)
        for page in files:
            study = Path(page).stem
            if tag == "Main":
                data = (ROOT / "pages/site" / page).read_bytes()
            else:
                manifest = ARCHIVE / tag / f"{study}.json"
                data = gzip.decompress((ARCHIVE / tag / f"{page}.gz").read_bytes())
                verify(json.loads(manifest.read_text()), data, tag, study)
                shutil.copyfile(manifest, directory / manifest.name)
            if len(files) == 1:
                # Keep the element for the original study-link hash handler.
                data = data.replace(b' data-study-link>', b' data-study-link style="display:none">')
            control = selector(catalog, tag, page)
            (directory / page).write_bytes(decorate(data, control))
        if tag != "Main":
            default = "aod.html" if "aod.html" in files else "daod.html"
            (directory / "index.html").write_text(
                f'<!doctype html><script>location.replace("{default}"+location.search+location.hash)</script>'
                f'<a href="{default}">Open {tag}</a>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    job = sub.add_parser("run", help="Run a release in a new directory")
    job.add_argument("tag")
    job.add_argument("directory", type=Path)
    job.add_argument("--study", choices=["aod", "daod"], default="aod")
    job.add_argument("--track-model", type=Path, default=ROOT.parent / "calratio-trackbdt-run3" / MODEL)
    job.add_argument("--dry-run", action="store_true")
    stage = sub.add_parser("publish", help="Copy a reviewed run into the repository for a PR")
    stage.add_argument("directory", type=Path)
    stage.add_argument("--replace", action="store_true")
    sub.add_parser("build", help="Assemble Pages").add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    elif args.action == "publish":
        publish(args.directory, args.replace)
    else:
        build(args.directory)


if __name__ == "__main__":
    main()
