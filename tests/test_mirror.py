import subprocess
from pathlib import Path

import pytest

SYNC = Path(__file__).resolve().parents[1] / "scripts/sync-cern.sh"


@pytest.mark.parametrize("blocked", ["none", "heads", "tags"])
def test_mirror_independent_pushes(tmp_path, blocked):
    def git(repo, *args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    source, target, local = [tmp_path / name for name in ("github", "cern", "local")]
    git(tmp_path, "init", "-b", "main", source)
    git(source, "-c", "user.name=Test", "-c", "user.email=test@example.org",
        "commit", "--allow-empty", "-m", "release")
    git(source, "tag", "1.0.0")
    git(source, "tag", "archive/test")
    git(tmp_path, "init", "--bare", target)
    git(tmp_path, "clone", source, local)
    git(local, "tag", "1.1.1")
    git(local, "remote", "add", "cern", target)
    if blocked != "none":
        hook = target / "hooks/pre-receive"
        hook.write_text(f'#!/bin/sh\n! grep -q "refs/{blocked}/"\n')
        hook.chmod(0o755)

    subprocess.run([SYNC, "--check"], cwd=local, check=True)
    assert not git(target, "for-each-ref")
    for _ in range(2):
        result = subprocess.run([SYNC, "--apply"], cwd=local)
        assert result.returncode == (0 if blocked == "none" else 1)
        refs = git(target, "for-each-ref", "--format=%(refname) %(objectname)").splitlines()
        sha = git(source, "rev-parse", "HEAD")
        assert refs == [f"refs/{kind}/{name} {sha}" for kind, name in
                        [("heads", "main"), ("tags", "1.0.0")] if kind != blocked]
