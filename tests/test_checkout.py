"""Exercise the deployment boundary without production credentials or data."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_contract(monkeypatch):
    launch = load("launch", ROOT / ".github/paper_runner.py")
    pin = json.loads((ROOT / ".github/paper-verified.json").read_bytes())
    assert set(pin["files"]) == set(launch.SCOPE)
    assert all(hashlib.sha256((ROOT / k).read_bytes()).hexdigest() == v for k, v in pin["files"].items())
    assert not (ROOT / ".github/paper-release.sha256").exists()
    assert not list((ROOT / "paper").rglob("*.zip"))
    assert not list((ROOT / "paper").rglob("*.json"))
    if not (ROOT / ".git").exists():
        pytest.skip("Source export without Git metadata")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    for k, v in dict(SHA=head, REF="refs/heads/main", ACTOR="seikoubon",
                     REPOSITORY="seikoubon/japan-swing-market-data", EVENT_NAME="workflow_dispatch").items():
        monkeypatch.setenv("GITHUB_" + k, v)
    assert launch.verified() == (head, pin["tree"])
    for env, bad in (("EVENT_NAME", "pull_request"), ("ACTOR", "guest"), ("SHA", "0"*40),
                     ("REF", "refs/heads/other"), ("REPOSITORY", "guest/fork")):
        with monkeypatch.context() as ctx:
            ctx.setenv("GITHUB_" + env, bad)
            with pytest.raises(ValueError):
                launch.verified()


def test_empty_credential_free_install(tmp_path):
    inputs = load("inputs", ROOT / "paper/resources.py")
    with pytest.raises(ValueError):
        inputs.member(tmp_path, "journal/../unexpected")
    assert all(p.suffix in {".py", ".ps1", ".cs", ".pyc"}
               for p in (ROOT / "paper").rglob("*") if p.is_file())
