"""What the public copy depends on (D-029): the verified model download, and refusing to start without an access key."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def project(tmp_path, content=b"the model", url_file=b"the model"):
    """A small copy of the project whose 'website' is a local folder."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/fetch_model.py").write_text((ROOT / "scripts/fetch_model.py").read_text())
    (tmp_path / "site").mkdir()
    (tmp_path / "site/model.ort").write_bytes(url_file)
    (tmp_path / "models").mkdir()
    (tmp_path / "models/model.json").write_text(json.dumps({
        "url": (tmp_path / "site").as_uri(), "folder": "models/onnx/x", "files": {"model.ort": hashlib.sha256(content).hexdigest()}}))
    return tmp_path


def run(root):
    return subprocess.run([sys.executable, "scripts/fetch_model.py"], cwd=root, capture_output=True, text=True)


def test_model_is_downloaded_once_and_checked(tmp_path):
    root = project(tmp_path)
    assert "downloaded and checked" in run(root).stdout
    assert (root / "models/onnx/x/model.ort").read_bytes() == b"the model"
    assert "already here" in run(root).stdout


def test_a_changed_model_stops_the_build(tmp_path):
    root = project(tmp_path, url_file=b"something else")
    r = run(root)
    assert r.returncode != 0 and "WRONG FILE" in r.stderr
    assert list((root / "models/onnx/x").iterdir()) == []


def test_public_copy_refuses_to_start_without_an_access_key():
    env = {**os.environ, "GEMINI_API_KEY": "x", "VEIL_ACCESS_KEY": ""}
    r = subprocess.run([sys.executable, "-c", "import index"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "VEIL_ACCESS_KEY is not set" in r.stderr


def test_training_tools_are_not_installed_on_vercel():
    assert "--no-default-groups" in json.loads((ROOT / "vercel.json").read_text())["installCommand"]
