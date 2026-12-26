"""Download the trained model and check it is exactly the one we tested (D-029).

The model is too big for the git repository (GitHub refuses files over 100 MB), so it is attached to a GitHub
release instead. models/model.json says where it is and the SHA-256 fingerprint of each file. A file that does not
match is deleted and the build stops. Files that are already there and match are not downloaded again.

Usage: python scripts/fetch_model.py      (plain Python, no libraries; VEIL_MODEL_URL overrides the address)
"""

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, path: Path, expected: str) -> None:
    if path.exists() and fingerprint(path) == expected:
        print(f"{path.name}: already here and correct")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")          # a broken download never looks like a finished file
    try:
        with urllib.request.urlopen(url, timeout=60) as source, part.open("wb") as target:
            while block := source.read(1 << 20):
                target.write(block)
        found = fingerprint(part)
        if found != expected:
            sys.exit(f"{path.name}: WRONG FILE. Expected fingerprint {expected[:16]}..., got {found[:16]}... from {url}")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    print(f"{path.name}: downloaded and checked, {path.stat().st_size / 1e6:.0f} MB")


def main(root: Path = ROOT) -> None:
    info = json.loads((root / "models/model.json").read_text())
    base = os.environ.get("VEIL_MODEL_URL") or info["url"]
    for name, expected in info["files"].items():
        path = root / info["folder"] / name
        if not base and not (path.exists() and fingerprint(path) == expected):
            sys.exit("models/model.json has no download address yet, and the model is not on this computer")
        fetch(f"{(base or '').rstrip('/')}/{name}", path, expected)


if __name__ == "__main__":
    main()
