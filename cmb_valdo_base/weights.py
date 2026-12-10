"""Where the weights live, how they are found, downloaded and checked.

Folder: ``--weights-dir``, else ``$CMB_VALDO_BASE_WEIGHTS``, else ``~/.cache/cmb_valdo_base``. Missing files are downloaded
from the GitHub release named in ``weights.json`` and checked against their SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY_PATH = os.path.join(HERE, "weights.json")


def registry() -> dict:
    return json.load(open(REGISTRY_PATH))


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_dir(explicit: Optional[str] = None) -> str:
    d = explicit or os.environ.get("CMB_VALDO_BASE_WEIGHTS") or os.path.join(os.path.expanduser("~"), ".cache", "cmb_valdo_base")
    os.makedirs(d, exist_ok=True)
    return os.path.abspath(d)


def _download(url: str, target: str) -> None:
    sys.stderr.write(f"downloading {url}\n")
    tmp = target + ".part"
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as out:
        total, done = int(resp.headers.get("Content-Length") or 0), 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk); done += len(chunk)
            if total:
                sys.stderr.write(f"\r  {done / 1e6:.0f} / {total / 1e6:.0f} MB")
        sys.stderr.write("\n")
    os.replace(tmp, target)


def ensure_file(name: str, directory: str, expected_sha: Optional[str], download: bool = True) -> str:
    path = os.path.join(directory, name)
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(f"{path} is missing; copy the release files into {directory} or allow the download")
        _download(registry()["release_url"].rstrip("/") + "/" + name, path)
    if expected_sha and sha256(path) != expected_sha:
        raise RuntimeError(f"{path}: SHA-256 does not match weights.json; delete the file and run again")
    return path


def released(directory: Optional[str] = None, download: bool = True) -> dict:
    """Paths of the released files: {'unet': {seed: path}, 'classifier': path}."""
    reg, d = registry(), weights_dir(directory)
    unet = {m["seed"]: ensure_file(m["file"], d, m.get("sha256"), download) for m in reg["unet"]["members"]}
    classifier = ensure_file(reg["classifier"]["file"], d, reg["classifier"].get("sha256"), download)
    return dict(unet=unet, classifier=classifier, directory=d)
