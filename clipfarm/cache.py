"""Disk cache keyed on source file hash. Re-runs must never re-transcribe."""

import hashlib
import json
from pathlib import Path

CACHE_DIR = Path(".clipfarm-cache")


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:16]


def cache_path(fhash: str, name: str) -> Path:
    d = CACHE_DIR / fhash
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def load(fhash: str, name: str) -> dict | None:
    p = cache_path(fhash, name)
    if p.exists():
        return json.loads(p.read_text())
    return None


def save(fhash: str, name: str, data: dict) -> Path:
    p = cache_path(fhash, name)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return p
