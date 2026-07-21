"""Stage 8: out/manifest.csv — one row per variant, the Whop submission tracker."""

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

COLUMNS = [
    "clip_id", "variant", "file", "start", "end", "duration",
    "platform", "hook", "caption", "posted", "post_url", "submitted",
]


@dataclass
class Row:
    clip_id: str
    variant: str
    file: str
    start: float
    end: float
    duration: float
    platform: str
    hook: str
    caption: str
    posted: str = ""
    post_url: str = ""
    submitted: str = ""


def write(rows: list[Row], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
    return path


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
