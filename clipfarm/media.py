"""ffprobe + loudness measurement. All media ops shell out to system ffmpeg/ffprobe."""

import json
import re
import subprocess
from pathlib import Path

from pydantic import BaseModel

from . import cache


class MediaInfo(BaseModel):
    duration: float
    width: int
    height: int
    fps: float
    vcodec: str
    acodec: str
    sample_rate: int
    channels: int


class LoudnessStats(BaseModel):
    """First-pass loudnorm measurement. Fed back into the second pass at cut time
    so each clip lands at the target LUFS without re-encoding the whole episode."""

    input_i: float
    input_tp: float
    input_lra: float
    input_thresh: float
    target_offset: float


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed:\n{proc.stderr[-2000:]}")
    return proc


def probe(path: Path, fhash: str) -> MediaInfo:
    if cached := cache.load(fhash, "probe.json"):
        return MediaInfo.model_validate(cached)

    proc = _run([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ])
    data = json.loads(proc.stdout)
    v = next(s for s in data["streams"] if s["codec_type"] == "video")
    a = next(s for s in data["streams"] if s["codec_type"] == "audio")
    num, den = v.get("avg_frame_rate", "30/1").split("/")
    info = MediaInfo(
        duration=float(data["format"]["duration"]),
        width=v["width"],
        height=v["height"],
        fps=float(num) / float(den or 1),
        vcodec=v["codec_name"],
        acodec=a["codec_name"],
        sample_rate=int(a["sample_rate"]),
        channels=a["channels"],
    )
    cache.save(fhash, "probe.json", info.model_dump())
    return info


def measure_loudness(path: Path, fhash: str, target_lufs: float) -> LoudnessStats:
    if cached := cache.load(fhash, "loudness.json"):
        return LoudnessStats.model_validate(cached)

    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
            "-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True, text=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, re.DOTALL)
    if not m:
        raise RuntimeError(f"loudnorm measurement failed:\n{proc.stderr[-2000:]}")
    j = json.loads(m.group(0))
    stats = LoudnessStats(
        input_i=float(j["input_i"]),
        input_tp=float(j["input_tp"]),
        input_lra=float(j["input_lra"]),
        input_thresh=float(j["input_thresh"]),
        target_offset=float(j["target_offset"]),
    )
    cache.save(fhash, "loudness.json", stats.model_dump())
    return stats


def loudnorm_filter(stats: LoudnessStats, target_lufs: float) -> str:
    """Second-pass loudnorm filter string for clip encoding (linear mode)."""
    return (
        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:"
        f"measured_I={stats.input_i}:measured_TP={stats.input_tp}:"
        f"measured_LRA={stats.input_lra}:measured_thresh={stats.input_thresh}:"
        f"offset={stats.target_offset}:linear=true"
    )
