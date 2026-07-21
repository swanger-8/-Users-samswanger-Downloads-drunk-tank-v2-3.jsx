"""Stage 5: cut a segment to a vertical 9:16 clip. True crop (no blur-pad),
speaker-centered, word-boundary-snapped, loudness-normalized."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import Campaign
from .media import LoudnessStats, MediaInfo, loudnorm_filter

OUT_W, OUT_H = 1080, 1920  # 9:16


@dataclass
class CropRect:
    x: int
    y: int
    w: int
    h: int


def crop_rect(info: MediaInfo, focus_x: float) -> CropRect:
    """Largest 9:16 rectangle that fits in the source, centered horizontally on
    focus_x (fraction of width) and clamped to stay inside the frame."""
    src_w, src_h = info.width, info.height
    # 9:16 region as tall as the source
    crop_w = min(src_w, int(round(src_h * OUT_W / OUT_H)))
    crop_h = min(src_h, int(round(crop_w * OUT_H / OUT_W)))
    crop_w -= crop_w % 2
    crop_h -= crop_h % 2

    center = focus_x * src_w
    x = int(round(center - crop_w / 2))
    x = max(0, min(x, src_w - crop_w))  # clamp inside frame
    y = (src_h - crop_h) // 2
    return CropRect(x=x, y=y, w=crop_w, h=crop_h)


def _escape_sub_path(p: Path) -> str:
    # ffmpeg subtitles filter path escaping (backslash, colon, single quote)
    s = str(p)
    s = s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return s


def vf_chain(rect: CropRect, ass_path: Path | None = None) -> str:
    parts = [
        f"crop={rect.w}:{rect.h}:{rect.x}:{rect.y}",
        f"scale={OUT_W}:{OUT_H}:flags=lanczos",
        "setsar=1",
    ]
    if ass_path is not None:
        parts.append(f"subtitles='{_escape_sub_path(ass_path)}'")
    return ",".join(parts)


def extract_frame(episode: Path, at: float, info: MediaInfo, camp: Campaign,
                  out: Path):
    """Render one representative 1080x1920 frame for crop review — fast, no audio."""
    rect = crop_rect(info, camp.crop_focus_x)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{at}", "-i", str(episode),
         "-vf", vf_chain(rect),
         "-frames:v", "1", str(out)],
        check=True,
    )
    return rect


def cut_clip(episode: Path, start: float, end: float, info: MediaInfo,
             loud: LoudnessStats, camp: Campaign, out: Path,
             ass_path: Path | None = None, lead: float = 0.0):
    """Encode a single vertical clip with optional burned captions. `lead` shifts
    the start earlier (per-variant pacing tweak). H.264 CRF 18, AAC 192k, -14 LUFS."""
    rect = crop_rect(info, camp.crop_focus_x)
    ss = max(0.0, start - lead)
    dur = end - ss
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{ss}", "-i", str(episode),
         "-t", f"{dur}",
         "-vf", vf_chain(rect, ass_path),
         "-af", loudnorm_filter(loud, camp.loudness_lufs),
         "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
         "-movflags", "+faststart", str(out)],
        check=True,
    )
    return rect
