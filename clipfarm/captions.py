"""Stage 6: word-level karaoke captions rendered as an .ass file, burned in via
ffmpeg's subtitles filter (not drawtext-per-word)."""

from pathlib import Path

from .cut import OUT_H, OUT_W
from .transcribe import Transcript, Word

WORDS_PER_GROUP = 3          # 2-4 words visible at a time
CAPTION_Y_FRAC = 0.62        # vertical position (clear of TikTok UI + caption bar)

WHITE = "&H00FFFFFF"
ACCENT = "&H004BB8E8"        # gold E8B84B in ASS BGR
DIM = "&H00B8B8B8"

_HEADER = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {OUT_W}
PlayResY: {OUT_H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Karaoke,DejaVu Sans,64,{WHITE},&H00101010,&H80000000,1,1,6,3,5,90,90,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ts(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:d}:{m:02d}:{s:05.2f}"


def _group(words: list[Word], n: int) -> list[list[Word]]:
    return [words[i:i + n] for i in range(0, len(words), n)]


def build_ass(transcript: Transcript, clip_start: float, clip_end: float,
              ass_path: Path, y_frac: float = CAPTION_Y_FRAC):
    """Emit an .ass with karaoke word highlighting for the clip window.
    Times are rebased to clip-relative (clip_start -> 0)."""
    words = [w for w in transcript.words() if clip_start <= w.start < clip_end]
    y = int(OUT_H * y_frac)
    lines = [_HEADER]

    # Emit one event per word, spanning from that word's start until the next
    # word begins (gapless, non-overlapping — no ties at boundaries, no flicker).
    for gi, group in enumerate(_group(words, WORDS_PER_GROUP)):
        for j, active in enumerate(group):
            parts = []
            for w in group:
                color = ACCENT if w is active else WHITE
                parts.append(f"{{\\c{color}}}{w.word}")
            text = f"{{\\an5\\pos({OUT_W // 2},{y})}}" + " ".join(parts)
            start = active.start - clip_start
            if j + 1 < len(group):
                end = group[j + 1].start - clip_start
            else:
                # last word of the group: hold until the next group's first word
                nxt = _group(words, WORDS_PER_GROUP)[gi + 1][0] \
                    if (gi + 1) * WORDS_PER_GROUP < len(words) else None
                end = (nxt.start - clip_start) if nxt else (active.end - clip_start)
            lines.append(
                f"Dialogue: 0,{_ts(start)},{_ts(max(end, start + 0.05))},"
                f"Karaoke,,0,0,,,{text}\n"
            )
    ass_path.write_text("".join(lines))
    return ass_path


def required_string_present(caption: str, required: str) -> bool:
    return required in caption
