"""Stage 3-4: segment the transcript into self-contained advice beats via LLM,
flag ad reads, then score/rank/dedupe. Cached by file hash."""

from pydantic import BaseModel, ValidationError

from . import cache, llm
from .config import Campaign
from .transcribe import Transcript

PROMPT = """You are selecting clip-worthy moments from a podcast transcript.
The guest is {guest} on the show "{show}".

Below is the transcript with word-level timestamps. Find self-contained moments
where the guest makes ONE clear point: a piece of advice, a contrarian take, a
specific number, or a short story with a takeaway.

Rules:
- Each segment must be {min:.0f} to {max:.0f} seconds long.
- It must make complete sense with ZERO context from the rest of the episode.
- start must be on a sentence boundary (the beginning of a spoken sentence).
- Flag is_ad = true for sponsor reads, promo codes, discount offers, or
  "this episode is brought to you by" style advertising. These will be excluded.
- confidence is 0.0-1.0: how strong and self-contained the moment is.
- point: one sentence describing the single point made.
- why_it_works: one sentence on why it would retain a short-form viewer.

Return ONLY a JSON array, no prose, no markdown fences. Schema per item:
{{"start": <sec>, "end": <sec>, "point": "...", "why_it_works": "...",
  "is_ad": <bool>, "confidence": <float>}}

Transcript:
{transcript}
"""


class Segment(BaseModel):
    start: float
    end: float
    point: str
    why_it_works: str = ""
    is_ad: bool = False
    confidence: float = 0.5

    @property
    def duration(self) -> float:
        return self.end - self.start


def _transcript_text(t: Transcript) -> str:
    # Compact timestamped lines keep the prompt small but preserve boundaries.
    return "\n".join(f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in t.segments)


def _overlap_ratio(a: Segment, b: Segment) -> float:
    lo, hi = max(a.start, b.start), min(a.end, b.end)
    inter = max(0.0, hi - lo)
    shorter = min(a.duration, b.duration) or 1.0
    return inter / shorter


def segment(transcript: Transcript, camp: Campaign, fhash: str,
            force: bool = False) -> list[Segment]:
    cache_name = "segments.json"
    if not force and (cached := cache.load(fhash, cache_name)):
        return [Segment.model_validate(s) for s in cached["segments"]]

    prompt = PROMPT.format(
        guest=camp.guest, show=camp.show,
        min=camp.clip_seconds_min, max=camp.clip_seconds_max,
        transcript=_transcript_text(transcript),
    )
    raw = llm.complete(prompt, max_tokens=8000)
    items = llm.extract_json_array(raw)

    segs: list[Segment] = []
    for it in items:
        try:
            segs.append(Segment.model_validate(it))
        except ValidationError:
            continue
    cache.save(fhash, cache_name, {"segments": [s.model_dump() for s in segs]})
    return segs


def rank(segments: list[Segment], camp: Campaign, top_n: int) -> list[Segment]:
    """Drop ads, drop >20% overlaps with already-kept segments, rank by
    confidence, keep top N."""
    candidates = [
        s for s in segments
        if not s.is_ad and camp.clip_seconds_min <= s.duration <= camp.clip_seconds_max
    ]
    candidates.sort(key=lambda s: s.confidence, reverse=True)

    kept: list[Segment] = []
    for s in candidates:
        if any(_overlap_ratio(s, k) > 0.20 for k in kept):
            continue
        kept.append(s)
        if len(kept) >= top_n:
            break
    return kept
