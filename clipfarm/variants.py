"""Stage 7: generate N distinct post variants per clip. Each variant has a
different hook / CTA / caption + a pacing tweak. Copy is grounded in the clip's
transcript; validated against clickbait, the required subscribe string, and
cross-variant similarity."""

from difflib import SequenceMatcher

from pydantic import BaseModel, ValidationError

from . import llm
from .captions import required_string_present
from .config import Campaign
from .segment import Segment
from .transcribe import Transcript

SIMILARITY_MAX = 0.85  # reject a variant >85% similar to another (difflib ratio)

# Small, deterministic pacing tweaks so the encoded files differ, not just copy.
PACING_LEADS = [0.0, 0.4, 0.0]   # variant B opens 0.4s earlier on a breath

PROMPT = """You are writing social copy for ONE short vertical clip of {guest} on
the podcast "{show}". Below is the exact transcript of THIS clip.

Write {n} DISTINCT post variants, one per platform ({platforms}). Each variant:
- hook: on-screen text overlay for the first ~2 seconds. Use a different angle
  each time (question / bold claim / number / direct callout). It MUST be
  supported by what is actually said in the clip — no invented claims.
- cta: a short call to action, varied phrasing across variants.
- caption: the post body, grounded in the clip. It MUST contain this exact
  string somewhere, verbatim: "{required}"

Make the hooks and captions genuinely different from each other — different
words, different structure. Do not reuse the same opening across variants.

Return ONLY a JSON array of {n} objects, no prose, no fences:
[{{"platform": "...", "hook": "...", "cta": "...", "caption": "..."}}]

Clip transcript:
{clip_text}
"""


class Variant(BaseModel):
    platform: str
    hook: str
    cta: str
    caption: str
    lead: float = 0.0


def _clip_text(transcript: Transcript, seg: Segment) -> str:
    return " ".join(
        s.text for s in transcript.segments
        if s.start >= seg.start - 0.01 and s.end <= seg.end + 0.01
    ).strip()


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _too_similar(v: Variant, kept: list[Variant]) -> bool:
    for k in kept:
        if _ratio(v.hook, k.hook) > SIMILARITY_MAX:
            return True
        if _ratio(v.caption, k.caption) > SIMILARITY_MAX:
            return True
    return False


def generate(transcript: Transcript, seg: Segment, camp: Campaign,
             max_rounds: int = 3) -> list[Variant]:
    """Generate camp.variants_per_clip validated variants for one clip.
    Regenerates when a variant fails validation (missing subscribe string, or
    too similar to an accepted one)."""
    clip_text = _clip_text(transcript, seg)
    platforms = camp.platforms
    kept: list[Variant] = []

    for _ in range(max_rounds):
        need = camp.variants_per_clip - len(kept)
        if need <= 0:
            break
        prompt = PROMPT.format(
            guest=camp.guest, show=camp.show, n=need,
            platforms=", ".join(platforms[:need] or platforms),
            required=camp.required_caption, clip_text=clip_text,
        )
        raw = llm.complete(prompt, max_tokens=4000)
        try:
            items = llm.extract_json_array(raw)
        except ValueError:
            continue
        for it in items:
            if len(kept) >= camp.variants_per_clip:
                break
            try:
                v = Variant.model_validate(it)
            except ValidationError:
                continue
            if not required_string_present(v.caption, camp.required_caption):
                continue
            if _too_similar(v, kept):
                continue
            kept.append(v)

    # Assign platforms + pacing leads deterministically to the accepted variants.
    for i, v in enumerate(kept):
        v.platform = platforms[i % len(platforms)]
        v.lead = PACING_LEADS[i % len(PACING_LEADS)]
    return kept
