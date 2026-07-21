"""faster-whisper transcription with word-level timestamps, cached by file hash."""

import os
from pathlib import Path

from pydantic import BaseModel
from rich.progress import (
    BarColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn,
)

from . import cache

# Spec default is large-v3. Overridable for faster dev iteration on CPU
# (CLIPFARM_WHISPER_MODEL=small etc.); the cache key includes the model name.
MODEL_SIZE = os.environ.get("CLIPFARM_WHISPER_MODEL", "large-v3")


class Word(BaseModel):
    word: str
    start: float
    end: float
    probability: float


class Segment(BaseModel):
    start: float
    end: float
    text: str
    words: list[Word]


class Transcript(BaseModel):
    model: str
    language: str
    duration: float
    segments: list[Segment]

    def words(self) -> list[Word]:
        return [w for s in self.segments for w in s.words]

    def snap_to_word_edges(self, start: float, end: float) -> tuple[float, float]:
        """Expand [start, end] outward to the nearest word boundaries — never cut a word."""
        words = self.words()
        snapped_start, snapped_end = start, end
        for w in words:
            if w.start <= start < w.end:
                snapped_start = w.start
            if w.start < end <= w.end:
                snapped_end = w.end
        return snapped_start, snapped_end


def transcribe(path: Path, fhash: str, duration: float) -> Transcript:
    cache_name = f"transcript-{MODEL_SIZE}.json"
    if cached := cache.load(fhash, cache_name):
        return Transcript.model_validate(cached)

    from faster_whisper import WhisperModel

    model = WhisperModel(MODEL_SIZE, device="auto", compute_type="auto")
    seg_iter, info = model.transcribe(
        str(path),
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    segments: list[Segment] = []
    with Progress(
        TextColumn("[bold]transcribing"),
        BarColumn(),
        TextColumn("{task.completed:.0f}/{task.total:.0f}s"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    ) as progress:
        task = progress.add_task("transcribe", total=duration)
        for seg in seg_iter:
            segments.append(
                Segment(
                    start=seg.start,
                    end=seg.end,
                    text=seg.text.strip(),
                    words=[
                        Word(word=w.word.strip(), start=w.start, end=w.end,
                             probability=w.probability)
                        for w in (seg.words or [])
                    ],
                )
            )
            progress.update(task, completed=min(seg.end, duration))
        progress.update(task, completed=duration)

    transcript = Transcript(
        model=MODEL_SIZE,
        language=info.language,
        duration=duration,
        segments=segments,
    )
    cache.save(fhash, cache_name, transcript.model_dump())
    return transcript
