from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from . import cache, media, transcribe as tr
from .config import load_campaign

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


def _stage1(episode: Path, target_lufs: float):
    console.print(f"[dim]hashing {episode.name}…[/dim]")
    fhash = cache.file_hash(episode)
    console.print(f"file hash: [bold]{fhash}[/bold]  (cache: {cache.CACHE_DIR / fhash})")

    info = media.probe(episode, fhash)
    console.print(
        f"probe: {info.duration:.1f}s  {info.width}x{info.height}@{info.fps:.2f}fps  "
        f"{info.vcodec}/{info.acodec} {info.sample_rate}Hz {info.channels}ch"
    )

    console.print("[dim]measuring loudness (pass 1)…[/dim]")
    loud = media.measure_loudness(episode, fhash, target_lufs)
    console.print(
        f"loudness: {loud.input_i:.1f} LUFS in → {target_lufs} LUFS target "
        f"(TP {loud.input_tp:.1f}, LRA {loud.input_lra:.1f})"
    )

    transcript = tr.transcribe(episode, fhash, info.duration)
    n_words = len(transcript.words())
    console.print(
        f"transcript: {len(transcript.segments)} segments, {n_words} words, "
        f"lang={transcript.language}, model={transcript.model}"
    )
    return fhash, info, loud, transcript


@app.command()
def run(
    episode: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    campaign: Annotated[str, typer.Option()] = "geoff-woo",
    clips: Annotated[Optional[int], typer.Option()] = None,
    variants: Annotated[Optional[int], typer.Option()] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
):
    """Full pipeline: probe → transcribe → segment → cut → captions → variants → manifest."""
    camp = load_campaign(campaign)
    console.print(f"[bold]{camp.show} x {camp.guest}[/bold]  ({camp.name})")
    _stage1(episode, camp.loudness_lufs)
    console.print(
        "\n[yellow]Stage 1 complete (probe + loudness + transcript, cached)."
        "\nSegmentation/cutting/variants not built yet — verify timestamps first "
        "with `clipfarm words`.[/yellow]"
    )


@app.command()
def words(
    episode: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    at: Annotated[float, typer.Option(help="Center time in seconds")] = 0.0,
    window: Annotated[float, typer.Option(help="Seconds either side of --at")] = 8.0,
):
    """Print word-level timestamps around a point in the episode — for verifying
    the transcript against the source file."""
    fhash = cache.file_hash(episode)
    info = media.probe(episode, fhash)
    transcript = tr.transcribe(episode, fhash, info.duration)

    lo, hi = max(0.0, at - window), at + window
    table = Table(title=f"words {lo:.1f}s – {hi:.1f}s")
    table.add_column("start", justify="right")
    table.add_column("end", justify="right")
    table.add_column("word")
    table.add_column("prob", justify="right")
    for w in transcript.words():
        if lo <= w.start <= hi:
            table.add_row(f"{w.start:.2f}", f"{w.end:.2f}", w.word, f"{w.probability:.2f}")
    console.print(table)


@app.command()
def transcript(
    episode: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
):
    """Dump the full transcript as timestamped segments."""
    fhash = cache.file_hash(episode)
    info = media.probe(episode, fhash)
    t = tr.transcribe(episode, fhash, info.duration)
    for seg in t.segments:
        console.print(f"[dim]{seg.start:8.2f} → {seg.end:8.2f}[/dim]  {seg.text}")


if __name__ == "__main__":
    app()
