from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from . import cache, cut, media, segment as seg, transcribe as tr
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
    for s in t.segments:
        console.print(f"[dim]{s.start:8.2f} → {s.end:8.2f}[/dim]  {s.text}")


@app.command()
def segment(
    episode: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    campaign: Annotated[str, typer.Option()] = "geoff-woo",
    force: Annotated[bool, typer.Option("--force", help="Re-run the LLM")] = False,
):
    """Segment the episode into advice beats and print them for review.
    Shows ad-flagged segments and which ones survive ranking."""
    camp = load_campaign(campaign)
    fhash = cache.file_hash(episode)
    info = media.probe(episode, fhash)
    transcript = tr.transcribe(episode, fhash, info.duration)

    console.print("[dim]segmenting…[/dim]")
    segments = seg.segment(transcript, camp, fhash, force=force)
    kept = seg.rank(segments, camp, camp.clips_default)
    kept_ids = {(round(s.start, 1), round(s.end, 1)) for s in kept}

    table = Table(title=f"{len(segments)} segments  →  {len(kept)} kept")
    table.add_column("#", justify="right")
    table.add_column("start", justify="right")
    table.add_column("end", justify="right")
    table.add_column("dur", justify="right")
    table.add_column("conf", justify="right")
    table.add_column("flag")
    table.add_column("point")
    for i, s in enumerate(segments):
        if s.is_ad:
            flag = "[red]AD[/red]"
        elif (round(s.start, 1), round(s.end, 1)) in kept_ids:
            flag = "[green]KEEP[/green]"
        else:
            flag = "[yellow]drop[/yellow]"
        table.add_row(
            str(i), f"{s.start:.1f}", f"{s.end:.1f}", f"{s.duration:.0f}s",
            f"{s.confidence:.2f}", flag, s.point,
        )
    console.print(table)


@app.command("crop-preview")
def crop_preview(
    episode: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    campaign: Annotated[str, typer.Option()] = "geoff-woo",
    out_dir: Annotated[Path, typer.Option()] = Path("out/preview"),
):
    """Render one 1080x1920 frame per kept segment so you can review the vertical
    crop before encoding full clips at volume."""
    camp = load_campaign(campaign)
    fhash = cache.file_hash(episode)
    info = media.probe(episode, fhash)
    transcript = tr.transcribe(episode, fhash, info.duration)
    segments = seg.segment(transcript, camp, fhash)
    kept = seg.rank(segments, camp, camp.clips_default)

    out_dir.mkdir(parents=True, exist_ok=True)
    rect = cut.crop_rect(info, camp.crop_focus_x)
    console.print(
        f"source {info.width}x{info.height} → crop {rect.w}x{rect.h} @ "
        f"({rect.x},{rect.y}) → scale 1080x1920  (focus_x={camp.crop_focus_x})"
    )
    for i, s in enumerate(kept):
        mid = (s.start + s.end) / 2
        frame = out_dir / f"{camp.output_prefix}_{i:02d}.png"
        # word-boundary-snapped bounds (proves the snapping path works end-to-end)
        snap_s, snap_e = transcript.snap_to_word_edges(s.start, s.end)
        cut.extract_frame(episode, mid, info, camp, frame)
        console.print(
            f"[green]{frame}[/green]  seg {snap_s:.1f}–{snap_e:.1f}s  ({s.point[:50]}…)"
        )
    console.print(f"\n[bold]{len(kept)} preview frames in {out_dir}[/bold]")


if __name__ == "__main__":
    app()
