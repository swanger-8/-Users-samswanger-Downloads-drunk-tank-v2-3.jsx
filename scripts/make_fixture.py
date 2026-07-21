#!/usr/bin/env python3
"""Synthesize a dev fixture podcast episode: scripted founder-advice beats + a
planted ad read, TTS'd to speech over a 16:9 talking-head frame with branding.

Not campaign footage — a stand-in to validate the pipeline end to end
(segment -> ad detection -> crop -> captions) on known content.

Because this sandbox can't fetch the whisper model, the generator also writes a
ground-truth word-timestamped transcript straight into clipfarm's disk cache
(derived from the actual synthesized audio durations). Real faster-whisper runs
automatically on real footage; here it's a cache hit, so the rest of the
pipeline runs unchanged.

    python scripts/make_fixture.py /path/to/out.mp4
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clipfarm import cache, transcribe as tr  # noqa: E402

PAUSE = 0.8  # silence inserted between passages (seconds)

# Each block is one spoken passage. "ad" blocks are the planted sponsor reads
# segmentation must detect and exclude. The advice blocks are deliberately
# self-contained so we can judge whether the segmenter finds real beats.
SCRIPT = [
    ("intro", "Welcome back to Trailblazers. I'm here with Geoff Woo. Geoff, "
              "let's get right into it."),
    ("advice", "Here's the thing most founders get wrong about fundraising. "
               "They treat it as a milestone instead of a tool. Raising money is "
               "not proof that your business works. It is fuel for a fire that is "
               "already burning. If you raise before you have real traction, you "
               "are just buying yourself a more expensive way to fail. Get to "
               "revenue first, then raise to pour gas on it."),
    ("advice", "The best hire I ever made had no experience in our industry at "
               "all. What she had was an almost irrational sense of ownership. "
               "When something broke at two in the morning, she fixed it without "
               "being asked. I learned that you cannot train ownership. You can "
               "train skills. So hire for the thing you cannot teach, and teach "
               "the rest."),
    ("ad", "This episode is brought to you by Athletic Greens. One scoop of A G "
           "one gives you all the vitamins and minerals you need to start your "
           "day. Go to athletic greens dot com slash trailblazers for a free "
           "one year supply of vitamin D and five free travel packs with your "
           "first purchase."),
    ("advice", "People obsess over their morning routine, but the real leverage "
               "is in your shutdown routine. At the end of every day I write down "
               "the one thing that has to move tomorrow. Just one. Because if "
               "everything is a priority, then nothing is. That single sentence "
               "does more for my focus than any productivity app ever has."),
    ("advice", "A contrarian take. Most advice tells you to follow your passion. "
               "I think that is backwards. Passion follows competence. You do not "
               "get passionate about something you are bad at. You get good at "
               "something, people start to respect you for it, and the passion "
               "shows up later. So pick something useful and get dangerously good "
               "at it first."),
    ("ad", "Quick word from our sponsor. If you are hiring, you should be using "
           "Ramp. Ramp is the corporate card that helps you spend less. Companies "
           "using Ramp save an average of five percent a year. Sign up today at "
           "ramp dot com."),
    ("advice", "The number that actually predicts whether a startup survives is "
               "not revenue growth. It is how fast the founders make decisions. "
               "I have watched teams with worse products beat better ones simply "
               "because they shipped and decided twice as fast. Speed of iteration "
               "compounds. Treat every slow decision as an interest payment you "
               "are making against your own runway."),
    ("outro", "Geoff, this has been fantastic. Thanks for coming on Trailblazers."),
]


def synth(text: str, wav: Path):
    # espeak-ng: clear, slightly slowed voice so whisper transcribes it cleanly.
    subprocess.run(
        ["espeak-ng", "-v", "en-us", "-s", "150", "-p", "45", "-g", "8",
         "-w", str(wav), text],
        check=True, capture_output=True,
    )


def wav_duration(w: Path) -> float:
    return float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(w)]).decode().strip())


def build_transcript(passages: list[tuple[str, float, float]]) -> tr.Transcript:
    """passages: (text, start, end). Split into sentence segments and distribute
    words within each sentence proportionally by character length."""
    segments = []
    for text, p_start, p_end in passages:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        total_chars = sum(len(s) for s in sentences) or 1
        cursor = p_start
        span = p_end - p_start
        for sent in sentences:
            s_dur = span * (len(sent) / total_chars)
            s_start, s_end = cursor, cursor + s_dur
            words = sent.split()
            wchars = sum(len(w) for w in words) or 1
            wc = s_start
            wlist = []
            for word in words:
                w_dur = s_dur * (len(word) / wchars)
                wlist.append(tr.Word(word=word, start=round(wc, 3),
                                     end=round(wc + w_dur, 3), probability=0.99))
                wc += w_dur
            segments.append(tr.Segment(start=round(s_start, 3), end=round(s_end, 3),
                                       text=sent, words=wlist))
            cursor = s_end
    return tr.Transcript(model=tr.MODEL_SIZE, language="en",
                         duration=passages[-1][2], segments=segments)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "fixture.mp4")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        wavs = []
        passages: list[tuple[str, float, float]] = []
        clock = 0.0
        for i, (_, text) in enumerate(SCRIPT):
            w = td / f"{i:02d}.wav"
            synth(text, w)
            d = wav_duration(w)
            passages.append((text, clock, clock + d))
            clock += d + PAUSE
            wavs.append(w)
            # short pause between passages so beats have clean boundaries
            pause = td / f"{i:02d}_pause.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                 "-i", "anullsrc=r=22050:cl=mono", "-t", str(PAUSE), str(pause)],
                check=True,
            )
            wavs.append(pause)

        concat = td / "list.txt"
        concat.write_text("".join(f"file '{w}'\n" for w in wavs))
        audio = td / "audio.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
             "-i", str(concat), "-ar", "44100", str(audio)],
            check=True,
        )

        # 16:9 talking-head frame sized to the audio: dark bg, an off-center
        # "speaker" block (so the crop has a subject to center on), Trailblazers
        # branding kept in frame.
        dur = float(subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(audio)]).decode().strip())
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "lavfi", "-i", f"color=c=0x141821:s=1280x720:r=30:d={dur}",
             "-i", str(audio),
             "-filter_complex",
             "color=c=0x2b3350:s=520x520:d=%f[spk];"
             "[0:v][spk]overlay=x=430:y=110[v1];"
             "[v1]drawbox=x=430:y=110:w=520:h=520:color=0x3a4470:t=6[v2];"
             "[v2]drawtext=text='TRAILBLAZERS':fontcolor=0xE8B84B:fontsize=44:"
             "x=64:y=52[v3];"
             "[v3]drawtext=text='Geoff Woo':fontcolor=white:fontsize=36:"
             "x=(w-text_w)/2:y=648[vout]" % dur,
             "-map", "[vout]", "-map", "1:a",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)],
            check=True,
        )

    # Write ground-truth transcript into clipfarm's cache so downstream stages
    # get a cache hit instead of calling whisper (model CDN is blocked here).
    transcript = build_transcript(passages)
    fhash = cache.file_hash(out)
    cache_name = f"transcript-{tr.MODEL_SIZE}.json"
    path = cache.save(fhash, cache_name, transcript.model_dump())
    print(f"wrote {out} ({dur:.1f}s)")
    print(f"seeded transcript cache: {path} "
          f"({len(transcript.segments)} segments, {len(transcript.words())} words)")


if __name__ == "__main__":
    main()
