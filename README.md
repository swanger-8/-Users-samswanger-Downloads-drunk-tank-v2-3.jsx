# clipfarm

Local CLI: turns a campaign-provided podcast episode into compliant vertical clips + a
submission manifest. Full spec in `clipfarm-spec.md` (see project handoff).

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e .
# system deps: ffmpeg + ffprobe on PATH
```

## Usage (stage 1 built so far)

```bash
clipfarm run episode.mp4 --campaign geoff-woo   # probe + loudness + transcribe (cached)
clipfarm words episode.mp4 --at 412.5 --window 8  # verify word timestamps vs source
clipfarm transcript episode.mp4                 # dump timestamped segments
```

First run downloads whisper large-v3 (~3GB) and transcribes; everything is cached in
`.clipfarm-cache/<filehash>/` so re-runs are instant.

## Status

- [x] probe + loudness measurement (two-pass loudnorm: measured now, applied at cut time)
- [x] transcribe (faster-whisper large-v3, word timestamps, cached by file hash)
- [ ] segmentation into advice beats
- [ ] vertical cut 9:16
- [ ] caption burn (.ass karaoke)
- [ ] variant generation + similarity validation
- [ ] manifest

Campaign configs live in `campaigns/*.yaml` — adding another Trailblazers guest is a new
YAML, not new code.
