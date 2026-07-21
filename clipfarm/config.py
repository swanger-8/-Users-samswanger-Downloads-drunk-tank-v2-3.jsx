from pathlib import Path

import yaml
from pydantic import BaseModel

CAMPAIGNS_DIR = Path("campaigns")


class Campaign(BaseModel):
    name: str
    show: str
    guest: str
    platforms: list[str]
    required_caption: str
    clip_seconds_min: float = 20
    clip_seconds_max: float = 75
    clips_default: int = 8
    variants_per_clip: int = 3
    loudness_lufs: float = -14.0
    crop_focus_x: float = 0.5
    output_prefix: str = "clip"


def load_campaign(name: str) -> Campaign:
    path = CAMPAIGNS_DIR / f"{name}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in CAMPAIGNS_DIR.glob("*.yaml"))
        raise FileNotFoundError(
            f"No campaign config at {path}. Available: {', '.join(available) or 'none'}"
        )
    return Campaign.model_validate(yaml.safe_load(path.read_text()))
