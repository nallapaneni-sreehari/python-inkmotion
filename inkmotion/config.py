"""Settings for image analysis (DrawConfig) and for the video (VideoConfig).

They are kept apart so changing only video settings reuses the cached strokes.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields

DEFAULT_SIGNATURE = "InkScape Art Studio"

ENGINE_VERSION = 6  # bump when stroke extraction changes, so cached strokes are rebuilt

STYLES = ("realistic", "pencil", "oil", "paint", "ballpoint", "outline", "ink", "hatch", "stipple", "single_line")

HAND_STYLES = ("classic", "rose", "umber")
SHIRTS = ("cotton", "linen", "plaid")
SKIN_TONES = ("light", "medium", "tan", "dark")

FORMATS = {
    "landscape": (1920, 1080),
    "shorts": (1080, 1920),
    "square": (1080, 1080),
    "4k": (3840, 2160),
}


@dataclass
class DrawConfig:
    style: str = "pencil"
    detail: float = 0.5          # 0 = only strong outlines, 1 = every fine edge
    blur: int = 5                # noise reduction (bilateral filter size, 0..9; 0 = off)
    contrast: float = 2.0        # CLAHE clip limit (0 = off)
    min_length: int = 20        # drop strokes shorter than this (pixels)
    simplify: float = 0.8        # line simplification tolerance (pixels)
    work_size: int = 1200        # longest side used for analysis
    shade_levels: int = 3        # hatch: number of tone layers
    hatch_spacing: int = 9       # hatch: distance between hatch lines
    stipple_dots: int = 12000    # stipple: maximum number of dots

    def key(self) -> str:
        """Hash of the settings; used to cache stroke data."""
        raw = json.dumps({**asdict(self), "engine": ENGINE_VERSION}, sort_keys=True).encode()
        return hashlib.sha1(raw).hexdigest()[:12]

    @classmethod
    def from_dict(cls, d: dict) -> "DrawConfig":
        names = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in d.items() if k in names})
        if cfg.style not in STYLES:
            raise ValueError(f"Unknown style '{cfg.style}'. Use one of: {', '.join(STYLES)}")
        return cfg


@dataclass
class VideoConfig:
    format: str = "landscape"
    fps: int = 30
    duration: float = 30.0       # total video length in seconds
    hold: float = 2.0            # seconds the finished drawing stays on screen
    margin: float = 0.06         # empty border around the drawing (fraction)
    ink_color: str = "#111111"
    paper_texture: bool = True
    show_pen: bool = True
    hand: bool = True            # a hand holds the pen (False: the pen alone)
    skin: str = "medium"         # hand skin tone: light, medium, tan, dark
    sleeve_color: str = "#2b3a55"
    hand_photo: str = ""         # PNG of a real hand holding a pen, used instead of the 3D hand
    line_scale: float = 1.0      # multiplies stroke thickness
    watermark: str = ""
    preview: bool = False        # quick low-resolution render
    show_original_at_end: bool = False  # fade the original image in at the end
    hand_style: str = "classic"
    shirt: str = "cotton"
    natural_hand: bool = True          # match the calibrated grip to each stroke
    signature: str = DEFAULT_SIGNATURE
    supplies: bool = True

    def size(self) -> tuple[int, int]:
        if self.format not in FORMATS:
            raise ValueError(f"Unknown format '{self.format}'. Use one of: {', '.join(FORMATS)}")
        w, h = FORMATS[self.format]
        if self.preview:
            s = 480 / min(w, h)
            w, h = int(w * s) // 2 * 2, int(h * s) // 2 * 2
        return w, h

    @classmethod
    def from_dict(cls, d: dict) -> "VideoConfig":
        if "natural_pencil" in d and "natural_hand" not in d:
            d = {**d, "natural_hand": d["natural_pencil"]}
        names = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in d.items() if k in names})
        cfg.size()  # validates format
        if not (1 <= cfg.duration <= 600):
            raise ValueError("Duration must be between 1 and 600 seconds")
        if cfg.fps not in (24, 25, 30, 60):
            raise ValueError("FPS must be 24, 25, 30 or 60")
        if not isinstance(cfg.signature, str) or len(cfg.signature) > 60:
            raise ValueError("Signature must be at most 60 characters")
        if cfg.hand_style not in HAND_STYLES or cfg.shirt not in SHIRTS:
            raise ValueError("Unknown hand style or shirt")
        if cfg.skin not in SKIN_TONES:
            raise ValueError(f"Skin tone must be one of: {', '.join(SKIN_TONES)}")
        return cfg
