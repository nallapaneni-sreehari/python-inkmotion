"""Command line: python -m inkmotion photo.jpg -o drawing.mp4 --style outline --format shorts"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from .config import DEFAULT_SIGNATURE, HAND_STYLES, SHIRTS, SKIN_TONES
from . import STYLES, FORMATS, DrawConfig, VideoConfig, extract_strokes, load_image, render_still, render_video


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="inkmotion", description="Turn an image into a pen-drawing video.")
    p.add_argument("image")
    p.add_argument("-o", "--out", help="output .mp4 (default: <image>_drawing.mp4)")
    p.add_argument("--style", choices=STYLES, default="pencil")
    p.add_argument("--detail", type=float, default=0.5, help="0..1")
    p.add_argument("--format", choices=list(FORMATS), default="landscape")
    p.add_argument("--duration", type=float, default=30)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--audio", help="background music file")
    p.add_argument("--signature", default=DEFAULT_SIGNATURE, help="final signature (empty to omit)")
    p.add_argument("--no-supplies", action="store_true", help="hide art supplies")
    p.add_argument("--watermark", default="")
    p.add_argument("--reveal", action="store_true", help="fade in the original image at the end")
    p.add_argument("--preview", action="store_true", help="fast low-resolution render")
    p.add_argument("--no-hand", action="store_true", help="show only the pen, without the hand")
    p.add_argument("--3d-hand", dest="procedural", action="store_true", help="use the adjustable 3D hand")
    p.add_argument("--hand-style", choices=HAND_STYLES, default="classic")
    p.add_argument("--shirt", choices=SHIRTS, default="cotton")
    p.add_argument("--skin", choices=SKIN_TONES, default="medium", help="skin tone of the drawing hand")
    p.add_argument("--hand-photo", help="PNG of a real hand holding a pen (transparent background is best)")
    p.add_argument("--svg", action="store_true", help="also save the strokes as SVG and a PNG of the final drawing")
    a = p.parse_args(argv)

    out = Path(a.out or Path(a.image).with_name(Path(a.image).stem + "_drawing.mp4"))
    dcfg = DrawConfig(style=a.style, detail=a.detail)
    vcfg = VideoConfig(format=a.format, duration=a.duration, fps=a.fps, watermark=a.watermark,
                       signature=a.signature, supplies=not a.no_supplies,
                       preview=a.preview, show_original_at_end=a.reveal, hand=not a.no_hand, skin=a.skin,
                       hand_style=a.hand_style, shirt=a.shirt,
                       hand_photo=a.hand_photo or "", natural_hand=not a.procedural)

    t0 = time.time()
    img = load_image(a.image)
    ss = extract_strokes(img, dcfg)
    print(f"strokes: {ss.stats()}  ({time.time() - t0:.1f}s)")
    if a.svg:
        out.with_suffix(".svg").write_text(ss.to_svg())
        cv2.imwrite(str(out.with_suffix(".png")), render_still(ss, vcfg))

    t1 = time.time()

    def prog(f: float) -> None:
        print(f"\rrendering {f * 100:5.1f}%", end="", flush=True)

    info = render_video(ss, vcfg, out, original=img, audio_path=a.audio, progress=prog)
    print(f"\nsaved {out}  {info['size'][0]}x{info['size'][1]}  ({time.time() - t1:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
