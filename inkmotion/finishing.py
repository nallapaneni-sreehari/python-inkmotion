"""Stationery in the paper margins and the final hand-lettered signature."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .strokes import trace_skeleton


@lru_cache(maxsize=1)
def _supplies():
    path = Path(__file__).with_name("assets") / "props.png"
    sheet = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
    # Transparent gutters separate the eraser, shavings, palette and brushes.
    return (sheet[:612, :625], sheet[:612, 630:], sheet[628:, :625], sheet[620:, 640:])


def _place(frame, item, cx, cy, side):
    """Downsample premultiplied colours and composite a soft contact shadow."""
    size = round(side)
    if size < 8:
        return
    alpha = item[..., 3:4].astype(np.float32) / 255
    src = np.concatenate((item[..., :3] * alpha, alpha), axis=2)
    src = cv2.resize(src, (size, size), interpolation=cv2.INTER_AREA)
    pad = max(3, round(side * 0.11))
    src = cv2.copyMakeBorder(src, pad, pad, pad, pad, cv2.BORDER_CONSTANT)
    a = src[..., 3]
    shadow = cv2.GaussianBlur(a, (0, 0), max(1, side * 0.026))
    shadow = np.roll(shadow, (round(side * 0.042), round(side * 0.022)), axis=(0, 1))
    x, y = round(cx - size / 2) - pad, round(cy - size / 2) - pad
    h, w = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + src.shape[1]), min(h, y + src.shape[0])
    crop = np.s_[y0-y:y1-y, x0-x:x1-x]
    dst = frame[y0:y1, x0:x1]
    weight = (1 - a[crop]) * (1 - 0.34 * shadow[crop])
    dst[:] = np.clip(src[crop][..., :3] + dst * weight[..., None], 0, 255)


def decorate(frame, medium, offset):
    """Use the roomier margin. Keep the bottom right clear for the signature."""
    h, w = frame.shape[:2]
    unit = min(w, h)
    left, top = offset
    eraser, shavings, palette, brushes = _supplies()
    painting = medium in ("oil", "paint")
    first, second = (palette, brushes) if painting else (eraser, shavings)
    # Clip even the soft shadows to the paper margin.
    if left > top:
        frame = frame[:, :int(left)]
        size = min(unit * (0.37 if painting else 0.21), left * 0.88)
        x = min(left * 0.48, unit * 0.24)
        _place(frame, first, x, h * 0.26, size)
        _place(frame, second, x * 1.15, h * (0.65 if painting else 0.48),
               min(left * 0.79, unit * (0.40 if painting else 0.19)))
    else:
        frame = frame[:int(top)]
        size = min(unit * (0.32 if painting else 0.205), top * 0.88)
        _place(frame, first, w * 0.18, top / 2, size)
        _place(frame, second, w * (0.78 if painting else 0.42), top / 2,
               min(top * 0.86, unit * (0.33 if painting else 0.18)))


def _lettering(text):
    # Render a script master independent of the output resolution.
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(str(Path(__file__).with_name("assets") / "DancingScript.ttf"), 96)
    if any(ord(c) > 0x024f for c in text):
        for name in ("segoesc.ttf", "DejaVuSans.ttf", "Arial.ttf"):
            try:
                font = ImageFont.truetype(name, 96)
                break
            except OSError:
                continue
    x0, y0, x1, y1 = font.getbbox(text)
    mask = Image.new("L", (x1-x0+20, y1-y0+20))
    ImageDraw.Draw(mask).text((10-x0, 10-y0), text, font=font, fill=255)
    return np.asarray(mask)


def signature_paths(text, width, height, margin):
    """Trace an editable signature into real pen paths in output coordinates."""
    text = " ".join(text.split())
    if not text:
        return []
    mask = _lettering(text)
    skeleton = cv2.ximgproc.thinning((mask > 100).astype(np.uint8) * 255)
    paths = trace_skeleton(skeleton)
    # Thinning often leaves a single pixel for an i dot or a period.
    isolated = (skeleton > 0) & (cv2.boxFilter(skeleton, cv2.CV_32F, (3, 3), normalize=False) == 255)
    for y, x in np.argwhere(isolated):
        paths.append(np.array([[x, y], [x + 1, y]], np.float32))
    if not paths:
        return []
    # Write left to right, keeping the loops and cross strokes with their letters.
    paths.sort(key=lambda p: p[:, 0].min())
    paths = [p if p[0, 0] <= p[-1, 0] else p[::-1] for p in paths]
    points = np.vstack(paths)
    lo, hi = points.min(0), points.max(0)
    u = min(width, height)
    scale = min(0.06 * u / 96, 0.43 * u / max(1, hi[0] - lo[0]),
                min(0.052 * u, max(0.035, margin * 0.73) * height) / max(1, hi[1] - lo[1]))
    corner = np.array([width - 0.037 * u, height - max(0.012*u, min(0.06*u, margin*height*0.23))])
    return [(p - hi) * scale + corner for p in paths]
