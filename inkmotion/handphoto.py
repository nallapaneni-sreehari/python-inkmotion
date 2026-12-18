"""Hands from photos: a cut-out photo of a real hand holding a pen, used instead of the 3D hand.

Best input: a PNG with a transparent background. A photo on a plain, even background (white, green,
grey) also works: the background is removed automatically. One image may hold several hands; each
becomes its own cut-out.

For every hand the pen tip and the wrist (where the photo stops) are found automatically:
  - the wrist is the far end of the wide part of the shape, away from the palm;
  - the pen tip is the point of the outline furthest from the wrist.
A sleeve is drawn over the wrist so the arm runs off the frame like the 3D hand's does, and the hand
is turned so its forearm points to the lower right.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .config import HAND_STYLES
from .hand import CUFF, FORE, WRIST, Sprite, cast_shadow, sleeve_strip

TIP_TO_HEM = float(np.linalg.norm(WRIST + FORE * CUFF))   # the 3D hand's tip-to-sleeve span, hand units
ASSETS = Path(__file__).with_name("assets")
HAND_GRIPS = {
    style: {tool: ASSETS / (f"{tool}.png" if style == "classic" else f"{style}-{tool}.png")
            for tool in ("pencil", "brush", "pen")}
    for style in HAND_STYLES
}
GRIPS = HAND_GRIPS["classic"]
BUILTIN_TOOLS = {path: tool for grips in HAND_GRIPS.values() for tool, path in grips.items()}


# ---------------------------------------------------------------- reading and cutting out
def decode_image(data: bytes) -> np.ndarray:
    """Image bytes -> BGRA uint8."""
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise ValueError("This file could not be read as an image")
    if im.dtype == np.uint16:
        im = (im // 257).astype(np.uint8)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 3:
        im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
    return im


def read_image(path: str | Path) -> np.ndarray:
    return decode_image(np.fromfile(str(path), np.uint8).tobytes())


def _remove_background(bgr: np.ndarray) -> np.ndarray:
    """Alpha for a photo on a plain background (colour key from the border, refined with GrabCut)."""
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    b = max(2, min(h, w) // 100)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, 0)
    spread = np.percentile(np.linalg.norm(border - bg, axis=1), 90)
    if spread > 22:
        raise ValueError("The background is not plain. Use a PNG with a transparent background, "
                         "or a photo of the hand on a plain white, grey or green background.")
    d = np.linalg.norm(lab - bg, axis=2)
    thr = max(16.0, 2.5 * spread)
    gc = np.where(d > thr * 1.6, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    gc[d < thr * 0.5] = cv2.GC_BGD
    gc[:b], gc[-b:], gc[:, :b], gc[:, -b:] = cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD, cv2.GC_BGD
    if (gc == cv2.GC_PR_FGD).sum() < 100:
        raise ValueError("No hand was found in this image")
    cv2.setRNGSeed(1)
    try:
        cv2.grabCut(bgr, gc, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 4,
                    cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        pass
    fg = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.float32)
    return (cv2.GaussianBlur(fg, (0, 0), 0.8) * 255).astype(np.uint8)


def _bleed(bgra: np.ndarray) -> np.ndarray:
    """Replace the hidden colour of transparent pixels with the hand's own edge colour (no halos)."""
    a = bgra[..., 3].astype(np.float32) / 255
    solid = (a > 0.6).astype(np.float32)
    rgb = bgra[..., :3].astype(np.float32)
    out = rgb.copy()
    for sig in (2, 6, 18):
        w = cv2.GaussianBlur(solid, (0, 0), sig)
        fill = cv2.GaussianBlur(rgb * solid[..., None], (0, 0), sig) / np.maximum(w, 1e-6)[..., None]
        todo = (solid < 0.5) & (w > 1e-3)
        out[todo] = fill[todo]
        solid = np.maximum(solid, (w > 1e-3).astype(np.float32))
        rgb = out
    res = bgra.copy()
    res[..., :3] = np.clip(out, 0, 255).astype(np.uint8)
    return res


def cut_out(img: np.ndarray, max_hands: int = 8) -> list[np.ndarray]:
    """Split an image into one BGRA cut-out per hand (in reading order)."""
    img = img.copy()
    a = img[..., 3]
    if (a < 20).mean() < 0.02:                                       # no transparency: plain background
        img[..., 3] = a = _remove_background(img[..., :3])
    top = np.percentile(a[a > 0], 99) if (a > 0).any() else 255
    if top < 255:                                                     # e.g. alpha that tops out at 253
        img[..., 3] = a = np.clip(a.astype(np.float32) * 255 / max(top, 1), 0, 255).astype(np.uint8)
    mask = (a > 128).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        raise ValueError("No hand was found in this image")
    big = st[1:, 4].max()
    keep = [i for i in range(1, n) if st[i, 4] >= max(0.15 * big, 0.002 * mask.size)]
    keep = sorted(keep, key=lambda i: -st[i, 4])[:max_hands]
    H, W = mask.shape
    # reading order: rows of hands, left to right
    keep.sort(key=lambda i: cen[i][1])
    rows, cur = [], []
    for i in keep:
        if cur and cen[i][1] > st[cur[0], 1] + st[cur[0], 3]:
            rows.append(cur)
            cur = []
        cur.append(i)
    rows.append(cur)
    order = [i for r in rows for i in sorted(r, key=lambda i: cen[i][0])]
    out = []
    for i in order:
        x, y, w, h = st[i, :4]
        m = int(0.03 * max(w, h)) + 4
        x0, y0, x1, y1 = max(x - m, 0), max(y - m, 0), min(x + w + m, W), min(y + h + m, H)
        crop = img[y0:y1, x0:x1].copy()
        own = cv2.dilate((lab[y0:y1, x0:x1] == i).astype(np.uint8), np.ones((5, 5), np.uint8))
        crop[..., 3] = crop[..., 3] * own
        out.append(_bleed(crop))
    return out


# ---------------------------------------------------------------- finding the tip and the wrist
def analyse(bgra: np.ndarray) -> dict:
    """Pen tip, wrist (sleeve hem), forearm direction and arm width, in the cut-out's pixels."""
    mask = (bgra[..., 3] > 128).astype(np.uint8)
    if mask.sum() < 100:
        raise ValueError("No hand was found in this image")
    dt = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ys, xs = np.nonzero(mask)
    wts = dt[ys, xs] ** 2
    C = np.array([(xs * wts).sum(), (ys * wts).sum()]) / wts.sum()   # the palm
    maxdt = float(dt.max())
    cnts, _ = cv2.findContours(np.pad(mask, 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float64) - 1
    H, W = mask.shape

    def inside(pts):
        q = np.round(pts).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        res = np.zeros(len(q), bool)
        res[ok] = mask[q[ok, 1], q[ok, 0]] > 0
        return res

    # the wrist: a long straight piece of outline (the photo's crop edge) with thick arm behind it
    poly = cv2.approxPolyDP(cnt.astype(np.float32).reshape(-1, 1, 2), 1.5, True).reshape(-1, 2).astype(np.float64)
    best, E, fore, arm = 0.0, None, None, 0.0
    for i in range(len(poly)):
        p0, p1 = poly[i], poly[(i + 1) % len(poly)]
        L = np.linalg.norm(p1 - p0)
        if L < 0.6 * maxdt:
            continue
        m = (p0 + p1) / 2
        n = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / L
        if not inside(m[None] + n * 3)[0]:
            n = -n                                                     # n points into the hand
        u = np.linspace(-0.35, 0.35, 5)
        depth = np.linspace(0.08, 0.5, 8)
        pts = np.array([m + (p1 - p0) * a_ + n * L * d for a_ in u for d in depth])
        solid = inside(pts).mean()
        if solid < 0.85:
            continue
        axis = 1.5 if min(abs(p1 - p0)) <= 1.0 else 1.0                # crop edges are horizontal or vertical
        score = L * solid * axis * (0.5 + np.linalg.norm(m - C) / (maxdt * 4))
        if score > best:
            best, E, fore, arm = score, m, -n, L
    if E is None:                                                      # no clean cut: far end of the hand body
        r = max(3, int(1.2 * maxdt))
        local = cv2.dilate(dt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        ci = np.clip(cnt.astype(int), 0, [W - 1, H - 1])
        dist = np.linalg.norm(cnt - C, axis=1)
        wide = local[ci[:, 1], ci[:, 0]] >= 0.55 * maxdt
        far = wide & (dist >= 0.85 * dist[wide].max())
        E = cnt[far].mean(0)
        fore = (E - C) / (np.linalg.norm(E - C) + 1e-9)
        arm = 1.4 * maxdt

    # the pen tip: the thin, pointed end furthest from the wrist
    rt = max(2, int(0.25 * maxdt))
    near = cv2.dilate(dt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rt + 1, 2 * rt + 1)))
    ci = np.clip(cnt.astype(int), 0, [W - 1, H - 1])
    thin = near[ci[:, 1], ci[:, 0]] < 0.2 * maxdt
    d = np.linalg.norm(cnt - E, axis=1)
    tip = cnt[np.argmax(np.where(thin, d, d * 0.5))]
    hem = E - fore * 0.22 * arm
    return _check_wrist(bgra, {"tip": [round(float(tip[0]), 1), round(float(tip[1]), 1)],
            "hem": [round(float(hem[0]), 1), round(float(hem[1]), 1)],
            "fore": [round(float(fore[0]), 4), round(float(fore[1]), 4)],
            "arm_width": round(float(arm), 1)})


def _check_wrist(img: np.ndarray, info: dict) -> dict:
    """Repair a side of the arm mistaken for the cuff, including saved uploads."""
    tip = np.asarray(info["tip"], float)
    axis = np.asarray(info["hem"]) - tip
    length = np.linalg.norm(axis)
    if length < 1 or axis @ info["fore"] > 0.35 * length:
        return info
    # Locate the centre of the thick forearm just inward of the suspect edge.
    y, x = np.nonzero(img[..., 3] > 128)
    if not len(x):
        return info
    points = np.column_stack((x, y)) - tip
    axis /= length
    along = points @ axis
    section = points[(along > 0.78 * length) & (along < 0.82 * length)]
    if len(section) < 10:
        return info
    centre = section.mean(axis=0)
    fore = centre / np.linalg.norm(centre)
    across = section @ [-fore[1], fore[0]]
    width = np.ptp(across)
    if width < 1:
        return info
    return {**info, "hem": (tip + centre).tolist(), "fore": fore.tolist(), "arm_width": float(width)}


def load_hand(path: str | Path) -> tuple[np.ndarray, dict]:
    """A prepared cut-out (hand.png + hand.json from the web app) or any hand image (first hand)."""
    path = Path(path)
    img = read_image(path)
    side = path.with_suffix(".json")
    info = json.loads(side.read_text()) if side.exists() else None
    if info and all(k in info for k in ("tip", "hem", "fore", "arm_width")):
        return img, _check_wrist(img, info)
    hand = cut_out(img)[0]
    found = analyse(hand)
    if info and "tip" in info:
        found["tip"] = info["tip"]
    return hand, found


# ---------------------------------------------------------------- the sprite
def photo_sprite(path: str | Path, sleeve: tuple, R: int) -> Sprite:
    p = Path(path)
    side = p.with_suffix(".json")
    stamp = (p.stat().st_mtime, side.stat().st_mtime if side.exists() else 0)
    return _photo_sprite(str(p), stamp, tuple(sleeve), R)


@lru_cache(maxsize=6)
def _photo_sprite(path: str, stamp, sleeve: tuple, R: int) -> Sprite:
    img, info = load_hand(path)
    tip, hem = np.array(info["tip"], float), np.array(info["hem"], float)
    fore = np.array(info["fore"], float)
    fore /= np.linalg.norm(fore)
    span = max(np.linalg.norm(hem - tip), 1.0)
    scale = TIP_TO_HEM * R / span                                     # same size as the 3D hand
    tool = BUILTIN_TOOLS.get(Path(path))
    if tool:
        img = _bleed(img)
    img = cv2.resize(img, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    tip, hem, arm = tip * scale, hem * scale, info["arm_width"] * scale
    pad = int(0.35 * R)
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    img[:pad, :, 3] = img[-pad:, :, 3] = 0
    img[:, :pad, 3] = img[:, -pad:, 3] = 0
    tip, hem = tip + pad, hem + pad
    A = img[..., 3].astype(np.float32) / 255
    h, w = A.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    along = (xx - hem[0]) * fore[0] + (yy - hem[1]) * fore[1]
    A *= np.clip((0.25 * arm - along) / 2.0, 0, 1)                    # nothing sticks out past the sleeve
    rgb = np.ascontiguousarray(img[..., :3])
    shadow = cast_shadow(A, tip, R, hem, fore, height=0.055)
    r = 0.62 * arm
    strip, strip_sh, v0, v0s = sleeve_strip(R, sleeve, r)
    paint = None
    if tool == "brush":
        # Project onto the bristles from the point to the ferrule, in source pixels.
        x0, y0 = int(tip[0] - 4), int(tip[1] - 130 * scale - 4)
        patch = np.s_[y0:int(tip[1] + 5), x0:int(tip[0] + 145 * scale + 5)]
        base = rgb[patch].astype(np.float32)
        distance = ((xx[patch] - tip[0]) * 0.78 - (yy[patch] - tip[1]) * 0.625) / scale
        cover = np.clip((128 - distance) / 55, 0, 1)
        light = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
        paint = (y0, x0, cover, np.clip(light / 130, 0.5, 1.2), np.maximum(light - 155, 0) * 0.5, base)
    return Sprite(rgb, A, shadow, tip, float(R), paint, strip, strip_sh, v0, v0s, hem, fore, r)
