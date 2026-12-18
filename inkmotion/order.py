"""Work down the subject, then back up through the background."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .strokes import Stroke


def _greedy(strokes: list[Stroke], pos: np.ndarray) -> tuple[list[Stroke], np.ndarray]:
    n = len(strokes)
    starts = np.array([s.points[0] for s in strokes], np.float64)
    ends = np.array([s.points[-1] for s in strokes], np.float64)
    left = np.ones(n, bool)
    out = []
    for _ in range(n):
        ds = np.hypot(*(starts - pos).T)
        de = np.hypot(*(ends - pos).T)
        ds[~left] = np.inf
        de[~left] = np.inf
        i, j = int(np.argmin(ds)), int(np.argmin(de))
        if ds[i] <= de[j]:
            s = strokes[i]
        else:
            i = j
            s = strokes[i]
            s.reverse()
        left[i] = False
        out.append(s)
        pos = s.points[-1].astype(np.float64)
    return out, pos


def _serpentine(dots: list[Stroke], band: float = 24.0) -> list[Stroke]:
    """Dots are drawn row band by row band, alternating direction."""
    def key(s: Stroke):
        x, y = s.points[0]
        row = int(y // band)
        return (row, x if row % 2 == 0 else -x)
    return sorted(dots, key=key)


def _tiled(strokes: list[Stroke], pos: np.ndarray, tile: float = 90.0) -> tuple[list[Stroke], np.ndarray]:
    """Large groups (thousands of paint strokes): work tile by tile in a snake
    pattern, nearest-first inside each tile - like an artist working one area
    at a time, and fast to compute."""
    tiles: dict[tuple[int, int], list[Stroke]] = {}
    for s in strokes:
        x, y = s.points[0]
        tiles.setdefault((int(y // tile), int(x // tile)), []).append(s)
    out = []
    for row in sorted({r for r, _ in tiles}):
        cols = sorted(c for r, c in tiles if r == row)
        for col in (cols if row % 2 == 0 else cols[::-1]):
            ordered, pos = _greedy(tiles[(row, col)], pos)
            out += ordered
    return out, pos


def _short_sections(strokes: list[Stroke], height: float) -> list[Stroke]:
    """Break long paths at existing points, retaining pressure at joins."""
    out = []
    for s in strokes:
        limit = height * 0.65 if s.kind == "paint" else height
        if len(s.points) < 3 or np.ptp(s.points[:, 1]) <= limit:
            out.append(s)
            continue
        start = 0
        lo = hi = s.points[0, 1]
        for i, y in enumerate(s.points[1:, 1], 1):
            lo, hi = min(lo, y), max(hi, y)
            if hi - lo >= limit or i == len(s.points) - 1:
                section = slice(start, i + 1)
                out.append(replace(s, points=s.points[section],
                                   widths=None if s.widths is None else s.widths[section]))
                start, lo, hi = i, y, y
    return out


def foreground_mask(img: np.ndarray) -> np.ndarray | None:
    """Find a coherent foreground. Return None for an ambiguous or flat scene."""
    h, w = img.shape[:2]
    scale = min(1.0, 480 / max(h, w))
    if min(h, w) * scale < 24:
        return None
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    height, width = small.shape[:2]
    if np.max(np.ptp(small.reshape(-1, 3), axis=0)) < 16:
        return None

    # A soft spatial prior lets the actual silhouette reach the image edges.
    y, x = np.ogrid[:height, :width]
    centre = ((x / width - 0.5) / 0.39) ** 2 + ((y / height - 0.55) / 0.48) ** 2 < 1
    labels = np.where(centre, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    try:
        cv2.setRNGSeed(4)
        cv2.grabCut(small, labels, None, None, None, 5, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    mask = labels & 1
    # Ignore tiny background islands but retain multiple substantial subjects.
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = areas >= max(mask.size * 0.012, areas[1:].max(initial=0) * 0.12)
    keep[0] = False
    mask = keep[ids].astype(np.uint8)
    if not 0.035 <= mask.mean() <= 0.90:
        return None
    # Reject a sky/ground split, a nearly full border, and cuts across
    # smooth gradients with no visible edge supporting the segmentation.
    if any(np.mean(mask.mean(axis=axis) > 0.98) > 0.12 for axis in (0, 1)):
        return None
    kernel = np.ones((5, 5), np.uint8)
    boundary = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel) > 0
    contrast = cv2.morphologyEx(small, cv2.MORPH_GRADIENT, kernel).max(axis=2)
    if not boundary.any() or np.mean(contrast[boundary] >= 18) < 0.55:
        return None
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def split_strokes(strokes: list[Stroke], mask: np.ndarray) -> tuple[list[Stroke], list[Stroke]]:
    """Split crossing paths at the silhouette, sharing the join and pressure."""
    subject, background = [], []
    if not strokes:
        return subject, background
    h, w = mask.shape
    points = np.rint(np.concatenate([s.points for s in strokes])).astype(int)
    inside = mask[points[:, 1].clip(0, h - 1), points[:, 0].clip(0, w - 1)]
    offset = 0
    for stroke in strokes:
        pts = stroke.points
        flags = inside[offset:offset + len(pts)]
        offset += len(pts)
        changes = np.flatnonzero(flags[1:] != flags[:-1]) + 1
        if not len(changes):
            (subject if flags[0] else background).append(stroke)
            continue
        # A midpoint shared by successive runs avoids gaps in long brush paths.
        first = 0
        for last in [*changes, len(pts)]:
            def section(data):
                part = data[first:last]
                if first:
                    part = np.concatenate([data[first-1:first+1].mean(axis=0, keepdims=True), part])
                if last < len(data):
                    part = np.concatenate([part, data[last-1:last+1].mean(axis=0, keepdims=True)])
                return part
            piece = replace(stroke, points=section(pts),
                            widths=None if stroke.widths is None else section(stroke.widths))
            (subject if flags[first] else background).append(piece)
            first = last
    return subject, background


def order_strokes(strokes: list[Stroke], *, continuous: bool = False,
                  bottom_up: bool = False) -> list[Stroke]:
    if not strokes:
        return []
    top = min(s.points[:, 1].min() for s in strokes)
    bottom = max(s.points[:, 1].max() for s in strokes)
    left = min(s.points[:, 0].min() for s in strokes)
    right = max(s.points[:, 0].max() for s in strokes)
    centre = (left + right) / 2
    span = max(float(bottom - top), 1.0)
    band = span / 9
    start = np.array([centre, bottom if bottom_up else top], np.float64)
    # Keep simple shapes and continuous-line paths intact.
    if not continuous and len(strokes) > 40:
        strokes = _short_sections(strokes, span * 0.15)

    groups: dict[tuple[int, int], list[Stroke]] = {}
    for s in strokes:
        x, y = s.points.mean(axis=0)
        # Bow each region around the centre so the crown leads the sides.
        offset = 0.48 * band * abs(x - centre) / max(1, (right - left) / 2)
        distance = bottom - y if bottom_up else y - top
        if s.kind == "paint":
            edge = bottom - s.points[:, 1].max() if bottom_up else s.points[:, 1].min() - top
            distance = edge - s.px / 2
        row = max(0, int((distance + offset) // band))
        # Pencil shading can accumulate locally, without sweeping back
        # across the entire region for each darkness level.
        priority = 3 if s.kind == "shade" and not s.brush else s.priority
        groups.setdefault((row, priority), []).append(s)

    pos = start
    out = []
    for key in sorted(groups):
        group = groups[key]
        if all(s.kind == "dot" for s in group):
            ordered = _serpentine(group)
            if bottom_up:
                ordered.reverse()
            pos = ordered[-1].points[-1].astype(np.float64)
        elif len(group) > 700:
            ordered, pos = _tiled(group, pos, tile=max(24, band))
        else:
            ordered, pos = _greedy(group, pos)
        out.extend(ordered)
    return out
