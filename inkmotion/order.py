"""Drawing order: structure first, then details, then shading.

Within each priority group the pen goes to the nearest unfinished stroke
(it may draw a stroke backwards) so it does not jump around the page.
"""
from __future__ import annotations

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


def order_strokes(strokes: list[Stroke]) -> list[Stroke]:
    if not strokes:
        return []
    groups: dict[int, list[Stroke]] = {}
    for s in strokes:
        groups.setdefault(s.priority, []).append(s)

    first = groups[min(groups)]
    pos = max(first, key=lambda s: s.length).points[0].astype(np.float64)  # begin on the main shape
    out: list[Stroke] = []
    for prio in sorted(groups):
        g = groups[prio]
        if all(s.kind == "dot" for s in g):
            out += _serpentine(g)
            pos = out[-1].points[-1].astype(np.float64)
        elif len(g) > 2500:
            ordered, pos = _tiled(g, pos)
            out += ordered
        else:
            ordered, pos = _greedy(g, pos)
            out += ordered
    return out
