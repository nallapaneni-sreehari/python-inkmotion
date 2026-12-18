"""Animate strokes with a moving pen, pencil or brush and encode an MP4 with FFmpeg.

The picture is built up incrementally: every frame only adds the bit of each
path the tool covered since the previous frame, so nothing is revealed before
the tool gets there. Frames are streamed to FFmpeg, never kept in memory.
"""
from __future__ import annotations

import shutil
import subprocess
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .config import VideoConfig
from .finishing import decorate, signature_paths
from .lesson_video import LessonGuide
from .tutorials import Lesson
from .hand import HandRig
from .handphoto import HAND_GRIPS
from .strokes import StrokeSet

LEAD_IN = 0.6        # seconds of blank paper before the tool starts
TRAVEL_SPEEDUP = 2.5  # the tool moves faster in the air than while drawing
PEN_OUT = 0.7        # seconds for the tool to leave the page at the end

DEFAULT_BRUSH = {"pen": "pen", "pencil": "pencil", "ballpoint": "pen", "oil": "oil", "paint": "flat"}
DARKEN_MEDIA = {"pen", "pencil", "ballpoint"}   # ink and graphite can only darken the paper


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------- timeline
@dataclass
class Segment:
    """One stroke in output pixels, with its timing."""
    pts: np.ndarray       # (N, 2) float
    cum: np.ndarray       # cumulative arc length, cum[0] = 0
    w: np.ndarray         # tool width (px) at each point
    opacity: float        # 1 = solid; pencil strokes are lighter and build up
    dot: bool
    color: np.ndarray | None   # BGR, None = the medium's colour
    brush: str            # pen | pencil | soft | oil | flat
    t_move: float = 0.0   # tool leaves previous stroke
    t_start: float = 0.0  # tool touches paper
    t_end: float = 0.0    # tool lifts


def _ease(u: float) -> float:
    """Mild ease in/out: the tool speeds up and slows down like a hand."""
    return 0.7 * u + 0.3 * u * u * (3 - 2 * u)


def build_timeline(ss: StrokeSet, vcfg: VideoConfig) -> tuple[list[Segment], dict]:
    W, H = vcfg.size()
    m = vcfg.margin
    scale = min(W * (1 - 2 * m) / ss.width, H * (1 - 2 * m) / ss.height)
    ox = (W - ss.width * scale) / 2
    oy = (H - ss.height * scale) / 2
    base = min(W, H) / 620 * vcfg.line_scale     # normal pen width in px (~1.7 px at 1080p)
    default_brush = DEFAULT_BRUSH.get(ss.medium, "pen")

    segs = []
    for s in ss.strokes:
        p = s.points.astype(np.float64) * scale + (ox, oy)
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]) if len(p) > 1 else np.zeros(1)
        size = scale * s.px if s.px else base * s.width
        segs.append(Segment(p, cum, size * s.point_widths().astype(np.float64), s.opacity,
                            s.kind == "dot" or len(p) < 2,
                            None if s.color is None else np.array(s.color, np.float32),
                            s.brush or default_brush))

    draw_time = max(min(0.5, vcfg.duration * 0.10), vcfg.duration - vcfg.hold - LEAD_IN)
    n = len(segs)
    rest = np.array([W * 1.05, segs[0].pts[0, 1] if segs else 0.0])
    pos = rest
    ink = travel = 0.0
    ndots = 0
    for sg in segs:
        travel += float(np.hypot(*(sg.pts[0] - pos)))
        pos = sg.pts[-1]
        if sg.dot:
            ndots += 1
        else:
            ink += float(sg.cum[-1])

    # fixed costs per stroke (pause on lift, dab for dots), shrunk if they would not fit
    pause, dab = 0.10, 0.04
    fixed = (n - ndots) * pause + ndots * dab
    if fixed > 0.45 * draw_time:
        k = 0.45 * draw_time / fixed
        pause, dab, fixed = pause * k, dab * k, fixed * k
    moving = ink + travel / TRAVEL_SPEEDUP
    speed = moving / max(1e-6, draw_time - fixed) if moving > 0 else 1.0  # px per second

    t = LEAD_IN
    prev = rest
    for sg in segs:
        sg.t_move = t
        t += float(np.hypot(*(sg.pts[0] - prev))) / (speed * TRAVEL_SPEEDUP)
        prev = sg.pts[-1]
        sg.t_start = t
        t += dab if sg.dot else float(sg.cum[-1]) / speed
        sg.t_end = t
        t += 0 if sg.dot else pause

    if segs and vcfg.show_pen and vcfg.hand and (vcfg.hand_photo or vcfg.natural_hand):
        segs[0].t_move = max(0.0, min(LEAD_IN, segs[0].t_start - 0.48))
        _pace_hand(segs, min(W, H), vcfg.fps)

    if segs and ss.medium in ("oil", "paint"):
        _pace_painting(segs, ss, vcfg.duration)

    info = {"size": [W, H], "strokes": n, "ink_px": round(ink), "speed_px_s": round(speed),
            "draw_end": round(t, 2), "scale": scale, "offset": [ox, oy]}
    return segs, info


def _pace_painting(segs: list[Segment], ss: StrokeSet, duration: float) -> None:
    """Pace the subject independently of a later background pass."""
    start, end = segs[0].t_start, segs[-1].t_end
    reveal = duration * 0.50
    if not start < reveal < end or len(segs) < 3:
        return
    # With a substantial background, finish the entire subject at halfway.
    # Keep a short background touch-up proportional to the work it needs.
    if 0 < ss.subject_count < len(segs):
        split = segs[ss.subject_count - 1].t_end
        if start < split < end:
            target = max(reveal, end - 2 * (end - split))
            _retime(segs, split, target)
            return
    # Each region now contains all brush sizes. Use physical progress down
    # the image instead of the order of the old full-canvas brush passes.
    y = np.array([s.points[:, 1].mean() for s in ss.strokes])
    if np.ptp(y) < 1:
        return
    target = y.min() + 0.58 * np.ptp(y)
    # Pick a nearby stroke ending on the right to leave the centre visible.
    crossing = int(np.count_nonzero(y < target))
    radius = max(1, len(segs) // 50)
    candidates = range(max(0, crossing - radius), min(len(segs) - 1, crossing + radius))
    landmark = max(candidates, key=lambda i: segs[i].pts[-1, 0])
    feature_end = segs[landmark].t_end
    if not start < feature_end < end:
        return
    _retime(segs, feature_end, reveal)


def _retime(segs: list[Segment], feature_end: float, reveal: float) -> None:
    start, end = segs[0].t_start, segs[-1].t_end
    times = np.array([(s.t_move, s.t_start, s.t_end) for s in segs])
    entry = segs[0].t_move
    adjusted = np.interp(times, [start, feature_end, end], [start, reveal, end])
    for seg, (move, touch, lift) in zip(segs, adjusted):
        seg.t_move, seg.t_start, seg.t_end = move, touch, lift
    segs[0].t_move = entry


def _pace_hand(segs: list[Segment], short_side: int, fps: int) -> None:
    """Give large wrist movements more time by compressing small local marks."""
    start, end = segs[0].t_start, segs[-1].t_end
    if end <= start or len(segs) < (end - start) * fps:
        return
    # Alternate drawing and travel intervals. Spend the extra time in
    # motion, keeping the original start and finish times.
    points = np.array([[s.pts[0], s.pts[-1]] for s in segs]).reshape(-1, 2)
    times = np.array([[s.t_start, s.t_end] for s in segs]).ravel()
    intervals = np.diff(times)
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    extra = np.maximum(0, distances / short_side - 0.055) / 2.5
    weights = intervals + extra
    scale = (end - start) / weights.sum()
    adjusted = start + scale * np.cumsum(weights)
    adjusted[-1] = end
    for i, sg in enumerate(segs):
        if i:
            pause = sg.t_move - times[2 * i - 1]
            sg.t_start = adjusted[2 * i - 1]
            prev = segs[i-1].t_end
            sg.t_move = min(sg.t_start, prev + pause * scale)
        sg.t_end = adjusted[2 * i]


def _point_at(sg: Segment, a: float) -> np.ndarray:
    a = min(max(a, 0.0), float(sg.cum[-1]))
    i = int(np.searchsorted(sg.cum, a, side="right") - 1)
    i = min(i, len(sg.pts) - 2)
    seg_len = sg.cum[i + 1] - sg.cum[i]
    f = 0.0 if seg_len <= 0 else (a - sg.cum[i]) / seg_len
    return sg.pts[i] + (sg.pts[i + 1] - sg.pts[i]) * f


def _arc_at(sg: Segment, t: float) -> float:
    if t <= sg.t_start:
        return 0.0
    if t >= sg.t_end:
        return float(sg.cum[-1])
    return _ease((t - sg.t_start) / (sg.t_end - sg.t_start)) * float(sg.cum[-1])


# ---------------------------------------------------------------- surfaces
def _hex_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return b, g, r


def make_paper(W: int, H: int, texture: bool, color=(246, 249, 250)) -> np.ndarray:
    paper = np.full((H, W, 3), color, np.uint8)  # warm white (BGR)
    if texture:
        rng = np.random.default_rng(3)
        small = rng.normal(0, 1, (H // 3 + 1, W // 3 + 1)).astype(np.float32)
        grain = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.2), (W, H))
        fine = rng.normal(0, 1, (H, W)).astype(np.float32)
        noise = grain * 3.0 + fine * 1.2
        # soft vignette
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
        noise -= np.clip(r - 0.75, 0, None) * 18
        paper = np.clip(paper.astype(np.float32) + noise[..., None], 0, 255).astype(np.uint8)
    return paper


def make_lined_paper(W: int, H: int, texture: bool) -> np.ndarray:
    """Notebook paper: pale blue rules and a red margin line."""
    paper = make_paper(W, H, texture)
    gap = max(12, round(min(W, H) / 27))
    for y in range(int(gap * 2.2), H, gap):
        cv2.line(paper, (0, y), (W, y), (222, 196, 160), max(1, gap // 22), cv2.LINE_AA)
    x = int(W * 0.09)
    cv2.line(paper, (x, 0), (x, H), (150, 150, 230), max(1, gap // 20), cv2.LINE_AA)
    return paper


def make_grain(W: int, H: int) -> np.ndarray:
    """Paper tooth for pencil: how much graphite each spot of paper picks up (0.3..1)."""
    rng = np.random.default_rng(5)
    fine = cv2.GaussianBlur(rng.random((H, W), dtype=np.float32), (0, 0), 0.6)
    small = rng.random((H // 4 + 1, W // 4 + 1), dtype=np.float32)
    coarse = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.0), (W, H))
    g = fine * 0.65 + coarse * 0.35
    lo, hi = np.percentile(g[::7, ::7], [2, 98])
    g = np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)
    return (0.3 + 0.7 * g).astype(np.float32)


def make_weave(W: int, H: int) -> np.ndarray:
    """Linen canvas texture as a brightness multiplier (about 0.95..1.05)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    p = max(3.0, min(W, H) / 300)
    weave = np.sin(xx * np.pi / p) * np.sin(yy * np.pi / p)
    rng = np.random.default_rng(9)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.8)
    return (1 + 0.035 * weave + 0.02 * noise).astype(np.float32)


class Surface:
    """The paper or canvas being drawn on.

    Every stroke is composited with its own opacity. Ink and graphite only darken
    (overlapping strokes build up tone); paint covers what is below. A stroke drawn
    over several frames keeps its own coverage buffer, so the joins between frames
    never show. Brushes:
      pen     solid line
      pencil  graphite, picks up the paper grain
      soft    blending stump: wide, soft-edged, smooth graphite tone
      oil     bristle streaks along the stroke and raised paint lit from the top left
      flat    clean digital brush
    """

    def __init__(self, paper: np.ndarray, color, medium: str):
        H, W = paper.shape[:2]
        self.medium = medium
        self.silhouette = None
        self.subject_count = 0
        self.darken = medium in DARKEN_MEDIA
        self.canvas = paper.astype(np.float32)
        self.color = np.array(color, np.float32)
        self.grain = make_grain(W, H) if medium in ("pencil",) else None
        self.oil = medium == "oil"
        self.height = np.zeros((H, W), np.float32) if self.oil else None
        self.weave = make_weave(W, H) if self.oil else None
        self._bristles: dict[int, np.ndarray] = {}
        self.display = paper.copy()
        if self.oil:
            self._refresh(0, 0, W, H)
        self.active: dict[int, tuple | None] = {}

    # -- helpers
    def _bbox(self, pts: np.ndarray, pad: float):
        H, W = self.canvas.shape[:2]
        x0, y0 = np.floor(pts.min(0) - pad).astype(int)
        x1, y1 = np.ceil(pts.max(0) + pad).astype(int)
        return max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)

    def _bristle(self, angle: float) -> np.ndarray:
        """Streak texture along `angle` (8 directions, made on first use)."""
        k = int(round((angle % np.pi) / (np.pi / 8))) % 8
        if k not in self._bristles:
            H, W = self.canvas.shape[:2]
            rng = np.random.default_rng(20 + k)
            noise = rng.random((H, W), dtype=np.float32)
            n = 19
            ker = np.zeros((n, n), np.float32)
            a = k * np.pi / 8
            c, s = np.cos(a), np.sin(a)
            for t in np.linspace(-(n // 2), n // 2, 4 * n):
                ker[int(round(n // 2 + s * t)), int(round(n // 2 + c * t))] = 1
            ker /= ker.sum()
            streak = cv2.filter2D(noise, -1, ker)
            lo, hi = np.percentile(streak[::9, ::9], [3, 97])
            streak = np.clip((streak - lo) / max(hi - lo, 1e-6), 0, 1)
            self._bristles[k] = (streak * 255).astype(np.uint8)
        return self._bristles[k]

    def _refresh(self, x0, y0, x1, y1) -> None:
        """Recompute the displayed pixels of a region (adds paint relief for oil)."""
        if not self.oil:
            self.display[y0:y1, x0:x1] = cv2.convertScaleAbs(self.canvas[y0:y1, x0:x1])
            return
        H, W = self.height.shape
        ex0, ey0, ex1, ey1 = max(x0 - 1, 0), max(y0 - 1, 0), min(x1 + 1, W), min(y1 + 1, H)
        # one pixel of context on every side (replicated where the region touches the image edge)
        h = cv2.copyMakeBorder(self.height[ey0:ey1, ex0:ex1], int(y0 == ey0), int(y1 == ey1),
                               int(x0 == ex0), int(x1 == ex1), cv2.BORDER_REPLICATE)
        # raised paint lit from the top left: brighter where the surface faces the light
        light = (h[1:-1, :-2] - h[1:-1, 2:] + h[:-2, 1:-1] - h[2:, 1:-1]) * 32
        img = cv2.multiply(self.canvas[y0:y1, x0:x1], cv2.merge([self.weave[y0:y1, x0:x1]] * 3))
        img += light[..., None]
        self.display[y0:y1, x0:x1] = cv2.convertScaleAbs(img)

    # -- strokes
    def begin(self, key: int, sg: Segment) -> None:
        pad = float(sg.w.max()) * (1.5 if sg.brush == "soft" else 0.6) + 4
        x0, y0, x1, y1 = self._bbox(sg.pts, pad)
        if x1 <= x0 or y1 <= y0:
            self.active[key] = None
            return
        hbase = self.height[y0:y1, x0:x1].copy() if self.oil else None
        ang = 0.0
        if sg.brush == "oil" and len(sg.pts) > 1:
            d = sg.pts[-1] - sg.pts[0]
            ang = float(np.arctan2(d[1], d[0]))
        self.active[key] = (x0, y0, self.canvas[y0:y1, x0:x1].copy(), hbase,
                            np.zeros((y1 - y0, x1 - x0), np.float32), ang)

    def end(self, key: int) -> None:
        self.active.pop(key, None)

    def add(self, key: int, sg: Segment, pts: np.ndarray, ws: np.ndarray) -> None:
        st = self.active.get(key)
        if st is None:
            return
        bx, by, base, hbase, alpha, ang = st
        soft = sg.brush == "soft"
        pad = float(ws.max()) * (1.5 if soft else 0.6) + 4
        x0, y0, x1, y1 = self._bbox(pts, pad)
        x0, y0 = max(x0, bx), max(y0, by)
        x1, y1 = min(x1, bx + alpha.shape[1]), min(y1, by + alpha.shape[0])
        if x1 <= x0 or y1 <= y0:
            return
        tmp = np.zeros((y1 - y0, x1 - x0), np.uint8)
        q = np.round((pts - (x0, y0)) * 16).astype(np.int64)
        if len(pts) == 1:
            r = max(0.8, float(ws[0]) * (0.5 if sg.brush in ("oil", "flat", "soft") else 0.6))
            cv2.circle(tmp, (int(q[0][0]), int(q[0][1])), int(r * 16), 255, -1, cv2.LINE_AA, 4)
        for i in range(len(pts) - 1):
            w = (ws[i] + ws[i + 1]) / 2
            cv2.line(tmp, (int(q[i][0]), int(q[i][1])), (int(q[i + 1][0]), int(q[i + 1][1])),
                     int(255 * min(1.0, w)), max(1, int(round(w))), cv2.LINE_AA, 4)
        if soft:
            tmp = cv2.GaussianBlur(tmp, (0, 0), max(1.0, float(ws.mean()) * 0.3))
        sub = alpha[y0 - by:y1 - by, x0 - bx:x1 - bx]
        np.maximum(sub, tmp.astype(np.float32) / 255, out=sub)

        a = sub * sg.opacity
        if sg.brush == "pencil" and self.grain is not None:
            a = a * self.grain[y0:y1, x0:x1]
        elif soft and self.grain is not None:
            a = a * np.sqrt(self.grain[y0:y1, x0:x1])
        elif sg.brush == "oil":
            br = self._bristle(ang)[y0:y1, x0:x1].astype(np.float32) / 255
            a = a * (0.55 + 0.45 * br)
        if self.silhouette is not None:
            # Wide brush footprints can cross the contour even after the
            # centreline was split. Never paint over a completed subject.
            region = self.silhouette[y0:y1, x0:x1]
            a *= region if key < self.subject_count else ~region
        color = self.color if sg.color is None else sg.color
        b = base[y0 - by:y1 - by, x0 - bx:x1 - bx]
        a = np.ascontiguousarray(a, np.float32)
        col = np.empty_like(b)
        col[:] = color
        new = cv2.blendLinear(b, col, 1 - a, a)          # b*(1-a) + colour*a, in one C call
        if self.silhouette is not None:
            # blendLinear normalizes by a sum plus epsilon, even at zero
            # coverage. Preserve the other pass exactly across repeated dabs.
            np.copyto(new, b, where=(a == 0)[..., None])
        if self.darken:
            new = cv2.min(b, new)
        self.canvas[y0:y1, x0:x1] = new
        if self.oil:
            hb = hbase[y0 - by:y1 - by, x0 - bx:x1 - bx]
            ridge = 0.35 + 0.65 * self._bristle(ang)[y0:y1, x0:x1].astype(np.float32) / 255
            self.height[y0:y1, x0:x1] = hb * (1 - a) + ridge * a
        self._refresh(x0, y0, x1, y1)


def draw_ink(surface: Surface, key: int, sg: Segment, a0: float, a1: float) -> None:
    if sg.dot:
        surface.add(key, sg, sg.pts[:1], sg.w[:1])
        return
    if a1 <= a0:
        return
    sel = (sg.cum > a0) & (sg.cum < a1)
    pts = np.vstack([_point_at(sg, a0), sg.pts[sel], _point_at(sg, a1)])
    ws = np.concatenate([[np.interp(a0, sg.cum, sg.w)], sg.w[sel], [np.interp(a1, sg.cum, sg.w)]])
    surface.add(key, sg, pts, ws)


def make_surface(ss: StrokeSet, vcfg: VideoConfig) -> Surface:
    W, H = vcfg.size()
    color = np.array(_hex_bgr(vcfg.ink_color), np.float32)
    default_ink = vcfg.ink_color.lower() == "#111111"
    if ss.medium == "oil":
        paper = make_paper(W, H, False, (214, 226, 232))
    elif ss.medium == "ballpoint":
        if default_ink:
            color = np.array([150, 45, 30], np.float32)                               # blue ballpoint ink
        return Surface(make_lined_paper(W, H, vcfg.paper_texture), color, "ballpoint")
    else:
        paper = make_paper(W, H, vcfg.paper_texture)
    if ss.medium == "pencil":
        color = color * 0.6 + np.array([72, 70, 68], np.float32) * 0.4               # graphite grey
    surface = Surface(paper, color, ss.medium)
    if ss.silhouette is not None and ss.subject_count:
        scale = min(W / ss.width, H / ss.height) * (1 - 2 * vcfg.margin)
        transform = np.array([[scale, 0, (W - ss.width * scale) / 2],
                              [0, scale, (H - ss.height * scale) / 2]])
        surface.silhouette = cv2.warpAffine(ss.silhouette, transform, (W, H)) >= 128
        surface.subject_count = ss.subject_count
    return surface


# ---------------------------------------------------------------- tools
def _poly(pts: np.ndarray) -> np.ndarray:
    return np.round(pts * 16).astype(np.int32).reshape(-1, 1, 2)  # 4-bit sub-pixel precision


PEN_PARTS = [  # (from, to, width at start, width at end, BGR colour) along the body
    (0.00, 0.06, 0.0, 0.30, (35, 35, 35)),        # metal tip
    (0.06, 0.16, 0.30, 0.85, (150, 150, 155)),    # cone
    (0.16, 0.42, 0.85, 1.0, (60, 60, 60)),        # rubber grip
    (0.42, 1.00, 1.0, 1.0, (170, 95, 30)),        # blue barrel
]
PENCIL_PARTS = [
    (0.00, 0.035, 0.0, 0.28, (55, 55, 60)),       # graphite point
    (0.035, 0.13, 0.28, 1.0, (150, 195, 230)),    # sharpened wood
    (0.13, 0.87, 1.0, 1.0, (40, 185, 245)),       # yellow body
    (0.87, 0.92, 1.0, 1.0, (175, 175, 180)),      # metal band
    (0.92, 1.00, 1.0, 0.95, (150, 140, 235)),     # eraser
]


def draw_tool(frame: np.ndarray, tip: np.ndarray, lifted: float, tool: str = "pen", paint=None) -> None:
    """A pen, pencil or paintbrush seen from above, tip at `tip`, body to lower right."""
    H, W = frame.shape[:2]
    L = min(W, H) * 0.30
    d = np.array([0.50, 0.866])                     # direction of the body
    nrm = np.array([-d[1], d[0]])
    wid = L * 0.055

    def outline(t0, t1, w0, w1, off=(0.0, 0.0)):
        o = tip + np.asarray(off)
        return np.array([o + d * L * t0 + nrm * w0, o + d * L * t1 + nrm * w1,
                         o + d * L * t1 - nrm * w1, o + d * L * t0 - nrm * w0])

    # shadow (further away when the tool is in the air)
    sh = (L * (0.05 + 0.07 * lifted), L * (0.015 + 0.03 * lifted))
    shadow = outline(0.02, 1.0, wid * 0.15, wid * 1.1, sh)
    x0, y0 = np.floor(shadow.min(0)).astype(int) - 2
    x1, y1 = np.ceil(shadow.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 > x0 and y1 > y0:
        roi = frame[y0:y1, x0:x1]
        dark = roi.copy()
        cv2.fillPoly(dark, [_poly(shadow - (x0, y0))], (40, 40, 40), cv2.LINE_AA, 4)
        cv2.addWeighted(dark, 0.18, roi, 0.82, 0, roi)

    if tool == "brush":
        c = (60, 60, 60) if paint is None else tuple(int(v) for v in paint)
        wet = tuple(int(v * 0.75) for v in c)
        parts = [
            (0.00, 0.05, 0.15, 0.75, c),               # wet tip in the current colour
            (0.05, 0.12, 0.75, 0.95, wet),             # bristles
            (0.12, 0.26, 0.95, 0.8, (180, 182, 188)),  # metal ferrule
            (0.26, 1.00, 0.8, 0.55, (38, 42, 150)),    # red lacquered handle
        ]
        hl = (0.27, 0.95, (120, 125, 220))
    elif tool == "pencil":
        parts, hl = PENCIL_PARTS, (0.14, 0.86, (120, 225, 255))
    else:
        parts, hl = PEN_PARTS, (0.45, 0.97, (225, 180, 120))
    for t0, t1, w0, w1, col in parts:
        cv2.fillPoly(frame, [_poly(outline(t0, t1, w0 * wid, w1 * wid))], col, cv2.LINE_AA, 4)
    line = np.array([tip + d * L * hl[0] + nrm * wid * 0.35, tip + d * L * hl[1] + nrm * wid * 0.35])
    cv2.polylines(frame, [_poly(line)], False, hl[2], max(1, int(wid * 0.25)), cv2.LINE_AA, 4)


def _tool_for(sg: Segment) -> str:
    return "brush" if sg.brush in ("oil", "flat") else "pencil" if sg.brush in ("pencil", "soft") else "pen"


def _signing_segments(paths, start, seconds, medium):
    """Reserve the first part for moving from the last mark to the signature."""
    brush = DEFAULT_BRUSH[medium]
    segs = []
    for p in paths:
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        segs.append(Segment(p, cum, np.ones(len(p)), 1, False, np.array([39, 37, 36]), brush))
    if not segs:
        return []
    gaps = [0.0] + [np.linalg.norm(a.pts[-1] - b.pts[0]) / 3 for a, b in zip(segs, segs[1:])]
    unit = 0.77 * seconds / (sum(gaps) + sum(s.cum[-1] for s in segs))
    t = start
    for i, (seg, gap) in enumerate(zip(segs, gaps)):
        seg.t_move = t
        seg.t_start = t + (seconds * 0.23 if i == 0 else gap * unit)
        t = seg.t_end = seg.t_start + seg.cum[-1] * unit
    return segs


# ---------------------------------------------------------------- render
def render_video(
    ss: StrokeSet,
    vcfg: VideoConfig,
    out_path: str | Path,
    original: np.ndarray | None = None,
    audio_path: str | Path | None = None,
    progress: Callable[[float], None] | None = None,
    cancel: threading.Event | None = None,
    lesson: Lesson | None = None,
) -> dict:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg was not found on PATH")
    if lesson:
        if not 180 <= vcfg.duration <= 360:
            raise ValueError("Tutorial length must be 180 to 360 seconds")
        ss = lesson.drawing
        vcfg = replace(vcfg, show_original_at_end=False, margin=0.06)
    W, H = vcfg.size()
    fps = vcfg.fps
    paths = signature_paths(vcfg.signature, W, H, vcfg.margin) if ss.strokes else []
    signing = min(2.7, vcfg.duration * 0.18) if paths else 0.0
    # Use part of the existing runtime, leaving the requested final hold intact
    # when the clip is long enough. Keep time for the hand to clear the frame.
    cfg = replace(vcfg, hold=max(vcfg.hold, min(0.75, vcfg.duration * 0.12)) + signing) if paths else vcfg
    segs, info = build_timeline(ss, cfg)
    art_count = len(segs)
    art_end = segs[-1].t_end if segs else LEAD_IN
    guide = None
    if lesson:
        finish = vcfg.duration - max(3, vcfg.hold) - signing
        guide = LessonGuide(lesson, segs, finish, W, H)
        art_end = finish
        info["draw_end"] = round(float(segs[-1].t_end), 3)
        info["steps"] = [round(float(t), 3) for t in guide.starts]
    if paths:
        segs.extend(_signing_segments(paths, art_end, signing, ss.medium))
        # Antialiased ink on a separate layer survives the optional photo fade.
        origin = np.floor(np.vstack(paths).min(0)).astype(int) - 4
        ink = np.zeros((H - origin[1], W - origin[0]), np.uint8)
        thickness = max(1, round(min(W, H) / 480))
        info["signature_end"] = round(segs[-1].t_end, 3)
    total = int(round(vcfg.duration * fps))
    # Show the goal at full size before the first demonstration.
    goal = render_still(ss, vcfg) if guide else None
    surface = make_surface(ss, vcfg)
    canvas = surface.display
    if vcfg.supplies:
        decorate(canvas, ss.medium, info["offset"])
        if goal is not None:
            decorate(goal, ss.medium, info["offset"])
    orig_fit = None
    if original is not None and vcfg.show_original_at_end:
        s, (ox, oy) = info["scale"], info["offset"]
        ow, oh = round(ss.width * s), round(ss.height * s)
        orig_fit = canvas.copy()
        x, y = int(round(ox)), int(round(oy))
        pic = cv2.resize(original, (ow, oh), interpolation=cv2.INTER_AREA)[: H - y, : W - x]
        region = orig_fit[y:y + oh, x:x + ow]
        # multiply blend: white parts of the picture take on the paper colour
        orig_fit[y:y + oh, x:x + ow] = (region.astype(np.uint16) * pic // 255).astype(np.uint8)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
    if audio_path:
        # Bound silence explicitly. With a slow raw-video pipe an unlimited
        # apad can run far ahead of the video before -shortest sees EOF.
        duration = f"{total / fps:.9f}"
        cmd += ["-i", str(audio_path), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k",
                "-af", f"apad=whole_dur={duration},atrim=duration={duration}", "-t", duration]
    cmd += ["-c:v", "libx264", "-preset", "veryfast" if vcfg.preview else "medium",
            "-crf", "26" if vcfg.preview else "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    drawn = [0.0] * len(segs)
    started = [False] * len(segs)
    k = 0                                   # first stroke not yet finished
    rest = np.array([W * 1.05, segs[0].pts[0, 1] if segs else 0.0])
    exit_pt = np.array([W * 1.05, H * 1.15])
    draw_end = segs[-1].t_end if segs else LEAD_IN
    pen_out = min(PEN_OUT, max(1 / fps, (total - 2) / fps - draw_end))
    rigs: dict[str, HandRig] = {}           # one hand per tool (pen, pencil, brush)
    last_rig = None
    try:
        for f in range(total):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            t = f / fps

            # add newly covered strokes
            j = k
            while j < len(segs) and segs[j].t_start <= t:
                sg = segs[j]
                if j >= art_count:
                    arc = _arc_at(sg, t)
                    if arc > drawn[j]:
                        middle = sg.pts[(sg.cum > drawn[j]) & (sg.cum < arc)]
                        line = np.vstack([_point_at(sg, drawn[j]), middle, _point_at(sg, arc)])
                        cv2.polylines(ink, [_poly(line - origin)], False, 255, thickness, cv2.LINE_AA, 4)
                        drawn[j] = arc
                    if t >= sg.t_end and j == k:
                        k += 1
                    j += 1
                    continue
                if not started[j]:
                    surface.begin(j, sg)
                    started[j] = True
                a = _arc_at(sg, t)
                if sg.dot:
                    if drawn[j] == 0:
                        draw_ink(surface, j, sg, 0, 0)
                        drawn[j] = 1
                elif a > drawn[j]:
                    draw_ink(surface, j, sg, drawn[j], a)
                    drawn[j] = a
                if t >= sg.t_end:
                    surface.end(j)
                    if j == k:
                        k += 1
                j += 1

            if goal is not None and t < guide.starts[0]:
                alpha = min(1.0, (guide.starts[0] - t) / 0.6)
                frame = cv2.addWeighted(goal, alpha, canvas, 1-alpha, 0)
            else:
                goal = None
                frame = canvas.copy()
            if orig_fit is not None and t > art_end + 0.3:
                alpha = min(1.0, (t - art_end - 0.3) / 1.2)
                cv2.addWeighted(orig_fit, alpha, canvas, 1 - alpha, 0, frame)

            if paths and t >= art_end:
                region = frame[origin[1]:, origin[0]:]
                alpha = ink.astype(np.float32)[..., None] / 255
                region[:] = region * (1 - alpha) + segs[-1].color * alpha

            show_tool = guide.update(t) if guide else True
            if vcfg.show_pen and show_tool and (not guide or paths or t < art_end):
                tip, lifted, idx = _pen_position(segs, k, t, rest, exit_pt, draw_end, pen_out)
                if tip is not None:
                    sg = segs[idx]
                    paint = sg.color if sg.color is not None else surface.color
                    tool = _tool_for(sg)
                    if vcfg.hand:
                        key = "photo" if vcfg.hand_photo else tool
                        if key not in rigs:
                            photo = vcfg.hand_photo or (str(HAND_GRIPS[vcfg.hand_style][tool]) if vcfg.natural_hand else None)
                            rigs[key] = HandRig(W, H, tool, vcfg.skin, vcfg.sleeve_color,
                                                photo=photo, fps=fps, shirt=vcfg.shirt)
                        rig = rigs[key]
                        if last_rig is not None and last_rig is not rig:
                            rig.rotation = last_rig.rotation
                        rig.draw(frame, tip, lifted, paint)
                        last_rig = rig
                    else:
                        draw_tool(frame, tip, lifted, tool, paint)
            if guide:
                guide.draw(frame, t)
            if vcfg.watermark:
                fs = min(W, H) / 1400
                cv2.putText(frame, vcfg.watermark, (int(W * 0.03), int(H - H * 0.03)),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, (150, 150, 150), max(1, int(fs * 2)), cv2.LINE_AA)
            proc.stdin.write(frame.tobytes())
            if progress and f % 15 == 0:
                progress(f / total)
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="ignore")
        if proc.wait() != 0:
            raise RuntimeError(f"FFmpeg failed: {err.strip()[-400:]}")
    except BaseException:
        proc.kill()
        proc.wait()
        out_path.unlink(missing_ok=True)
        raise
    if progress:
        progress(1.0)
    return info


def _pen_position(segs, k, t, rest, exit_pt, draw_end, pen_out=PEN_OUT):
    """Where the tool tip is at time t, how high it is lifted (0..1), and which stroke it is on."""
    if not segs or t < segs[0].t_move:
        return None, 1.0, 0
    if t >= draw_end:
        u = (t - draw_end) / pen_out
        if u >= 1:
            return None, 1.0, len(segs) - 1
        return segs[-1].pts[-1] + (exit_pt - segs[-1].pts[-1]) * _ease(u), 1.0, len(segs) - 1
    k = min(k, len(segs) - 1)
    # The ink cursor advances at t_end, before the next move begins.
    # Stay at the previous endpoint during that pause.
    if k and t < segs[k].t_move:
        k -= 1
    # find the stroke whose time window contains t (k is the earliest unfinished one)
    while k + 1 < len(segs) and t >= segs[k + 1].t_move:
        k += 1
    sg = segs[k]
    if t < sg.t_start:                                   # flying to the stroke start
        prev = segs[k - 1].pts[-1] if k > 0 else rest
        u = (t - sg.t_move) / max(1e-6, sg.t_start - sg.t_move)
        return prev + (sg.pts[0] - prev) * _ease(u), float(np.sin(np.pi * u)), k
    if t <= sg.t_end:                                    # drawing
        return _point_at(sg, _arc_at(sg, t)), 0.0, k
    return sg.pts[-1], min(1.0, (t - sg.t_end) / 0.1) * 0.5, k  # short lift after the stroke


def render_still(ss: StrokeSet, vcfg: VideoConfig) -> np.ndarray:
    """The finished drawing as one image (no tool)."""
    segs, _ = build_timeline(ss, vcfg)
    surface = make_surface(ss, vcfg)
    for i, sg in enumerate(segs):
        surface.begin(i, sg)
        draw_ink(surface, i, sg, 0, float(sg.cum[-1]))
        surface.end(i)
    return surface.display
