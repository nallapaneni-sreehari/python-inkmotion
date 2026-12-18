"""A drawing hand: a right hand holding the pen, pencil or brush, seen from above.

The hand is built once per size from simple shapes. Fingers, thumb, forearm and the tool are
tubes made from a union of spheres; the back of the hand is a flat dome with knuckle bumps and
tendons. It is lit like a 3D object (normals from a height map, diffuse + specular light, a warm
subsurface tint in the shade), with soft contact shadows between overlapping parts, nails,
knuckle creases and skin texture. The selected fabric follows the wrist off the frame.

At render time `HandRig.draw` places it with one warpAffine per frame. The hand turns a little as
if the forearm pivots at the elbow, grows slightly when the pen lifts, and casts a shadow on the
paper that touches the paper at the pen tip.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .config import SHIRTS

SKINS = {  # BGR albedo
    "light": (165, 192, 236),
    "medium": (118, 152, 205),
    "tan": (92, 124, 172),
    "dark": (60, 84, 122),
}

_L = np.array([-0.42, -0.58, 0.70])
LIGHT = _L / np.linalg.norm(_L)                               # light from the top left, above
HALF = (LIGHT + [0, 0, 1]) / np.linalg.norm(LIGHT + [0, 0, 1])
SHADOW_DIR = np.array([0.60, 0.80])                           # shadows fall to the lower right

# Geometry in hand units (1 unit is about the tip-to-knuckle span), tip at the origin, y down.
ANG = np.radians(38)
D = np.array([np.cos(ANG), np.sin(ANG)])                      # along the tool, tip -> back end
NU = np.array([np.sin(ANG), -np.cos(ANG)])                    # across the tool, toward the knuckles
FORE = np.array([0.50, 0.866])                                # forearm direction, wrist -> elbow
WRIST = None                                                  # set below
CUFF = 0.30                                                   # sleeve hem, distance from the wrist
SLEEVE_R = 0.205
BOUNDS = (-0.10, -0.10, 1.30, 1.22)                           # sprite extent (units)


def P(t: float, s: float = 0.0) -> np.ndarray:
    """A point t along the tool and s across it (toward the knuckles)."""
    return D * t + NU * s


WRIST = P(0.80, 0.075)

# tool parts: (from, to, width at start, width at end, BGR colour, gloss); t is a fraction of length
TOOLS = {
    "pen": (0.92, 0.034, [
        (0.00, 0.05, 0.0, 0.32, (40, 40, 42), 0.9),
        (0.05, 0.16, 0.32, 0.86, (168, 168, 172), 0.8),
        (0.16, 0.42, 0.86, 1.0, (52, 52, 55), 0.15),
        (0.42, 0.97, 1.0, 1.0, (150, 82, 28), 0.5),
        (0.97, 1.00, 1.0, 0.55, (150, 82, 28), 0.5),
    ]),
    "pencil": (0.98, 0.030, [
        (0.00, 0.035, 0.0, 0.30, (58, 58, 62), 0.45),
        (0.035, 0.13, 0.30, 1.0, (140, 185, 222), 0.08),
        (0.13, 0.87, 1.0, 1.0, (30, 175, 240), 0.35),
        (0.87, 0.92, 1.0, 1.0, (175, 175, 182), 0.85),
        (0.92, 1.00, 1.0, 0.9, (140, 130, 225), 0.05),
    ]),
    "brush": (1.18, 0.030, [
        (0.00, 0.045, 0.12, 0.80, None, 0.55),               # wet tip: current paint colour
        (0.045, 0.11, 0.80, 0.95, "wet", 0.35),              # bristles: darker paint
        (0.11, 0.24, 0.95, 0.80, (178, 180, 186), 0.9),      # ferrule
        (0.24, 1.00, 0.80, 0.50, (36, 40, 150), 0.5),        # lacquered handle
    ]),
}


@dataclass
class Sprite:
    rgb: np.ndarray        # uint8 BGR, colours bled past the edge
    alpha: np.ndarray      # float32 0..1
    shadow: np.ndarray     # float32 0..1, cast shadow on the paper with the pen on the paper
    anchor: np.ndarray     # pen tip in sprite pixels
    R: float               # pixels per hand unit
    paint: tuple | None    # brush only: (y0, x0, cover, lit, spec, base) to recolour the tip
    strip: np.ndarray      # sleeve cross-section, rows along the arm (BGRA float32)
    strip_shadow: np.ndarray
    strip_v0: float        # strip row of the hem
    shadow_v0: float       # shadow strip row of the hem
    hem: np.ndarray        # centre of the sleeve hem in sprite pixels
    fore: np.ndarray       # direction of the forearm (wrist -> elbow) in the sprite
    sleeve_r: float        # sleeve radius in sprite pixels


# ---------------------------------------------------------------- building blocks
def _spline(ctrl: np.ndarray, n: int = 40) -> np.ndarray:
    """Catmull-Rom curve through the control rows (x, y, r)."""
    c = np.asarray(ctrl, np.float64)
    if len(c) == 2:
        t = np.linspace(0, 1, n)[:, None]
        return c[0] * (1 - t) + c[1] * t
    p = np.vstack([2 * c[0] - c[1], c, 2 * c[-1] - c[-2]])
    out = []
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(c[-1:])
    return np.vstack(out)


def _resample(path: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(cum[-1] / step) + 1)
    s = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(s, cum, path[:, i]) for i in range(path.shape[1])], 1)


class _Builder:
    def __init__(self, R: float, ss: int = 2):
        self.k = R * ss
        self.ss = ss
        x0, y0, x1, y1 = BOUNDS
        self.o = np.array([x0, y0])
        self.w, self.h = int((x1 - x0) * self.k), int((y1 - y0) * self.k)
        self.C = np.zeros((self.h, self.w, 3), np.float32)
        self.A = np.zeros((self.h, self.w), np.float32)
        self.S = np.zeros((self.h, self.w), np.float32)      # skin coverage (for texture)
        self.PM = np.zeros((self.h, self.w), np.float32)     # brush paint coverage
        self.PL = np.zeros((self.h, self.w), np.float32)     # brush paint lighting
        self.PS = np.zeros((self.h, self.w), np.float32)     # brush paint specular
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        self.xx, self.yy = xx, yy

    def box(self, m: np.ndarray, pad: float):
        """Slices around the non-zero part of m, grown by pad pixels."""
        ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        if not len(ys):
            return None
        p = int(pad) + 2
        return (slice(max(ys[0] - p, 0), min(ys[-1] + p + 1, self.h)),
                slice(max(xs[0] - p, 0), min(xs[-1] + p + 1, self.w)))

    def around(self, p, radius: float):
        x, y = self.px(p)
        r = radius * self.k
        return (slice(max(int(y - r), 0), min(int(y + r) + 1, self.h)),
                slice(max(int(x - r), 0), min(int(x + r) + 1, self.w)))

    def px(self, p) -> np.ndarray:
        return (np.asarray(p, np.float64) - self.o) * self.k

    # height of a tube through control points [(point, radius), ...] (radius in units)
    def tube(self, ctrl, flat: float = 0.9) -> np.ndarray:
        rows = [(*self.px(p), r * self.k) for p, r in ctrl]
        path = _resample(_spline(np.array(rows)), 1.0)
        hmap = np.zeros((self.h, self.w), np.float32)
        last = None
        for x, y, r in path:
            if last is not None and np.hypot(x - last[0], y - last[1]) < max(1.0, r / 16):
                continue
            last = (x, y)
            x0, x1 = max(int(x - r) - 1, 0), min(int(x + r) + 2, self.w)
            y0, y1 = max(int(y - r) - 1, 0), min(int(y + r) + 2, self.h)
            if x1 <= x0 or y1 <= y0:
                continue
            d2 = (self.xx[y0:y1, x0:x1] - x) ** 2 + (self.yy[y0:y1, x0:x1] - y) ** 2
            np.maximum(hmap[y0:y1, x0:x1], np.sqrt(np.maximum(r * r - d2, 0)) * flat,
                       out=hmap[y0:y1, x0:x1])
        return hmap

    def dome(self, poly, radius: float, flat: float = 0.55) -> np.ndarray:
        """A flat rounded slab over a closed outline (smoothed with a spline)."""
        rows = [(*self.px(p), 0) for p in poly]
        closed = np.array(rows + rows[:3])
        curve = _spline(closed, 20)[20:-20, :2]
        mask = np.zeros((self.h, self.w), np.uint8)
        cv2.fillPoly(mask, [np.round(curve * 4).astype(np.int32)], 255, cv2.LINE_8, 2)
        dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        r = radius * self.k
        u = np.minimum(dt / r, 1.0)
        return (r * np.sqrt(np.maximum(1 - (1 - u) ** 2, 0)) * flat).astype(np.float32)

    def bump(self, p, amp: float, sigma: float) -> np.ndarray:
        x, y = self.px(p)
        s = sigma * self.k
        out = np.zeros((self.h, self.w), np.float32)
        sl = self.around(p, sigma * 4)
        out[sl] = amp * self.k * np.exp(-((self.xx[sl] - x) ** 2 + (self.yy[sl] - y) ** 2) / (2 * s * s))
        return out

    def ridge(self, a, b, amp: float, width: float) -> np.ndarray:
        """A soft ridge from a to b (tendons), fading out toward b."""
        out = np.zeros((self.h, self.w), np.float32)
        sl = self.around((np.asarray(a) + np.asarray(b)) / 2, np.linalg.norm(np.asarray(a) - b) / 2 + 4 * width)
        a, b = self.px(a), self.px(b)
        v = b - a
        L = np.linalg.norm(v)
        v = v / L
        rx, ry = self.xx[sl] - a[0], self.yy[sl] - a[1]
        t = np.clip((rx * v[0] + ry * v[1]) / L, 0, 1)
        d = np.abs(rx * v[1] - ry * v[0])
        w = width * self.k
        out[sl] = amp * self.k * np.exp(-(d / w) ** 2) * (1 - t) ** 0.7 * (t > 0)
        return out

    # ---- shading
    def shade(self, h: np.ndarray, albedo, gloss, shin: float = 22, sss: float = 1.0):
        gy, gx = np.gradient(h)
        nz = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
        nx, ny = -gx * nz, -gy * nz
        diff = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1)
        spec = np.clip(nx * HALF[0] + ny * HALF[1] + nz * HALF[2], 0, 1) ** shin
        lit = 0.26 + 0.86 * diff + 0.10 * nz                      # rim darkening at the silhouettes
        alb = np.broadcast_to(np.asarray(albedo, np.float32), h.shape + (3,))
        col = alb * lit[..., None]
        warm = (1.0 - diff) * sss
        col[..., 2] += alb[..., 2] * 0.22 * warm                  # light scattering under the skin
        col[..., 1] += alb[..., 1] * 0.02 * warm
        col[..., 0] -= alb[..., 0] * 0.10 * warm
        col += (255.0 * np.asarray(gloss, np.float32) * spec)[..., None]
        return col, lit, spec

    def paint(self, h, albedo, gloss=0.16, *, shin=22, occl=0.5, alpha=None, skin=True, sss=1.0):
        m_full = (h > 0).astype(np.float32) if alpha is None else alpha.astype(np.float32)
        sl = self.box(m_full > 0, 0.07 * self.k)
        lit_f = np.zeros((self.h, self.w), np.float32)
        spec_f = np.zeros((self.h, self.w), np.float32)
        if sl is None:
            return lit_f, spec_f, m_full
        m, hh = m_full[sl], h[sl]
        rh, rw = m.shape
        # soft contact shadow of this part on what is already there
        off = 0.014 * self.k
        Ms = np.float32([[1, 0, off * SHADOW_DIR[0]], [0, 1, off * SHADOW_DIR[1]]])
        sh = cv2.GaussianBlur(cv2.warpAffine(m, Ms, (rw, rh)), (0, 0), 0.012 * self.k)
        C = self.C[sl]
        C *= (1 - occl * sh * (1 - m))[..., None]
        alb = albedo[sl] if isinstance(albedo, np.ndarray) and albedo.ndim == 3 else albedo
        gl = gloss[sl] if isinstance(gloss, np.ndarray) else gloss
        col, lit, spec = self.shade(hh, alb, gl, shin, sss if skin else 0.0)
        C[:] = C * (1 - m[..., None]) + col * m[..., None]
        self.A[sl] = np.maximum(self.A[sl], m)
        self.S[sl] = self.S[sl] * (1 - m) + (m if skin else 0)
        self.PM[sl] *= 1 - m
        lit_f[sl], spec_f[sl] = lit, spec
        return lit_f, spec_f, m_full

    def crease(self, p, axis, half_len: float, alpha: float = 0.22, n: int = 3, bend: float = 0.25):
        """Short curved skin creases across a finger joint at p."""
        p, axis = np.asarray(p, float), np.asarray(axis, float) / np.linalg.norm(axis)
        side = np.array([-axis[1], axis[0]])
        sl = self.around(p, half_len + 0.05)
        oy, ox = sl[0].start, sl[1].start
        dark = np.zeros((sl[0].stop - oy, sl[1].stop - ox), np.float32)
        for i in range(n):
            c = p + axis * (i - (n - 1) / 2) * 0.012
            ln = half_len * (1 - 0.25 * abs(i - (n - 1) / 2))
            s = np.linspace(-1, 1, 12)[:, None]
            pts = c + side * s * ln + axis * (s ** 2) * ln * bend
            cv2.polylines(dark, [np.round((self.px(pts) - (ox, oy)) * 4).astype(np.int32)], False, 1.0,
                          max(1, int(0.0035 * self.k)), cv2.LINE_AA, 2)
        dark = cv2.GaussianBlur(dark, (0, 0), 0.002 * self.k + 0.5)
        self.C[sl] *= (1 - alpha * dark * self.S[sl])[..., None]

    def nail(self, tip, axis, length: float, width: float, skin):
        """A fingernail just behind the fingertip."""
        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        c = np.asarray(tip, float) - axis * (length * 0.62)
        sl = self.around(c, length * 1.6)
        oy, ox = sl[0].start, sl[1].start
        cx, cy = self.px(c) - (ox, oy)
        ang = np.degrees(np.arctan2(axis[1], axis[0]))
        mask = np.zeros((sl[0].stop - oy, sl[1].stop - ox), np.uint8)
        cv2.ellipse(mask, (int(cx * 4), int(cy * 4)), (int(length * self.k * 2), int(width * self.k * 2)),
                    ang, 0, 360, 255, -1, cv2.LINE_AA, 2)
        m = mask.astype(np.float32) / 255 * self.S[sl]
        # nail: paler and pinker than skin, glossy, with a pale free edge and a soft cuticle line
        nail_col = np.array(skin, np.float32) * 0.55 + np.array([196, 204, 236], np.float32) * 0.45
        dome = cv2.GaussianBlur(m, (0, 0), width * self.k * 0.45) * width * self.k * 0.5
        rx, ry = self.xx[sl] - ox - cx, self.yy[sl] - oy - cy
        along = (rx * axis[0] + ry * axis[1]) / (length * self.k)        # -1 (cuticle) .. 1 (free edge)
        free = np.clip((along - 0.55) / 0.3, 0, 1)
        alb = nail_col + (np.array([235, 240, 248], np.float32) - nail_col) * free[..., None]
        col, _, spec = self.shade(dome, alb, 0.0, sss=0.3)
        col += (255 * 0.55 * np.clip(spec, 0, 1) ** 2)[..., None]
        edge = np.clip(m - cv2.erode(m, np.ones((3, 3), np.uint8), iterations=max(1, int(0.004 * self.k))), 0, 1)
        col *= (1 - 0.18 * cv2.GaussianBlur(edge, (0, 0), 1.0))[..., None]
        C = self.C[sl]
        C[:] = C * (1 - m[..., None]) + col * m[..., None]

    def texture(self, seed: int = 3):
        rng = np.random.default_rng(seed)

        def noise(sig):
            n = cv2.GaussianBlur(rng.standard_normal((self.h, self.w)).astype(np.float32), (0, 0), sig)
            return n / (n.std() + 1e-6)

        k = self.k
        t = 0.030 * noise(0.03 * k) + 0.016 * noise(0.006 * k) + 0.012 * noise(0.9)
        red = 0.035 * noise(0.04 * k)                                   # blotchy redness
        f = 1 + t * self.S
        self.C *= f[..., None]
        self.C[..., 2] *= 1 + red * self.S
        self.C[..., 0] *= 1 - 0.6 * red * self.S


# ---------------------------------------------------------------- the hand
def _root(b: _Builder, base, length: float) -> np.ndarray:
    """Opacity for a finger whose root melts into the skin below it (opaque over anything else)."""
    x, y = b.px(base)
    d = np.sqrt((b.xx - x) ** 2 + (b.yy - y) ** 2) / b.k
    fade = np.clip((d - 0.015) / length, 0, 1)
    fade = fade * fade * (3 - 2 * fade)
    return (fade + (1 - fade) * (1 - b.S)).astype(np.float32)


@lru_cache(maxsize=12)
def build_sprite(tool: str, skin: str, sleeve: tuple, R: int) -> Sprite:
    b = _Builder(R)
    sk = np.array(SKINS.get(skin, SKINS["medium"]), np.float32)
    tip_sk = sk * np.array([0.97, 0.95, 1.03], np.float32)          # fingertips a little pinker
    L, rad, parts = TOOLS.get(tool, TOOLS["pen"])

    # knuckles
    K2, K3, K4, K5 = P(0.46, 0.085), P(0.50, 0.150), P(0.55, 0.235), P(0.605, 0.305)

    # 1. ring and little finger curled under the palm (only the bent knuckles show)
    ring = b.tube([(P(0.37, 0.185), 0.036), (P(0.43, 0.235), 0.042), (K4, 0.047)])
    b.paint(ring, tip_sk, 0.10, occl=0.3)
    b.crease(P(0.435, 0.237), P(0.07, 0.06), 0.025, 0.2)
    pinky = b.tube([(P(0.47, 0.265), 0.030), (P(0.51, 0.305), 0.035), (K5, 0.040)])
    b.paint(pinky, tip_sk, 0.10, occl=0.3)

    # 2. hand body: forearm, back of the hand and web (knuckles, tendons) and the middle finger
    fore = b.tube([(WRIST, 0.135), (WRIST + FORE * 0.22, 0.150), (WRIST + FORE * (CUFF + 0.12), 0.158)], flat=0.58)
    dorsum = b.dome([P(0.425, 0.05), P(0.485, 0.15), P(0.535, 0.245), P(0.595, 0.33), P(0.70, 0.345),
                     WRIST + NU * 0.14 + D * 0.02, WRIST + NU * 0.02 + D * 0.08, WRIST - NU * 0.13 + D * 0.01,
                     P(0.62, -0.14), P(0.46, -0.115), P(0.355, -0.08), P(0.345, -0.025), P(0.385, 0.02)],
                    0.12, 0.58)
    knuck = sum(b.bump(k, 0.020, 0.024) for k in (K2, K3, K4, K5))
    tend = sum(b.ridge(k, WRIST + (k - WRIST) * 0.05, 0.006, 0.010) for k in (K2, K3, K4, K5))
    middle = b.tube([(P(0.165, 0.060), 0.036), (P(0.235, 0.080), 0.040), (P(0.32, 0.120), 0.044), (K3, 0.050)])
    body = np.maximum.reduce([fore, dorsum + (knuck + tend) * (dorsum > 0), middle])
    body = cv2.GaussianBlur(body, (0, 0), 0.011 * b.k) * (cv2.GaussianBlur((body > 0).astype(np.float32), (0, 0), 1) > 0.5)
    b.paint(body, sk, 0.13, occl=0.35)
    b.crease(P(0.235, 0.080), P(0.08, 0.02), 0.03, 0.16)
    b.crease(P(0.32, 0.120), P(0.10, 0.05), 0.034, 0.2)
    b.nail(P(0.14, 0.058), -D + NU * 0.2, 0.028, 0.019, sk)

    # 3. the tool
    tpts = [(P(t * L, 0), max(1e-3, rad * w)) for t, w in _tool_profile(parts)]
    th = b.tube(tpts, flat=1.0)
    proj = ((b.xx / b.k + b.o[0]) * D[0] + (b.yy / b.k + b.o[1]) * D[1]) / L
    alb = np.zeros((b.h, b.w, 3), np.float32)
    gl = np.zeros((b.h, b.w), np.float32)
    pf = np.zeros((b.h, b.w), np.float32)
    for t0, t1, _, _, col, g in parts:
        sel = ((proj >= t0) | (t0 == 0)) & ((proj < t1) | (t1 >= 1))
        if col is None or col == "wet":
            alb[sel] = 255
            pf[sel] = 1.0 if col is None else 0.72
        else:
            alb[sel] = col
        gl[sel] = g
    lit, spec, tm = b.paint(th, alb, gl, shin=40, occl=0.45, skin=False)
    if tool == "brush":
        b.PM = tm * (pf > 0)
        b.PL = (lit * pf).astype(np.float32)
        b.PS = (255 * gl * spec).astype(np.float32)

    # 4. index finger on top of the tool, thumb pressing from the other side.
    #    Their roots fade into the back of the hand (only where there is skin underneath).
    idx = b.tube([(P(0.125, 0.016), 0.034), (P(0.20, 0.026), 0.038), (P(0.295, 0.062), 0.043),
                  (P(0.38, 0.075), 0.047), (K2, 0.050), (P(0.53, 0.11), 0.05)])
    b.paint(idx, sk, 0.14, occl=0.55, alpha=(idx > 0) * _root(b, P(0.53, 0.11), 0.09))
    b.crease(P(0.20, 0.026), D + NU * 0.1, 0.028, 0.2)
    b.crease(P(0.295, 0.060), D + NU * 0.25, 0.034, 0.24)
    b.nail(P(0.112, 0.014), -D - NU * 0.05, 0.034, 0.023, sk)

    T0 = P(0.50, -0.11)
    thumb = b.tube([(P(0.16, -0.040), 0.040), (P(0.24, -0.070), 0.045), (P(0.33, -0.092), 0.052),
                    (P(0.42, -0.105), 0.058), (T0, 0.062)])
    b.paint(thumb, sk, 0.14, occl=0.55, alpha=(thumb > 0) * _root(b, T0, 0.10))
    b.crease(P(0.245, -0.071), D - NU * 0.3, 0.03, 0.22)
    b.nail(P(0.145, -0.034), -D + NU * 0.35, 0.034, 0.025, sk)

    b.texture()
    return _finish(b, sleeve)


def _tool_profile(parts):
    out = []
    for t0, t1, w0, w1, _, _ in parts:
        for u in np.linspace(0, 1, 6)[:-1]:
            out.append((t0 + (t1 - t0) * u, w0 + (w1 - w0) * u))
    out.append((parts[-1][1], parts[-1][3]))
    return out


def _finish(b: _Builder, sleeve: tuple) -> Sprite:
    ss = b.ss
    size = (b.w // ss, b.h // ss)

    def down(a):
        return cv2.resize(a, size, interpolation=cv2.INTER_AREA)

    A = down(b.A)
    C = down(b.C * b.A[..., None]) / np.maximum(A, 1e-4)[..., None]
    # bleed the colour outward so bilinear warping never mixes in black at the edge
    w = cv2.GaussianBlur(A, (0, 0), 6) + 1e-6
    bled = cv2.GaussianBlur(C * A[..., None], (0, 0), 6) / w[..., None]
    C = np.where(A[..., None] > 0.02, C, bled)
    rgb = np.clip(C, 0, 255).astype(np.uint8)
    R = b.k / ss
    anchor = -b.o * R

    hem = anchor + (WRIST + FORE * CUFF) * R
    shadow = cast_shadow(A, anchor, R, hem, FORE)

    paint = None
    if b.PM.any():
        pm = down(b.PM)
        ys, xs = np.nonzero(pm > 0.01)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        paint = (y0, x0, pm[y0:y1, x0:x1].copy(), down(b.PL * b.PM)[y0:y1, x0:x1] / np.maximum(pm[y0:y1, x0:x1], 1e-4),
                 down(b.PS * b.PM)[y0:y1, x0:x1] / np.maximum(pm[y0:y1, x0:x1], 1e-4), C[y0:y1, x0:x1].copy())
    strip, strip_sh, v0, v0s = sleeve_strip(R, sleeve, SLEEVE_R * R)
    return Sprite(rgb, A.astype(np.float32), shadow.astype(np.float32), anchor, R, paint, strip, strip_sh, v0, v0s,
                  hem, FORE.copy(), SLEEVE_R * R)


def cast_shadow(A: np.ndarray, anchor, R: float, hem, fore, height=0.17) -> np.ndarray:
    """Shadow of the hand on the paper. Parts further from the tip are higher above the paper, so
    their shadow moves further; it touches the paper at the tip and stops at the sleeve hem."""
    h, w = A.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.hypot(xx - anchor[0], yy - anchor[1]) / R
    z = np.clip(0.42 * dist, 0, height) * R
    soft = cv2.GaussianBlur(A, (0, 0), 0.010 * R + 1)
    shadow = cv2.remap(soft, (xx - z * SHADOW_DIR[0]).astype(np.float32),
                       (yy - z * SHADOW_DIR[1]).astype(np.float32), cv2.INTER_LINEAR)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 0.008 * R + 1)
    along = ((xx - hem[0]) * fore[0] + (yy - hem[1]) * fore[1]) / R
    return (shadow * np.clip(0.5 - along / 0.08, 0, 1)).astype(np.float32)


@lru_cache(maxsize=3)
def _shirt(shirt):
    if shirt not in SHIRTS:
        raise ValueError("Unknown shirt")
    path = Path(__file__).with_name("assets") / ("sleeve.png" if shirt == "cotton" else f"{shirt}.png")
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)


@lru_cache(maxsize=5)
def sleeve_strip(R: float, color, r: float, shirt="cotton"):
    """Fit the fabric cuff to the wrist. Rows run from the cuff toward the elbow."""
    # The cuff spans y=197..610 in the cutout, with its seam near x=20.
    scale = 2 * r / 413
    fabric = cv2.resize(_shirt(shirt), None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    fabric = cv2.transpose(fabric)
    # Centre the cuff on the wrist, leaving room for the wider forearm.
    pad = max(3, round(0.055 * R))
    fabric = cv2.copyMakeBorder(fabric, pad, 0, pad, pad + round(82 * scale), cv2.BORDER_CONSTANT)
    strip = fabric.astype(np.float32)
    strip[..., 3] /= 255
    # Preserve stitch highlights and folds when tinting the navy shirt.
    rgb = strip[..., :3]
    if shirt == "cotton":
        navy = np.array([85, 58, 43], np.float32)
        tint = np.asarray(color, np.float32)
        rgb[:] = rgb * (tint + 16) / (navy + 16)
    # Continue only the fabric beyond the button on wide frames.
    tail = strip[round(0.55 * len(strip)):]
    extra = max(0, round(4.2 * R) - len(strip))
    if extra:
        extension = cv2.copyMakeBorder(tail, 0, extra, 0, 0, cv2.BORDER_REFLECT)
        strip = np.concatenate([strip, extension[len(tail):]])
    alpha = strip[..., 3]
    shadow = cv2.GaussianBlur(alpha, (0, 0), max(1.0, R * 0.018))
    seam = pad + 20 * scale
    return strip, shadow, seam, seam


# ---------------------------------------------------------------- placing it in a frame
def _hex_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


class HandRig:
    """Draws the hand into frames of one size."""

    def __init__(self, W: int, H: int, tool: str = "pen", skin: str = "medium", sleeve: str = "#2b3a55",
                 size: float = 1.0, photo: str | None = None, fps: int = 30, shirt: str = "cotton"):
        self.W, self.H = W, H
        self.U = 0.50 * min(W, H) * size                              # pixels per hand unit
        if photo:
            from .handphoto import photo_sprite
            self.sp = photo_sprite(photo, _hex_bgr(sleeve), int(round(self.U)))
            if self.sp.paint is not None:
                # Recolour only this render's copy of the cached brush.
                self.sp = replace(self.sp, rgb=self.sp.rgb.copy())
        else:
            self.sp = build_sprite(tool, skin, _hex_bgr(sleeve), int(min(self.U, 620)))
        if shirt != "cotton":
            # Share the same grip cache across outfits, including uploaded hands.
            strip, shadow, seam, v0 = sleeve_strip(self.sp.R, None, self.sp.sleeve_r, shirt)
            self.sp = replace(self.sp, strip=strip, strip_shadow=shadow, strip_v0=seam, shadow_v0=v0)
        self.k = self.U / self.sp.R
        self.elbow_ref = np.array([W / 2, H / 2]) + FORE * 1.15 * max(W, H)
        self.base_ang = np.arctan2(FORE[1], FORE[0])
        # turn the sprite so its forearm points the way the built-in hand's does (toward the lower right)
        self.turn = self.base_ang - float(np.arctan2(self.sp.fore[1], self.sp.fore[0]))
        self.photo = bool(photo)
        self.rotation = None
        self.fps = fps
        if photo:
            # A photographed grip already has a bent wrist. Keep the shaft
            # rising away from the paper as the forearm swings across the page.
            self.turn += np.deg2rad(24) - self.base_ang
        self._paint = None
        self.strip_rgb = np.clip(self.sp.strip[..., :3], 0, 255).astype(np.uint8)
        self.strip_a = np.ascontiguousarray(self.sp.strip[..., 3])

    def angle(self, tip: np.ndarray) -> float:
        v = self.elbow_ref - tip
        a = np.arctan2(v[1], v[0]) - self.base_ang
        a = (a + np.pi) % (2 * np.pi) - np.pi
        return float(np.clip(0.75 * a, -0.38, 0.38))

    def _recolour(self, paint) -> None:
        sp = self.sp
        if sp.paint is None or paint is None:
            return
        key = tuple(int(v) for v in paint)
        if key == self._paint:
            return
        self._paint = key
        y0, x0, cover, lit, spec, base = sp.paint
        col = np.asarray(key, np.float32) * lit[..., None] + spec[..., None]
        patch = base * (1 - cover[..., None]) + col * cover[..., None]
        sp.rgb[y0:y0 + cover.shape[0], x0:x0 + cover.shape[1]] = np.clip(patch, 0, 255).astype(np.uint8)

    def draw(self, frame: np.ndarray, tip, lifted: float = 0.0, paint=None) -> None:
        sp = self.sp
        tip = np.asarray(tip, np.float64)
        self._recolour(paint)
        th = self.angle(tip)
        if self.photo:
            # Rotate the forearm more slowly than the point moves. Preserve
            # exact contact at the anchor even on short, rapid shading strokes.
            th *= 0.38
            if self.rotation is not None:
                th = self.rotation + np.clip(th - self.rotation, -0.65 / self.fps, 0.65 / self.fps)
            self.rotation = th
        th += self.turn
        s = self.k * (1 + (0.008 if self.photo else 0.07) * lifted)
        c, si = np.cos(th) * s, np.sin(th) * s
        A = np.array([[c, -si], [si, c]])
        t = tip - A @ sp.anchor
        M = np.hstack([A, t[:, None]])
        H, W = frame.shape[:2]

        # shadow on the paper: further away and fainter while the pen is in the air
        lift_off = SHADOW_DIR * self.U * (0.035 if self.photo else 0.10) * lifted
        Msh = M.copy()
        Msh[:, 2] += lift_off
        self._blend(frame, sp.shadow, None, Msh, strength=0.30 - 0.08 * lifted)
        # sleeve shadow and sleeve
        fore = A @ sp.fore / s
        hem = M @ np.array([*sp.hem, 1.0])
        cuff_height = 0.055 if self.photo else 0.14
        self._strip(frame, sp.strip_shadow, None, hem + SHADOW_DIR * self.U * cuff_height + lift_off, fore,
                    s, sp.shadow_v0, strength=0.26 - 0.06 * lifted)
        self._blend(frame, sp.rgb, sp.alpha, M)
        self._strip(frame, self.strip_a, self.strip_rgb, hem, fore, s, sp.strip_v0)

    def _roi(self, M, w, h):
        H, W = self.H, self.W
        corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64)
        pts = corners @ M.T
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int)
        return max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)

    def _blend(self, frame, img, alpha, M, strength: float = 1.0):
        h, w = img.shape[:2]
        x0, y0, x1, y1 = self._roi(M, w, h)
        if x1 <= x0 or y1 <= y0:
            return
        Mr = M.copy()
        Mr[:, 2] -= (x0, y0)
        size = (x1 - x0, y1 - y0)
        roi = frame[y0:y1, x0:x1]
        if alpha is None:                                              # a shadow: darken
            a = cv2.warpAffine(img, Mr, size, flags=cv2.INTER_LINEAR) * np.float32(strength)
            src = np.zeros_like(roi)
        else:
            a = cv2.warpAffine(alpha, Mr, size, flags=cv2.INTER_LINEAR)
            src = cv2.warpAffine(img, Mr, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        roi[:] = cv2.blendLinear(src, roi, a, 1 - a)

    def _strip(self, frame, alpha, rgb, hem, fore, s, v0: float, strength: float = 1.0):
        """Project the fabric along the arm with room for its widest folds."""
        sp = self.sp
        H, W = frame.shape[:2]
        across = np.array([-fore[1], fore[0]])
        r = alpha.shape[1] * s / 2
        far = hem + fore * 3 * max(W, H)
        back = hem - fore * v0 * s
        pts = np.array([back + across * r * 1.1, back - across * r * 1.1, far + across * r * 1.1, far - across * r * 1.1])
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 <= x0 or y1 <= y0:
            return
        cols = alpha.shape[1]
        # frame pixel -> strip (u: column, v: row)
        inv = np.array([[across[0] / s, across[1] / s, 0], [fore[0] / s, fore[1] / s, 0]])
        o = np.array([x0, y0]) - hem
        inv[0, 2] = across @ o / s + cols / 2 - 0.5
        inv[1, 2] = fore @ o / s + v0
        size = (x1 - x0, y1 - y0)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        a = cv2.warpAffine(alpha, inv, size, flags=flags, borderMode=cv2.BORDER_REPLICATE)
        roi = frame[y0:y1, x0:x1]
        if rgb is None:
            a *= np.float32(strength)
            src = np.zeros_like(roi)
        else:
            src = cv2.warpAffine(rgb, inv, size, flags=flags, borderMode=cv2.BORDER_REPLICATE)
        roi[:] = cv2.blendLinear(src, roi, a, 1 - a)
