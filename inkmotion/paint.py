"""Painterly strokes: rebuild a picture from curved brush strokes.

Based on Hertzmann, "Painterly Rendering with Curved Brush Strokes of Multiple
Sizes" (SIGGRAPH 1998). The picture is painted in layers from a big brush to a
small one. In each layer a stroke is only placed where the canvas so far still
differs from the (blurred) photo, so big brushes block in the shapes and small
ones add detail only where it is needed. Each stroke takes its colour from the
photo and curves along the contours (across the brightness gradient).

Everything is deterministic and the geometry of the photo is kept: the result
converges to the photo as the brush gets smaller.
"""
from __future__ import annotations

import cv2
import numpy as np

from .strokes import Stroke


def _lum(img: np.ndarray) -> np.ndarray:
    return img[..., 0] * 0.114 + img[..., 1] * 0.587 + img[..., 2] * 0.299


def _trace(x0: int, y0: int, R: float, ref: np.ndarray, canvas: np.ndarray, gx: np.ndarray, gy: np.ndarray,
           max_len: int, min_len: int, fc: float, stay: np.ndarray | None = None) -> np.ndarray:
    """One curved stroke starting at (x0, y0), following the contour."""
    h, w = ref.shape[:2]
    color = ref[y0, x0]
    pts = [(float(x0), float(y0))]
    x, y = float(x0), float(y0)
    dxp = dyp = 0.0
    for i in range(1, max_len + 1):
        xi, yi = int(x), int(y)
        r, c = ref[yi, xi], canvas[yi, xi]
        if i > min_len:
            # stop when the canvas here is already closer to the photo than this stroke's colour
            if abs(r[0] - c[0]) + abs(r[1] - c[1]) + abs(r[2] - c[2]) < \
               abs(r[0] - color[0]) + abs(r[1] - color[1]) + abs(r[2] - color[2]):
                break
        gxv, gyv = gx[yi, xi], gy[yi, xi]
        mag = (gxv * gxv + gyv * gyv) ** 0.5
        if mag < 1e-2:
            if i == 1:
                break
            dx, dy = dxp, dyp                      # flat area: keep going straight
        else:
            dx, dy = -gyv / mag, gxv / mag        # along the contour
            if dxp * dx + dyp * dy < 0:
                dx, dy = -dx, -dy
            dx, dy = fc * dx + (1 - fc) * dxp, fc * dy + (1 - fc) * dyp
            n = (dx * dx + dy * dy) ** 0.5 or 1.0
            dx, dy = dx / n, dy / n
        x, y = x + R * dx, y + R * dy
        if not (0 <= x < w and 0 <= y < h) or (stay is not None and not stay[int(y), int(x)]):
            break
        pts.append((x, y))
        dxp, dyp = dx, dy
    if len(pts) == 1:                              # a dab
        pts.append((x0 + R * 0.4, y0 + R * 0.25))
    return np.array(pts, np.float32)


def paint_layers(
    ref: np.ndarray,
    radii: list[float],
    threshold: float,
    *,
    brush_for: callable,
    opacity_for: callable = lambda R: 1.0,
    color_for: callable = lambda c, R: c,
    max_len: int = 16,
    min_len: int = 3,
    curvature: float = 0.7,
    darken: bool = False,
    paper: tuple = (246, 249, 250),
    priority0: int = 10,
    skip: np.ndarray | None = None,
    seed: int = 1,
) -> list[Stroke]:
    """Paint `ref` (BGR uint8, analysis size) with brushes of the given radii (pixels).

    darken=True simulates a medium that can only darken (graphite, ink).
    `skip` is an optional bool mask of places that need no strokes at all.
    """
    h, w = ref.shape[:2]
    canvas = np.empty((h, w, 3), np.float32)
    canvas[:] = paper
    rng = np.random.default_rng(seed)
    out: list[Stroke] = []
    for li, R in enumerate(radii):
        refR = cv2.GaussianBlur(ref, (0, 0), max(0.5, R * 0.5)).astype(np.float32)
        L = _lum(refR)
        g = cv2.GaussianBlur(L, (0, 0), max(1.0, R * 0.6))
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)

        diff = np.abs(canvas - refR).sum(axis=2) / 3
        if darken:  # graphite cannot lighten: only places that are still too light count
            diff = np.where(_lum(canvas) > L + 2, diff, 0)
        if skip is not None:
            diff[skip] = 0

        grid = max(1, int(round(R)))
        gh, gw = h // grid, w // grid
        cell = diff[: gh * grid, : gw * grid].reshape(gh, grid, gw, grid)
        mean = cell.mean(axis=(1, 3))
        cy, cx = np.nonzero(mean > threshold)
        if len(cy) == 0:
            continue
        sub = cell[cy, :, cx, :].reshape(len(cy), -1)          # (cells, grid*grid)
        arg = sub.argmax(axis=1)
        ys = cy * grid + arg // grid
        xs = cx * grid + arg % grid
        order = rng.permutation(len(ys))

        layer = []
        for i in order:
            pts = _trace(int(xs[i]), int(ys[i]), R, refR, canvas, gx, gy, max_len, min_len, curvature,
                         None if skip is None else ~skip)
            c = refR[ys[i], xs[i]]
            layer.append((pts, c))

        # paint the layer on the simulated canvas (the next layer looks at the result)
        sim = canvas.copy()
        thick = max(1, int(round(2 * R)))
        for pts, c in layer:
            col = tuple(float(v) for v in color_for(c, R))
            cv2.polylines(sim, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], False, col, thick, cv2.LINE_8)
        canvas = np.minimum(canvas, sim) if darken else sim

        brush, op = brush_for(R), opacity_for(R)
        for pts, c in layer:
            col = tuple(int(round(v)) for v in np.clip(color_for(c, R), 0, 255))
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            a = np.concatenate([[0], np.cumsum(seg)])
            tail = np.clip(np.minimum(a, a[-1] - a) / max(R, 1e-3), 0, 1)
            out.append(Stroke(0, "paint", 1.0, pts, priority=priority0 + li,
                              widths=(0.8 + 0.2 * tail).astype(np.float32),
                              opacity=op, color=col, brush=brush, px=2 * R))
    return out


# ---------------------------------------------------------------- styles built on the brush engine
def _soft_subject(gray: np.ndarray) -> np.ndarray:
    """Subject mask with a soft edge (0..1), so the drawing fades into the paper."""
    from .strokes import subject_mask
    scale = max(gray.shape) / 1200
    fg = subject_mask(gray).astype(np.float32)
    return cv2.GaussianBlur(fg, (0, 0), 18 * scale + 2)


def _keep_on_subject(strokes: list[Stroke], soft: np.ndarray, min_v: float = 0.35) -> list[Stroke]:
    h, w = soft.shape
    out = []
    for s in strokes:
        x, y = s.points[len(s.points) // 2]
        if soft[min(int(y), h - 1), min(int(x), w - 1)] >= min_v:
            out.append(s)
    return out


def _tone_flow(t: np.ndarray, region: np.ndarray, scale: float, gap: float, length: float,
               rot_deg: float, px: float, opacity: float, priority: int, seed: int,
               detail: np.ndarray | None = None) -> list[Stroke]:
    """Pencil strokes along the form, each shaded to the photo's tone under it.

    With darken blending a stroke never makes the paper darker than its own
    tone, so overlapping strokes settle at the photo's tone instead of going
    black, and the paper grain between them gives the graphite texture."""
    from .strokes import direction_field, streamline, taper
    h, w = t.shape
    tx, ty, _ = direction_field(t.astype(np.uint8))
    rng = np.random.default_rng(seed)
    r = np.radians(rot_deg)
    rot = (float(np.cos(r)), float(np.sin(r)))
    grid = np.sqrt(gap * length)
    ys, xs = np.mgrid[grid / 2:h:grid, grid / 2:w:grid]
    xs = xs.ravel() + rng.uniform(-grid / 2, grid / 2, xs.size)
    ys = ys.ravel() + rng.uniform(-grid / 2, grid / 2, ys.size)
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    xs, ys = xs[ok], ys[ok]
    keep = region[ys.astype(int), xs.astype(int)]
    graphite = np.array([1.02, 1.0, 0.98], np.float32)
    out = []
    for x, y in zip(xs[keep], ys[keep]):
        # fine detail (eyes, mouth, curls) gets short careful strokes, open areas long ones
        k = 1.0 if detail is None else 1.0 - 0.7 * float(detail[int(y), int(x)])
        pts = streamline(float(x), float(y), rng.uniform(0.6, 1.4) * length * k, tx, ty, region, rot)
        if len(pts) < 3:
            continue
        pts = pts[::2] if len(pts) > 6 else pts
        tone = float(np.median(t[np.clip(pts[:, 1].astype(int), 0, h - 1), np.clip(pts[:, 0].astype(int), 0, w - 1)]))
        col = tuple(int(v) for v in np.clip(tone * 0.94 * graphite, 0, 255))
        out.append(Stroke(0, "shade", 1.0, pts, priority=priority, widths=(0.5 + 0.5 * taper(pts, 6)).astype(np.float32),
                          opacity=opacity, color=col, brush="pencil", px=px))
    return out


def realistic_pencil(img: np.ndarray, gray: np.ndarray, cfg) -> list[Stroke]:
    """Graphite portrait the way an artist builds one:
    light construction lines -> soft tone with a blending stump -> pencil strokes
    along the form shaded to the photo's tone (two passes, the second crossing in
    the darks) -> crisp dark detail lines."""
    from .strokes import edge_strokes, tight_subject_mask
    scale = max(gray.shape) / 1200
    fg = tight_subject_mask(gray, img).astype(np.float32)
    soft = cv2.GaussianBlur(fg, (0, 0), 2.5 * scale + 1)
    g = gray.astype(np.float32)
    sel = soft > 0.5
    lo, hi = np.percentile(g[sel] if sel.any() else g, [1, 99.5])
    t = np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255)
    t = 255 * (t / 255) ** 1.1                            # keep the highlights bright
    t = 255 - (255 - t) * soft                            # background stays clean paper
    t = cv2.GaussianBlur(t, (0, 0), 0.7 * scale + 0.3)
    ref = cv2.cvtColor(t.astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # 1. soft tone with a blending stump: a light version of the picture
    stump = paint_layers(
        ref, [r * scale for r in (12, 7)], threshold=10, darken=True, max_len=10, min_len=3, curvature=0.8,
        brush_for=lambda R: "soft", opacity_for=lambda R: 0.6,
        color_for=lambda c, R: np.clip(255 - (255 - c) * 0.6, 0, 255), priority0=10,
        # keep the soft stump away from the outline (its blur would glow past it)
        skip=cv2.erode(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(30 * scale) | 1,) * 2)) < 0.5,
    )
    # 2. pencil strokes along the form, toned to the photo
    d = float(np.clip(cfg.detail, 0, 1))
    gap = max(1.6, (cfg.hatch_spacing / 9) * (3.0 - 1.2 * d) * scale)
    shaded = (t < 236) & (fg > 0)
    from .strokes import line_map
    busy = cv2.GaussianBlur((line_map(gray, cfg) > 0).astype(np.float32), (0, 0), 6 * scale + 1)
    busy = np.clip(busy / max(float(np.percentile(busy, 98)), 1e-3), 0, 1)
    flow = _tone_flow(t, shaded, scale, gap, 24 * scale + 6, 0, 2.0 * scale + 0.6, 0.8, 12, seed=21, detail=busy)
    darks = (t < 120) & shaded
    cross = _tone_flow(t, darks, scale, gap * 1.4, 18 * scale + 5, 35, 1.8 * scale + 0.6, 0.8, 13, seed=22, detail=busy)
    # 3. lines: light construction lines first, crisp dark details last
    lines = _keep_on_subject(edge_strokes(gray, cfg, variation=0.8), soft)
    for s in lines:
        s.brush, s.opacity, s.width = "pencil", 0.35, 1.0
    accents = [Stroke(0, "detail", 0.9, s.points.copy(), priority=20, widths=s.widths, opacity=0.7, brush="pencil")
               for s in lines]
    return lines + stump + flow + cross + accents


def oil_painting(img: np.ndarray, gray: np.ndarray, cfg) -> list[Stroke]:
    scale = max(gray.shape) / 1200
    ref = cv2.bilateralFilter(img, 7, 30, 5)
    hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.15, 0, 255)      # oils are a little richer than photos
    ref = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    d = float(np.clip(cfg.detail, 0, 1))
    radii = [r * scale for r in (24, 12, 6, 3 + (1 - d) * 2)]
    return paint_layers(
        ref, radii, threshold=16, max_len=14, min_len=2, curvature=0.75,
        brush_for=lambda R: "oil", opacity_for=lambda R: 0.95, paper=(222, 232, 238), priority0=10,
    )


def _quantize(img: np.ndarray, k: int) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(2)
    sample = lab[rng.choice(len(lab), size=min(len(lab), 60000), replace=False)]
    cv2.setRNGSeed(2)
    _, _, centers = cv2.kmeans(sample, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
                               2, cv2.KMEANS_PP_CENTERS)
    labels = np.empty(len(lab), np.int32)
    for i in range(0, len(lab), 200000):
        chunk = lab[i:i + 200000]
        labels[i:i + 200000] = ((chunk[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
    q = centers[labels].reshape(img.shape).astype(np.uint8)
    return cv2.cvtColor(q, cv2.COLOR_LAB2BGR)


def color_painting(img: np.ndarray, gray: np.ndarray, cfg) -> list[Stroke]:
    """Digital illustration: flat colour shapes painted with a brush, ink lines on top,
    background left white."""
    from .strokes import edge_strokes
    scale = max(gray.shape) / 1200
    sm = img
    for _ in range(3):
        sm = cv2.bilateralFilter(sm, 9, 35, 9)
    q = cv2.medianBlur(_quantize(sm, 14), 5)
    from .strokes import tight_subject_mask
    fg = tight_subject_mask(gray, img).astype(np.float32)
    soft = cv2.GaussianBlur(fg, (0, 0), 2 * scale + 1)[..., None]   # crisp edge, no grey halo
    paper = np.array([246, 249, 250], np.float32)        # background = the paper colour, so no white edge
    ref = (q * soft + paper * (1 - soft)).astype(np.uint8)
    paint = paint_layers(
        ref, [r * scale for r in (14, 7, 3.5)], threshold=14, max_len=20, min_len=3, curvature=0.6,
        brush_for=lambda R: "flat", opacity_for=lambda R: 1.0, priority0=10,
    )
    lines = _keep_on_subject(edge_strokes(gray, cfg, detail=cfg.detail * 0.8, variation=0.9), soft[..., 0])
    for s in lines:  # ink lines over the colour
        s.brush, s.color, s.opacity, s.width = "pen", (38, 30, 28), 0.9, 0.9
        s.priority += 30
    return paint + lines


def ballpoint(img: np.ndarray, gray: np.ndarray, cfg) -> list[Stroke]:
    """Blue ballpoint pen: the pencil sketch structure drawn with thin, steady ink."""
    from .strokes import pencil_strokes
    out = pencil_strokes(gray, cfg)
    for s in out:
        s.brush = "pen"
        s.opacity = float(min(0.95, s.opacity * 1.25))
        s.width *= 0.6 if s.kind == "shade" else 0.8
    return out
