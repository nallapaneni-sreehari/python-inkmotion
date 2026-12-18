"""Image -> drawable strokes.

Steps: load -> grayscale -> denoise/contrast -> sketch line map (difference of Gaussians)
-> thin to 1-pixel centrelines (keeping each line's thickness) -> trace into connected
polylines -> smooth and resample
-> classify (outline / inner / detail) -> style extras (hatching, stipple dots).
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import DrawConfig


# ---------------------------------------------------------------- data model
@dataclass
class Stroke:
    id: int
    kind: str                 # outline | inner | detail | shade | dot
    width: float              # relative thickness (1.0 = normal pen)
    points: np.ndarray        # (N, 2) float32, x/y in analysis-image pixels
    priority: int = 0         # lower = drawn earlier
    widths: np.ndarray | None = None  # (N,) thickness at each point (pen pressure), 1.0 = normal
    opacity: float = 1.0      # pencil strokes are partly transparent and build up tone
    color: tuple[int, int, int] | None = None  # BGR; None = the medium's ink/graphite colour
    brush: str = ""           # pen | pencil | soft | oil | flat ("" = from the medium)
    px: float = 0.0           # brush diameter in analysis pixels (0 = normal pen width)

    def point_widths(self) -> np.ndarray:
        return self.widths if self.widths is not None else np.ones(len(self.points), np.float32)

    def reverse(self) -> None:
        self.points = self.points[::-1].copy()
        if self.widths is not None:
            self.widths = self.widths[::-1].copy()

    @property
    def length(self) -> float:
        if len(self.points) < 2:
            return 0.0
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())


@dataclass
class StrokeSet:
    width: int
    height: int
    strokes: list[Stroke] = field(default_factory=list)
    continuous: bool = False  # single-line style: pen never lifts
    medium: str = "pen"       # pen | pencil | ballpoint | oil | paint

    subject_count: int = 0  # first background index, zero for a single pass
    silhouette: np.ndarray | None = None  # paint boundary at analysis resolution

    def to_json(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "continuous": self.continuous,
            "medium": self.medium,
            "subject_count": self.subject_count,
            **({"silhouette": base64.b64encode(cv2.imencode(".png", self.silhouette)[1]).decode("ascii")}
               if self.silhouette is not None else {}),
            "strokes": [
                {"id": s.id, "kind": s.kind, "width": round(s.width, 3), "priority": s.priority,
                 "points": np.round(s.points, 1).tolist(),
                 **({"widths": np.round(s.widths, 2).tolist()} if s.widths is not None else {}),
                 **({"opacity": round(s.opacity, 3)} if s.opacity != 1.0 else {}),
                 **({"color": list(s.color)} if s.color is not None else {}),
                 **({"brush": s.brush} if s.brush else {}),
                 **({"px": round(s.px, 2)} if s.px else {})}
                for s in self.strokes
            ],
        }

    @classmethod
    def from_json(cls, d: dict) -> "StrokeSet":
        return cls(
            width=d["width"], height=d["height"], continuous=d.get("continuous", False),
            medium=d.get("medium", "pen"),
            subject_count=d.get("subject_count", 0),
            silhouette=cv2.imdecode(np.frombuffer(base64.b64decode(d["silhouette"]), np.uint8),
                                    cv2.IMREAD_GRAYSCALE) if "silhouette" in d else None,
            strokes=[Stroke(s["id"], s["kind"], s["width"], np.asarray(s["points"], np.float32),
                            s.get("priority", 0),
                            np.asarray(s["widths"], np.float32) if "widths" in s else None,
                            s.get("opacity", 1.0),
                            tuple(s["color"]) if "color" in s else None,
                            s.get("brush", ""), s.get("px", 0.0))
                     for s in d["strokes"]],
        )

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json()))

    @classmethod
    def load(cls, path: Path) -> "StrokeSet":
        return cls.from_json(json.loads(Path(path).read_text()))

    def stats(self) -> dict:
        kinds: dict[str, int] = {}
        for s in self.strokes:
            kinds[s.kind] = kinds.get(s.kind, 0) + 1
        return {"strokes": len(self.strokes), "kinds": kinds,
                "ink_length": round(sum(s.length for s in self.strokes))}

    def to_svg(self, stroke_px: float = 1.6) -> str:
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
                 f'width="{self.width}" height="{self.height}">',
                 f'<rect width="100%" height="100%" fill="#fff"/>',
                 '<g fill="none" stroke="#111" stroke-linecap="round" stroke-linejoin="round">']
        for s in self.strokes:
            w = (s.px or stroke_px * s.width) * float(s.point_widths().mean())
            col = "#111" if s.color is None else "#%02x%02x%02x" % (s.color[2], s.color[1], s.color[0])
            if s.kind == "dot" or len(s.points) < 2:
                x, y = s.points[0]
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{w * 0.6:.2f}" fill="{col}" fill-opacity="{s.opacity:.2f}" stroke="none"/>')
            else:
                d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in s.points)
                parts.append(f'<path d="{d}" stroke="{col}" stroke-width="{w:.2f}" stroke-opacity="{s.opacity:.2f}"/>')
        parts.append("</g></svg>")
        return "\n".join(parts)


# ---------------------------------------------------------------- image loading
def load_image(path: str | Path) -> np.ndarray:
    """Read PNG/JPG/WEBP as BGR; transparent areas become white paper."""
    data = np.fromfile(str(path), dtype=np.uint8)  # works with non-ASCII paths on Windows
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not read the image (unsupported or damaged file)")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    return img


def resize_to_work(img: np.ndarray, work_size: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = work_size / max(h, w)
    if abs(s - 1) < 1e-3:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def preprocess(img: np.ndarray, cfg: DrawConfig) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if cfg.blur > 0:
        k = cfg.blur | 1
        gray = cv2.bilateralFilter(gray, k, 20 + k * 6, k * 2)
    if cfg.contrast > 0:
        gray = cv2.createCLAHE(clipLimit=cfg.contrast, tileGridSize=(8, 8)).apply(gray)
    return gray


# ---------------------------------------------------------------- line map
def line_map(gray: np.ndarray, cfg: DrawConfig) -> np.ndarray:
    """Sketch lines with a difference of Gaussians (the classic pencil-sketch filter).

    Marks the dark side of every edge and every thin dark feature, with a line
    thickness that follows how strong the feature is. Unlike plain edge
    detection it keeps eyes, hair and beard texture as separate lines.
    """
    d = float(np.clip(cfg.detail, 0, 1))
    scale = max(gray.shape) / 1200
    sigma = max(0.9, (2.3 - 1.3 * d) * scale)
    g = gray.astype(np.float32) / 255
    dog = cv2.GaussianBlur(g, (0, 0), sigma) - 0.98 * cv2.GaussianBlur(g, (0, 0), sigma * 1.6)
    eps = -(0.003 + 0.008 * (1 - d))
    lines = (dog < eps).astype(np.uint8) * 255
    if scale >= 0.8:  # remove single-pixel noise (on small images that would erase real lines)
        lines = cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # fill drawn ink lines (cartoons, line art) solid, so a thick line becomes one
    # band and is traced once along its centre instead of along both sides
    k = max(9, round(max(gray.shape) / 60) | 1)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.bitwise_or(lines, (bh > 70).astype(np.uint8) * 255)


def remove_small(binary: np.ndarray, min_pixels: int) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats((binary > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_pixels
    return keep[labels]


# ---------------------------------------------------------------- skeleton tracing
_NEIGH = [(0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def trace_skeleton(skel: np.ndarray) -> list[np.ndarray]:
    """Walk a 1-pixel skeleton into connected polylines (x, y).

    Walks start at line ends, then junctions, then anything left (closed loops),
    so each branch becomes one continuous stroke instead of scattered pixels.
    """
    sk = skel.astype(bool)
    h, w = sk.shape
    nb = cv2.filter2D(sk.astype(np.uint8), -1, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8),
                      borderType=cv2.BORDER_CONSTANT)
    unvisited = sk.copy()

    def next_pixel(y: int, x: int, prev_dir: tuple[int, int] | None):
        best, best_score = None, -9
        for dy, dx in _NEIGH:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and unvisited[yy, xx]:
                # prefer continuing in the same direction, then straight over diagonal
                score = 0 if dy == 0 or dx == 0 else -0.5
                if prev_dir is not None:
                    score += dy * prev_dir[0] + dx * prev_dir[1]
                if score > best_score:
                    best, best_score = (yy, xx, dy, dx), score
        return best

    paths: list[np.ndarray] = []

    def walk(y: int, x: int) -> None:
        pts = [(x, y)]
        unvisited[y, x] = False
        prev = None
        while True:
            n = next_pixel(y, x, prev)
            if n is None:
                break
            y, x, dy, dx = n
            prev = (dy, dx)
            unvisited[y, x] = False
            pts.append((x, y))
        if len(pts) > 1:
            paths.append(np.array(pts, np.float32))

    ends = np.argwhere(sk & (nb == 1))
    junctions = np.argwhere(sk & (nb >= 3))
    rest = np.argwhere(sk)
    for group in (ends, junctions, rest):
        for y, x in group:
            y, x = int(y), int(x)
            while unvisited[y, x] or next_pixel(y, x, None) is not None:
                walk(y, x)
    return paths


def join_paths(paths: list[np.ndarray], gap: float = 2.5) -> list[np.ndarray]:
    """Join polylines whose ends touch, so the pen lifts less often."""
    paths = [p for p in paths if len(p) >= 2]
    changed = True
    while changed and len(paths) > 1:
        changed = False
        ends = np.array([[p[0, :2], p[-1, :2]] for p in paths]).reshape(-1, 2)  # 2 rows per path
        used = np.zeros(len(paths), bool)
        out = []
        order = np.argsort([-len(p) for p in paths])
        for i in order:
            if used[i]:
                continue
            cur = paths[i]
            used[i] = True
            for _ in range(8):  # grow at the tail a few times
                d = np.hypot(*(ends - cur[-1, :2]).T)
                d[np.repeat(used, 2)] = np.inf
                j = int(np.argmin(d))
                if d[j] > gap:
                    break
                k = j // 2
                other = paths[k] if j % 2 == 0 else paths[k][::-1]
                cur = np.vstack([cur, other])
                used[k] = True
                changed = True
            out.append(cur)
        paths = out
    return paths


def smooth_resample(p: np.ndarray, smooth: float, step: float = 2.0) -> np.ndarray:
    """Smooth a pixel path into a flowing curve and resample it evenly.

    `p` has columns x, y and line thickness; all three are smoothed. Unlike
    polygon simplification this never produces boxy corners.
    """
    closed = len(p) > 8 and np.hypot(*(p[0, :2] - p[-1, :2])) < 2.0
    k = 3 + 2 * int(round(max(0.0, smooth) * 2))           # odd window: 3, 5, 7, ...
    if len(p) >= 4 and k > 1:
        k = min(k, len(p) // 2 * 2 - 1) if not closed else k
        h = k // 2
        pad = (np.vstack([p[-h:], p, p[:h]]) if closed
               else np.vstack([np.repeat(p[:1], h, 0), p, np.repeat(p[-1:], h, 0)]))
        kernel = np.ones(k) / k
        sm = np.stack([np.convolve(pad[:, i], kernel, mode="valid") for i in range(p.shape[1])], 1)
        if not closed:
            sm[0, :2], sm[-1, :2] = p[0, :2], p[-1, :2]
        p = sm
    seg = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    if cum[-1] < step:
        return p.astype(np.float32)
    t = np.linspace(0, cum[-1], max(2, int(cum[-1] / step) + 1))
    return np.stack([np.interp(t, cum, p[:, i]) for i in range(p.shape[1])], 1).astype(np.float32)


def taper(points: np.ndarray, ramp_px: float = 14.0) -> np.ndarray:
    """Pen pressure: thin at the start and end of a stroke, full in the middle."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    a = np.concatenate([[0], np.cumsum(seg)])
    ramp = max(1e-3, min(ramp_px, a[-1] / 3))
    return np.clip(0.3 + 0.7 * np.minimum(a, a[-1] - a) / ramp, 0.3, 1.0).astype(np.float32)


# ---------------------------------------------------------------- styles
def edge_strokes(gray: np.ndarray, cfg: DrawConfig, detail: float | None = None,
                 variation: float = 0.35) -> list[Stroke]:
    """Sketch lines as strokes. `variation` 0 = even pen, 1 = thickness follows the image."""
    c = DrawConfig(**{**cfg.__dict__, "detail": cfg.detail if detail is None else detail})
    lines = line_map(gray, c)
    lines = remove_small(lines, max(6, int(cfg.min_length * 1.5))).astype(np.uint8) * 255
    thick = cv2.distanceTransform(lines, cv2.DIST_L2, 3) * 2    # line thickness around each pixel
    skel = cv2.ximgproc.thinning(lines) > 0
    paths = []
    for p in trace_skeleton(skel):
        xs, ys = p[:, 0].astype(int), p[:, 1].astype(int)
        paths.append(np.column_stack([p, thick[ys, xs]]))
    paths = join_paths(paths)
    paths = [smooth_resample(p, cfg.simplify) for p in paths]
    # specks were already removed as whole blobs above; inside a kept blob even short
    # pieces are real (hair, beard), so only drop tiny skeleton spurs here
    min_piece = max(4.0, cfg.min_length * 0.25)
    paths = [p for p in paths if len(p) >= 2 and np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum() >= min_piece]
    if not paths:
        return []

    med = float(np.median(np.concatenate([p[:, 2] for p in paths]))) or 1.0
    strokes = []
    for p in paths:
        rel = np.clip(p[:, 2] / med, 0.35, 2.5)
        rel = 1 + (rel - 1) * variation
        pts = p[:, :2].copy()
        strokes.append(Stroke(0, "detail", 1.0, pts, widths=(rel * taper(pts)).astype(np.float32)))

    # classify by length: longest strokes carrying half the ink are the main outlines
    strokes.sort(key=lambda s: -s.length)
    total = sum(s.length for s in strokes) or 1
    acc = 0.0
    for s in strokes:
        frac = acc / total
        s.kind, s.width, s.priority = (("outline", 1.0, 0) if frac < 0.5 else
                                       ("inner", 0.9, 1) if frac < 0.8 else
                                       ("detail", 0.8, 2))
        acc += s.length
    return strokes


def hatch_segments(mask: np.ndarray, angle: float, spacing: int, min_len: int) -> list[np.ndarray]:
    h, w = mask.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c) + 2, int(h * c + w * s) + 2
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    rot = cv2.warpAffine(mask, M, (nw, nh), flags=cv2.INTER_NEAREST)
    inv = cv2.invertAffineTransform(M)
    segs = []
    for i, y in enumerate(range(spacing // 2, nh, spacing)):
        row = (rot[y] > 0).astype(np.int8)
        d = np.diff(np.concatenate([[0], row, [0]]))
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1):
            if b - a < min_len:
                continue
            pts = np.array([[a + 1, y], [b - 1, y]], np.float32)
            if i % 2:
                pts = pts[::-1]
            segs.append((pts @ inv[:, :2].T + inv[:, 2]).astype(np.float32))
    return segs


def subject_mask(gray: np.ndarray) -> np.ndarray:
    """True where the subject is. A smooth, featureless area touching the image
    border (studio backdrop, sky, plain wall) counts as background and is left
    as blank paper, the way an artist would leave it."""
    g = gray.astype(np.float32)
    r = max(5, round(max(gray.shape) / 80))
    mean = cv2.blur(g, (r, r))
    std = np.sqrt(np.maximum(cv2.blur(g * g, (r, r)) - mean * mean, 0))
    smooth = (std < 7).astype(np.uint8)
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    n, labels = cv2.connectedComponents(smooth)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    bg = np.isin(labels, border[border > 0])
    if bg.mean() > 0.85:          # almost everything smooth: nothing to separate
        return np.ones_like(bg)
    bg = cv2.morphologyEx(bg.astype(np.uint8), cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1, r * 2 + 1))) > 0
    return ~bg


def hand_hatch(mask: np.ndarray, angle: float, spacing: int, rng: np.random.Generator,
               piece: tuple[int, int] = (14, 44)) -> list[np.ndarray]:
    """Hatching drawn like a hand: short strokes along parallel lines, with a
    little wobble in angle and position, each one tapered."""
    out = []
    for seg in hatch_segments(mask, angle + rng.uniform(-4, 4), spacing, min_len=max(5, spacing)):
        a, b = seg[0].astype(np.float64), seg[-1].astype(np.float64)
        length = float(np.hypot(*(b - a)))
        d = (b - a) / max(length, 1e-6)
        nrm = np.array([-d[1], d[0]])
        pos = 0.0
        while pos < length - 4:
            L = min(rng.uniform(*piece), length - pos)
            p0 = a + d * pos + nrm * rng.uniform(-0.8, 0.8)
            p1 = a + d * (pos + L) + nrm * rng.uniform(-0.8, 0.8)
            n = max(2, int(L / 3))
            out.append(np.linspace(p0, p1, n).astype(np.float32))
            pos += L + rng.uniform(1.5, 4)
    return out


def shade_strokes(gray: np.ndarray, cfg: DrawConfig, thresholds: list[float], width: float) -> list[Stroke]:
    """Tone shading: each threshold adds one hatch layer over darker tones."""
    tone = cv2.GaussianBlur(gray, (0, 0), 3)
    fg = subject_mask(gray)
    angles = [45, -45, 0, 90]
    spacing = max(3, round(cfg.hatch_spacing * max(gray.shape) / 1200))
    rng = np.random.default_rng(11)               # deterministic
    k = max(5, round(max(gray.shape) / 90)) | 1
    out = []
    for i, thr in enumerate(thresholds):
        mask = ((tone < thr) & fg).astype(np.uint8) * 255
        # only shade areas, not dark lines (those are already drawn by the pen lines)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        for pts in hand_hatch(mask, angles[i % 4], spacing, rng):
            out.append(Stroke(0, "shade", width, pts, priority=3 + i, widths=taper(pts, 6)))
    return out


def hatch_strokes(gray: np.ndarray, cfg: DrawConfig) -> list[Stroke]:
    n = max(1, min(cfg.shade_levels, 4))
    return shade_strokes(gray, cfg, [165 - i * (120 / n) for i in range(n)], 0.6)


def stipple_strokes(gray: np.ndarray, cfg: DrawConfig) -> list[Stroke]:
    tone = cv2.GaussianBlur(gray, (0, 0), 2).astype(np.float32)
    dark = np.clip(1 - tone / 225, 0, 1) ** 2.2
    total = dark.sum()
    if total <= 0:
        return []
    rng = np.random.default_rng(7)                # deterministic
    n = int(min(cfg.stipple_dots, np.count_nonzero(dark)))
    idx = rng.choice(dark.size, size=n, replace=False, p=(dark / total).ravel())
    ys, xs = np.divmod(idx, dark.shape[1])
    pts = np.stack([xs, ys], 1).astype(np.float32) + rng.random((n, 2), dtype=np.float32) - 0.5
    return [Stroke(0, "dot", 0.9, p[None, :], priority=5) for p in pts]


def direction_field(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Direction an artist would shade in at each pixel: along edges, hair and folds
    (perpendicular to the local gradient), from a smoothed structure tensor.
    Returns unit vectors tx, ty and a 0..1 confidence."""
    scale = max(gray.shape) / 1200
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0 * scale + 0.5)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    s = 5 * scale + 1
    j11 = cv2.GaussianBlur(gx * gx, (0, 0), s)
    j22 = cv2.GaussianBlur(gy * gy, (0, 0), s)
    j12 = cv2.GaussianBlur(gx * gy, (0, 0), s)
    theta = 0.5 * np.arctan2(2 * j12, j11 - j22)          # gradient direction
    coh = np.sqrt((j11 - j22) ** 2 + 4 * j12 ** 2) / (j11 + j22 + 1e-3)
    tx, ty = -np.sin(theta), np.cos(theta)               # along the edge
    # where there is no clear direction fall back to the classic 45-degree hatch
    c = np.clip(coh * 2.5, 0, 1)
    tx = tx * c + 0.7071 * (1 - c)
    ty = ty * c - 0.7071 * (1 - c)
    n = np.sqrt(tx * tx + ty * ty) + 1e-6
    return (tx / n).astype(np.float32), (ty / n).astype(np.float32), c.astype(np.float32)


def streamline(x: float, y: float, length: float, tx: np.ndarray, ty: np.ndarray,
               mask: np.ndarray, rot: tuple[float, float], step: float = 1.5) -> np.ndarray:
    """Follow the direction field from (x, y) for up to `length` pixels, both ways."""
    h, w = mask.shape
    cr, sr = rot

    def run(x, y, sign):
        pts = []
        px = py = None
        for _ in range(int(length / 2 / step)):
            xi, yi = int(x), int(y)
            if not (0 <= xi < w and 0 <= yi < h) or not mask[yi, xi]:
                break
            vx, vy = tx[yi, xi], ty[yi, xi]
            vx, vy = vx * cr - vy * sr, vx * sr + vy * cr
            if px is None:
                vx, vy = vx * sign, vy * sign
            elif vx * px + vy * py < 0:
                vx, vy = -vx, -vy
            x, y = x + vx * step, y + vy * step
            px, py = vx, vy
            pts.append((x, y))
        return pts

    fwd = run(x, y, 1)
    back = run(x, y, -1)
    return np.array(back[::-1] + [(x, y)] + fwd, np.float32)


def pencil_shading(gray: np.ndarray, cfg: DrawConfig) -> list[Stroke]:
    """Layers of graphite strokes that follow the form, darker tones get more layers.

    Tone thresholds come from the subject's own brightness range, so a dark
    photo still keeps its highlights white and a bright one still gets shadows.
    """
    scale = max(gray.shape) / 1200
    tone = cv2.GaussianBlur(gray, (0, 0), 2 * scale + 0.5).astype(np.float32)
    fg = subject_mask(gray)
    if not fg.any():
        return []
    tx, ty, _ = direction_field(gray)
    vals = tone[fg]
    rng = np.random.default_rng(13)                  # deterministic
    line_gap = max(2.5, cfg.hatch_spacing * 0.45 * scale)   # distance between strokes in one layer
    avg_len = 26 * scale + 6
    grid = np.sqrt(line_gap * avg_len)
    # (percentile of subject tone, rotation from the flow, opacity, width, priority)
    layers = [
        (93, 0, 0.08, 4.5, 3),    # very light, wide base over the subject (soft form, like smudged graphite)
        (70, 0, 0.22, 1.4, 4),    # soft shadows, following the form
        (45, 0, 0.32, 1.2, 5),    # mid shadows, a second pass along the form
        (28, 35, 0.42, 1.1, 6),   # dark: crossing at an angle
        (15, 0, 0.45, 1.1, 7),    # darker still, back along the form
        (7, -35, 0.50, 1.0, 8),   # darkest accents
    ][: max(1, min(cfg.shade_levels + 3, 6))]
    out: list[Stroke] = []
    h, w = gray.shape
    for pct, rot_deg, opacity, width, prio in layers:
        thr = min(float(np.percentile(vals, pct)), 200.0)
        mask = (tone < thr) & fg
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        if not mask.any():
            continue
        r = np.radians(rot_deg)
        rot = (float(np.cos(r)), float(np.sin(r)))
        g = grid * (1.4 if prio == 3 else 1.0)
        ys, xs = np.mgrid[g / 2:h:g, g / 2:w:g]
        xs = xs.ravel() + rng.uniform(-g / 2, g / 2, xs.size)
        ys = ys.ravel() + rng.uniform(-g / 2, g / 2, ys.size)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        xs, ys = xs[ok], ys[ok]
        keep = mask[ys.astype(int), xs.astype(int)]
        for x, y in zip(xs[keep], ys[keep]):
            L = rng.uniform(0.6, 1.4) * avg_len * (1.5 if prio == 3 else 1.0)
            pts = streamline(float(x), float(y), L, tx, ty, mask, rot)
            if len(pts) < 3:
                continue
            pts = pts[:: 2] if len(pts) > 6 else pts       # 3 px spacing is enough
            # darker spots press harder
            d = 1 - tone[np.clip(pts[:, 1].astype(int), 0, h - 1), np.clip(pts[:, 0].astype(int), 0, w - 1)] / 255
            out.append(Stroke(0, "shade", width, pts, priority=prio,
                              widths=(taper(pts, 8) * (0.75 + 0.5 * d)).astype(np.float32),
                              opacity=opacity * float(0.85 + 0.3 * d.mean())))
    return out


def pencil_strokes(gray: np.ndarray, cfg: DrawConfig) -> list[Stroke]:
    lines = edge_strokes(gray, cfg, variation=0.8)
    for s in lines:
        # graphite lines: stronger features are darker, faint ones stay light
        s.opacity = float(np.clip(0.35 + 0.4 * s.point_widths().mean(), 0.35, 0.85)) * (1.0 if s.kind == "outline" else 0.85)
        s.width *= 1.15
    return lines + pencil_shading(gray, cfg)


# ---------------------------------------------------------------- main entry
def extract_strokes(image: str | Path | np.ndarray, cfg: DrawConfig) -> StrokeSet:
    from .order import foreground_mask, order_strokes, split_strokes  # local import keeps modules independent

    img = load_image(image) if not isinstance(image, np.ndarray) else image
    img = resize_to_work(img, cfg.work_size)
    gray = preprocess(img, cfg)
    h, w = gray.shape

    from . import paint
    painted = {"realistic": paint.realistic_pencil, "oil": paint.oil_painting,
               "paint": paint.color_painting, "ballpoint": paint.ballpoint}
    if cfg.style in painted:
        strokes = painted[cfg.style](img, gray, cfg)
    elif cfg.style == "pencil":
        strokes = pencil_strokes(gray, cfg)
    elif cfg.style == "outline":
        strokes = edge_strokes(gray, cfg)
    elif cfg.style == "ink":
        # pen lines plus light shading in the darkest areas (hair, beard, shadows)
        strokes = edge_strokes(gray, cfg, variation=1.0) + shade_strokes(gray, cfg, [85, 50], 0.55)
    elif cfg.style == "hatch":
        strokes = edge_strokes(gray, cfg, detail=cfg.detail * 0.7) + hatch_strokes(gray, cfg)
    elif cfg.style == "stipple":
        outl = [s for s in edge_strokes(gray, cfg, detail=cfg.detail * 0.6) if s.kind == "outline"]
        strokes = outl + stipple_strokes(gray, cfg)
    elif cfg.style == "single_line":
        strokes = [s for s in edge_strokes(gray, cfg, detail=cfg.detail * 0.8) if s.kind == "outline"]
    else:
        raise ValueError(cfg.style)

    subject_count = 0
    silhouette = None
    mask = foreground_mask(img) if len(strokes) > 1 else None
    continuous = cfg.style == "single_line"
    if mask is not None:
        subject, background = split_strokes(strokes, mask)
        if subject and background:
            first = order_strokes(subject, continuous=continuous)
            strokes = first + order_strokes(background, continuous=continuous, bottom_up=True)
            if not continuous:
                subject_count = len(first)
                if cfg.style in ("oil", "paint"):
                    silhouette = mask.astype(np.uint8) * 255
        else:
            mask = None
    if mask is None:
        strokes = order_strokes(strokes, continuous=continuous)
    if cfg.style == "single_line" and strokes:
        # one continuous line: the pen never lifts, jumps become connecting lines
        strokes = [Stroke(0, "outline", 1.0, np.vstack([s.points for s in strokes]),
                          widths=np.concatenate([s.point_widths() for s in strokes]))]
    for i, s in enumerate(strokes):
        s.id = i
    return StrokeSet(w, h, strokes, continuous=continuous, subject_count=subject_count, silhouette=silhouette,
                     medium={"pencil": "pencil", "realistic": "pencil", "ballpoint": "ballpoint",
                             "oil": "oil", "paint": "paint"}.get(cfg.style, "pen"))
