# experiments/axisrefine/cues.py
"""S2: straight-line cues on the near-flat image rendered by the front-end map.

After the front-end, text lines are already close to horizontal and margins
close to vertical, which is exactly where simple axis-aligned morphology and
line-segment detection work. Every cue is a set of canvas points that should
share one y (axis "h") or one x (axis "v") on the flat page:

* text      (h): text lines from horizontally dilated ink, Page-Dewarp style
* margin    (v): left/right ends of text lines that line up in a column
* segment   (h/v): long rules found by LSD (table rules, underlines, separators)
* box       (h/v): sides of large rectangular frames (tables, figures)
* boundary  (h/v): page edges; these carry a fixed target (the frame edge)

Detection works in R0+ pixels; points are returned in canvas px (see warp.py).
"""

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..maps import resample_map
from .warp import CANVAS, extend_map, norm_to_canvas


@dataclass
class Cue :
    axis : str                       # "h" constrains y, "v" constrains x
    kind : str
    points : np.ndarray              # N x 2 canvas px (x, y)
    weight : float = 1.0
    target : float | None = None     # fixed canvas coordinate (boundaries); None = free level

    @property
    def coordinate(self) -> np.ndarray :
        return self.points[:, 1] if self.axis == "h" else self.points[:, 0]

    @property
    def position(self) -> float :
        return float(np.mean(self.coordinate))


@dataclass
class Rendered :
    image : np.ndarray               # Hr x Wr x 3 uint8, R0+
    valid : np.ndarray               # Hr x Wr bool, sample fell inside the source image
    ex : float                       # normalized extension of the frame in x
    ey : float

    @property
    def shape(self) -> tuple[int, int] :
        return self.image.shape[:2]

    def to_canvas(self, xy : np.ndarray) -> np.ndarray :
        """R0+ pixel (x, y) -> canvas px."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        height, width = self.shape
        ux = -1.0 - self.ex + xy[:, 0] * (2.0 + 2.0 * self.ex) / (width - 1)
        uy = -1.0 - self.ey + xy[:, 1] * (2.0 + 2.0 * self.ey) / (height - 1)
        return np.stack([norm_to_canvas(ux), norm_to_canvas(uy)], axis=1)

    def px_per_canvas(self) -> tuple[float, float] :
        height, width = self.shape
        return ((width - 1) / ((CANVAS - 1) * (1 + self.ex)), (height - 1) / ((CANVAS - 1) * (1 + self.ey)))

    def frame_box(self) -> tuple[float, float, float, float] :
        """Pixel box (x0, y0, x1, y1) of the original [-1, 1] frame inside R0+."""
        height, width = self.shape
        x0 = self.ex / (2 + 2 * self.ex) * (width - 1)
        y0 = self.ey / (2 + 2 * self.ey) * (height - 1)
        return x0, y0, width - 1 - x0, height - 1 - y0


def render_r0(image_rgb : np.ndarray, map_hwc : np.ndarray, pad : float = 0.05, long_side : int = 1600) -> Rendered :
    """Sample the source once with the extended front-end map (bilinear, zeros outside)."""
    extended, ex, ey = extend_map(map_hwc, pad)
    h, w = extended.shape[:2]
    scale = long_side / max(h, w)
    height, width = max(16, int(round(h * scale))), max(16, int(round(w * scale)))
    grid = resample_map(extended, height, width)
    source = torch.from_numpy(np.ascontiguousarray(image_rgb.transpose(2, 0, 1) / 255.0)).float()[None]
    with torch.inference_mode() :
        out = F.grid_sample(source, torch.from_numpy(grid)[None], mode="bilinear", padding_mode="zeros",
                            align_corners=True)
    image = (out[0].numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    valid = (np.abs(grid) <= 1.0).all(axis=-1)
    return Rendered(image, valid, ex, ey)


# --------------------------------------------------------------------------- helpers


def _odd(value : float, minimum : int = 3) -> int :
    k = max(minimum, int(round(value)))
    return k if k % 2 else k + 1


def _gray(rendered : Rendered) -> np.ndarray :
    gray = cv2.cvtColor(rendered.image, cv2.COLOR_RGB2GRAY)
    if (rendered.valid.any() and not rendered.valid.all()) :
        gray = gray.copy()
        gray[~rendered.valid] = int(np.median(gray[rendered.valid]))
    return gray


def _normalize_shading(gray : np.ndarray) -> np.ndarray :
    """Divide by a large-scale paper estimate so ink contrast is uniform."""
    k = _odd(max(gray.shape) / 30, 15)
    background = cv2.medianBlur(cv2.dilate(gray, np.ones((5, 5), np.uint8)), min(k, 255))
    return np.clip(gray.astype(np.float32) / np.maximum(background.astype(np.float32), 1.0) * 255.0, 0, 255).astype(np.uint8)


def _sample_step(rendered : Rendered, step_canvas : float) -> float :
    sx, _ = rendered.px_per_canvas()
    return max(1.0, step_canvas * sx)


def _cue(rendered : Rendered, axis : str, kind : str, xy_px : np.ndarray, weight : float,
         target : float | None = None, min_points : int = 3) -> Cue | None :
    xy_px = np.asarray(xy_px, dtype=np.float64).reshape(-1, 2)
    if (len(xy_px) < min_points) :
        return None
    return Cue(axis, kind, rendered.to_canvas(xy_px), float(weight), target)


# --------------------------------------------------------------------------- page mask and boundaries


def page_mask(rendered : Rendered, gray : np.ndarray, min_contrast : float) -> tuple[np.ndarray | None, float] :
    """Paper region (component at the frame centre after Otsu); None if paper/background contrast is low."""
    valid = rendered.valid
    if (valid.sum() < 100) :
        return None, 0.0
    blur = cv2.GaussianBlur(gray, (0, 0), max(gray.shape) / 200)
    threshold, _ = cv2.threshold(blur[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = (blur > threshold) & valid
    height, width = gray.shape
    # The paper is whichever class dominates the central fifth of the frame (one pixel may be ink).
    box = (slice(2 * height // 5, 3 * height // 5 + 1), slice(2 * width // 5, 3 * width // 5 + 1))
    candidate = bright if bright[box].mean() >= 0.5 else (~bright & valid)
    count, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=4)
    central = labels[box][labels[box] > 0]
    if (count < 2 or not len(central)) :
        return None, 0.0
    mask = labels == np.bincount(central).argmax()
    # Fill holes (ink, figures) so only the outer edge remains.
    k = _odd(max(gray.shape) / 25, 15)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    padded = np.pad(mask, 1)
    flood = np.zeros((height + 4, width + 4), np.uint8)
    cv2.floodFill(padded, flood, (0, 0), 2)
    mask = mask.astype(bool) | (padded == 0)[1:-1, 1:-1]
    outside = valid & ~mask
    if (outside.sum() < 50 or mask.sum() < 0.2 * valid.sum()) :
        return None, 0.0
    contrast = abs(float(blur[mask].mean()) - float(blur[outside].mean()))
    return (mask if contrast >= min_contrast else None), contrast


def boundary_cues(rendered : Rendered, mask : np.ndarray, step_px : float, weight : float) -> list[Cue] :
    """Visible page edges (not the edge of the source image) as anchored cues."""
    height, width = mask.shape
    valid = rendered.valid
    cues = []
    ys_any, xs_any = np.nonzero(mask)
    if (not len(xs_any)) :
        return cues
    x_lo, x_hi, y_lo, y_hi = xs_any.min(), xs_any.max(), ys_any.min(), ys_any.max()

    def run(side : str) -> None :
        horizontal = side in ("top", "bottom")
        lo, hi = (x_lo, x_hi) if horizontal else (y_lo, y_hi)
        margin = 0.1 * (hi - lo)
        positions = np.arange(lo + margin, hi - margin, step_px).astype(int)
        points = []
        for t in positions :
            line = mask[:, t] if horizontal else mask[t, :]
            idx = np.nonzero(line)[0]
            if (not len(idx)) :
                continue
            edge = idx[0] if side in ("top", "left") else idx[-1]
            outer = edge - 2 if side in ("top", "left") else edge + 2
            limit = height if horizontal else width
            if (outer < 0 or outer >= limit) :
                continue          # edge touches the rendered border: not observed
            probe = valid[outer, t] if horizontal else valid[t, outer]
            if (not probe) :
                continue          # beyond the edge lies no image: this is the photo border
            points.append((t, edge) if horizontal else (edge, t))
        if (len(points) < 5 or len(points) * step_px < 0.3 * (hi - lo)) :
            return
        axis = "h" if horizontal else "v"
        target = 0.0 if side in ("top", "left") else float(CANVAS - 1)
        cue = _cue(rendered, axis, f"boundary_{side}", np.array(points, dtype=np.float64), weight, target)
        if (cue is not None) :
            cues.append(cue)

    for side in ("top", "bottom", "left", "right") :
        run(side)
    return cues


# --------------------------------------------------------------------------- text lines and margins


@dataclass
class TextLine :
    points : np.ndarray              # pixel centreline points
    left : np.ndarray                # pixel (x, y) of the left end
    right : np.ndarray


@dataclass
class TextResult :
    char_height : float | None
    lines : list[TextLine] = field(default_factory=list)
    n_components : int = 0


def _ink(gray_norm : np.ndarray, region : np.ndarray) -> np.ndarray :
    block = _odd(max(gray_norm.shape) / 50, 15)
    binary = cv2.adaptiveThreshold(gray_norm, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 15)
    binary[~region] = 0
    return binary


def text_lines(binary : np.ndarray, step_px : float, cfg : dict) -> TextResult :
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    height, width = binary.shape
    w, h, area = stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_AREA]
    chars = (area >= 3) & (h >= 3) & (h <= 0.1 * height) & (w <= 0.3 * width)
    if (chars.sum() < cfg.get("min_components", 20)) :
        return TextResult(None, [], int(chars.sum()))
    char_height = float(np.median(h[chars]))
    keep = np.zeros(count, bool)
    keep[1:] = chars
    glyphs = keep[labels].astype(np.uint8) * 255
    text = cfg["text"]
    k = _odd(char_height, 3)
    joined = cv2.dilate(glyphs, np.ones((1, k), np.uint8))
    n_span, span_labels, span_stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    lo, hi = text["height_range"]
    max_angle = np.deg2rad(text["max_angle_deg"])
    spans = []
    for s in range(1, n_span) :
        x, y, sw, sh, _ = span_stats[s]
        if (sw < text["min_aspect"] * sh or sh < lo * char_height or sh > hi * char_height) :
            continue
        roi = span_labels[y : y + sh, x : x + sw] == s
        ys, xs = np.nonzero(roi)
        if (len(xs) < 10) :
            continue
        cov = np.cov(np.stack([xs, ys]).astype(np.float64))
        angle = 0.5 * np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])
        if (abs(angle) > max_angle) :
            continue
        counts = roi.sum(axis=0)
        centres = (roi * np.arange(sh)[:, None]).sum(axis=0) / np.maximum(counts, 1)
        cols = np.nonzero(counts)[0]
        sample = np.unique(np.concatenate([np.arange(cols[0], cols[-1] + 1, step_px).astype(int), [cols[-1]]]))
        sample = sample[counts[sample] > 0]
        pts = np.stack([x + sample, y + centres[sample]], axis=1).astype(np.float64)
        spans.append(pts)
    spans.sort(key=lambda p : p[0, 0])
    lines : list[list[np.ndarray]] = []
    gap = text["join_gap_hc"] * char_height
    for pts in spans :
        best = None
        for i, line in enumerate(lines) :
            end = line[-1][-1]
            dx = pts[0, 0] - end[0]
            if (0 <= dx <= gap and abs(pts[0, 1] - end[1]) < 0.5 * char_height) :
                if (best is None or dx < best[1]) :
                    best = (i, dx)
        if (best is None) :
            lines.append([pts])
        else :
            lines[best[0]].append(pts)
    result = []
    for parts in lines :
        pts = np.concatenate(parts)
        if (pts[-1, 0] - pts[0, 0] < 4 * char_height) :
            continue
        result.append(TextLine(pts, pts[0], pts[-1]))
    return TextResult(char_height, result, int(chars.sum()))


def margin_cues(rendered : Rendered, lines : list[TextLine], char_height : float, cfg : dict,
                weight : float) -> list[Cue] :
    """Columns of aligned line ends: clustered in x, validated by a robust quadratic fit x(y)."""
    m = cfg["margins"]
    height = rendered.shape[0]
    page_height = height / (1 + rendered.ey)
    cues = []
    for side in ("left", "right") :
        ends = np.array([line.left if side == "left" else line.right for line in lines], dtype=np.float64)
        if (len(ends) < m["min_members"]) :
            continue
        order = np.argsort(ends[:, 0])
        ends = ends[order]
        breaks = np.nonzero(np.diff(ends[:, 0]) > char_height)[0] + 1
        for group in np.split(ends, breaks) :
            if (len(group) < m["min_members"]) :
                continue
            x, y = group[:, 0], group[:, 1]
            inliers = np.ones(len(group), bool)
            for _ in range(3) :
                if (inliers.sum() < 3) :
                    break
                deg = 2 if inliers.sum() >= 5 else 1
                coef = np.polyfit(y[inliers], x[inliers], deg)
                inliers = np.abs(x - np.polyval(coef, y)) < m["inlier_tol_hc"] * char_height
            if (inliers.sum() < m["min_members"]) :
                continue
            if (np.ptp(y[inliers]) < m["min_span"] * page_height) :
                continue
            slope = np.polyval(np.polyder(coef), np.median(y[inliers]))
            if (abs(slope) > np.tan(np.deg2rad(m["max_slope_deg"]))) :
                continue
            if (side == "right" and inliers.mean() < m["right_min_inlier_ratio"]) :
                continue
            cue = _cue(rendered, "v", f"margin_{side}", group[inliers], weight)
            if (cue is not None) :
                cues.append(cue)
    return cues


# --------------------------------------------------------------------------- segments and boxes


def _detect_segments(gray : np.ndarray) -> np.ndarray :
    """N x 4 (x1, y1, x2, y2): LSD when available, else probabilistic Hough on Canny edges."""
    try :
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        found = detector.detect(gray)[0]
        if (found is not None) :
            return found.reshape(-1, 4).astype(np.float64)
        return np.zeros((0, 4))
    except (cv2.error, AttributeError) :
        edges = cv2.Canny(gray, 50, 150)
        found = cv2.HoughLinesP(edges, 1, np.pi / 360, 80, minLineLength=max(gray.shape) // 20, maxLineGap=4)
        return np.zeros((0, 4)) if found is None else found.reshape(-1, 4).astype(np.float64)


def _snap(gray : np.ndarray, x : np.ndarray, y : np.ndarray, horizontal : bool, radius : int = 3) -> np.ndarray :
    """Move points across the segment to the darkest pixel nearby (keeps the real curvature)."""
    height, width = gray.shape
    offsets = np.arange(-radius, radius + 1)
    if (horizontal) :
        xs = np.clip(np.round(x).astype(int), 0, width - 1)
        ys = np.clip(np.round(y).astype(int)[:, None] + offsets, 0, height - 1)
        values = gray[ys, xs[:, None]].astype(np.float64)
        best = ys[np.arange(len(xs)), values.argmin(axis=1)]
        contrast = np.median(values, axis=1) - values.min(axis=1)
        return np.where(contrast > 20, best, y)
    ys = np.clip(np.round(y).astype(int), 0, height - 1)
    xs = np.clip(np.round(x).astype(int)[:, None] + offsets, 0, width - 1)
    values = gray[ys[:, None], xs].astype(np.float64)
    best = xs[np.arange(len(ys)), values.argmin(axis=1)]
    contrast = np.median(values, axis=1) - values.min(axis=1)
    return np.where(contrast > 20, best, x)


def segment_cues(rendered : Rendered, gray : np.ndarray, region : np.ndarray, step_px : float, cfg : dict,
                 weight : float) -> list[Cue] :
    s = cfg["segments"]
    height, width = gray.shape
    x0, y0, x1, y1 = rendered.frame_box()
    cues = []
    for sx, sy, ex, ey in _detect_segments(gray) :
        dx, dy = ex - sx, ey - sy
        length = float(np.hypot(dx, dy))
        if (length < 1) :
            continue
        angle = np.degrees(np.arctan2(abs(dy), abs(dx)))
        if (angle <= s["max_angle_deg"] and length >= s["min_length_h"] * (x1 - x0)) :
            horizontal = True
        elif (angle >= 90 - s["max_angle_deg"] and length >= s["min_length_v"] * (y1 - y0)) :
            horizontal = False
        else :
            continue
        t = np.linspace(0, 1, max(3, int(length / step_px) + 1))
        x, y = sx + t * dx, sy + t * dy
        inside = region[np.clip(np.round(y).astype(int), 0, height - 1), np.clip(np.round(x).astype(int), 0, width - 1)]
        if (inside.mean() < 0.9) :
            continue
        if (horizontal) :
            y = _snap(gray, x, y, True)
        else :
            x = _snap(gray, x, y, False)
        cue = _cue(rendered, "h" if horizontal else "v", "segment", np.stack([x, y], axis=1), weight)
        if (cue is not None) :
            cues.append(cue)
    return cues


def box_cues(rendered : Rendered, binary : np.ndarray, step_px : float, cfg : dict, weight : float) -> list[Cue] :
    """Sides of large, nearly rectangular ink frames (tables, figure borders)."""
    height, width = binary.shape
    min_area = cfg["boxes"]["min_area"] * height * width
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cues = []
    for contour in contours :
        if (cv2.contourArea(contour) < min_area) :
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if (len(approx) != 4 or not cv2.isContourConvex(approx)) :
            continue
        pts = contour.reshape(-1, 2).astype(np.float64)
        bx, by, bw, bh = cv2.boundingRect(contour)
        tol_x, tol_y = 0.05 * bh + 2, 0.05 * bw + 2
        inner_x = (pts[:, 0] > bx + 0.1 * bw) & (pts[:, 0] < bx + 0.9 * bw)
        inner_y = (pts[:, 1] > by + 0.1 * bh) & (pts[:, 1] < by + 0.9 * bh)
        sides = {"top" : inner_x & (pts[:, 1] < by + tol_y), "bottom" : inner_x & (pts[:, 1] > by + bh - 1 - tol_y),
                 "left" : inner_y & (pts[:, 0] < bx + tol_x), "right" : inner_y & (pts[:, 0] > bx + bw - 1 - tol_x)}
        for side, select in sides.items() :
            chosen = pts[select]
            if (len(chosen) < 3) :
                continue
            horizontal = side in ("top", "bottom")
            key = chosen[:, 0] if horizontal else chosen[:, 1]
            order = np.argsort(key)
            chosen, key = chosen[order], key[order]
            # One point per sample step along the side (average duplicates of the 1-px contour).
            bins = np.floor((key - key[0]) / step_px).astype(int)
            merged = np.array([chosen[bins == b].mean(axis=0) for b in np.unique(bins)])
            cue = _cue(rendered, "h" if horizontal else "v", "box", merged, weight)
            if (cue is not None) :
                cues.append(cue)
    return cues


# --------------------------------------------------------------------------- entry point


def extract_cues(rendered : Rendered, cfg : dict) -> tuple[list[Cue], dict] :
    """All cues of one rendered page plus a small statistics dictionary."""
    weights = cfg["weights"]
    step_px = _sample_step(rendered, cfg["point_step_px"])
    gray = _gray(rendered)
    norm = _normalize_shading(gray)
    stats = {"char_height_px" : None, "boundary_contrast" : None}
    cues : list[Cue] = []

    mask, contrast = (None, 0.0)
    if (cfg["boundary"]["enabled"]) :
        mask, contrast = page_mask(rendered, gray, cfg["boundary"]["min_contrast"])
        stats["boundary_contrast"] = round(float(contrast), 2)
        if (mask is not None) :
            cues += boundary_cues(rendered, mask, step_px, weights.get("boundary", 1.0))
    region = rendered.valid if mask is None else (mask & rendered.valid)
    if (region.any()) :
        region = cv2.erode(region.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    binary = _ink(norm, region)

    text = text_lines(binary, step_px, cfg)
    stats["char_height_px"] = text.char_height
    stats["ink_components"] = text.n_components
    for line in text.lines :
        length = rendered.to_canvas(line.points[[0, -1]])
        span = float(abs(length[1, 0] - length[0, 0]))
        cue = _cue(rendered, "h", "text", line.points, weights["text"] * min(1.0, span / 200.0))
        if (cue is not None) :
            cues.append(cue)
    if (text.char_height is not None and text.lines) :
        cues += margin_cues(rendered, text.lines, text.char_height, cfg, weights["margin"])
    if (cfg["segments"]["enabled"]) :
        cues += segment_cues(rendered, norm, region, step_px, cfg, weights["segment"])
    if (cfg["boxes"]["enabled"]) :
        cues += box_cues(rendered, binary, step_px, cfg, weights["box"])

    for kind in sorted({c.kind for c in cues}) :
        stats[f"n_{kind}"] = sum(1 for c in cues if c.kind == kind)
    stats["n_h"] = sum(1 for c in cues if c.axis == "h")
    stats["n_v"] = sum(1 for c in cues if c.axis == "v")
    return cues, stats


def draw_cues(rendered : Rendered, cues : list[Cue]) -> np.ndarray :
    """Overlay for visual QA (M2): h cues red, v cues blue, boundaries green."""
    canvas = rendered.image.copy()
    height, width = rendered.shape
    sx, sy = rendered.px_per_canvas()
    x0, y0, _, _ = rendered.frame_box()
    for cue in cues :
        px = np.stack([x0 + cue.points[:, 0] * sx, y0 + cue.points[:, 1] * sy], axis=1)
        colour = (0, 170, 0) if cue.target is not None else ((220, 0, 0) if cue.axis == "h" else (0, 0, 230))
        cv2.polylines(canvas, [np.round(px).astype(np.int32).reshape(-1, 1, 2)], False, colour, 2, cv2.LINE_AA)
    return canvas


__all__ = ["Cue", "Rendered", "draw_cues", "extract_cues", "render_r0"]
