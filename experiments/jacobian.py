# experiments/jacobian.py
"""E3: Jacobian / foldover diagnostics, a ground-truth backward map, and local repair.

All maps are normalized (align_corners=True) in both the output and the source
frame, so det(J) is a dimensionless area ratio: 1 for an identity-like map,
<= 0 where the map folds (orientation flips) locally.
"""

import numpy as np

from evaluation.protocols.uvdoc import CANVAS

from .maps import resample_map


def jacobian_fields(map_hwc : np.ndarray) -> dict[str, np.ndarray] :
    m = np.asarray(map_hwc, dtype=np.float64)
    h, w = m.shape[:2]
    du, dv = 2.0 / (w - 1), 2.0 / (h - 1)
    dxdu = np.gradient(m[..., 0], du, axis=1)
    dxdv = np.gradient(m[..., 0], dv, axis=0)
    dydu = np.gradient(m[..., 1], du, axis=1)
    dydv = np.gradient(m[..., 1], dv, axis=0)
    det = dxdu * dydv - dxdv * dydu
    frob = dxdu ** 2 + dxdv ** 2 + dydu ** 2 + dydv ** 2
    root = np.sqrt(np.maximum(frob ** 2 - 4 * det ** 2, 0))
    s1 = np.sqrt((frob + root) / 2)
    s2 = np.sqrt(np.maximum((frob - root) / 2, 0))
    return {"det" : det, "s1" : s1, "s2" : s2}


def jacobian_stats(map_hwc : np.ndarray, analysis_size : int | None = 512) -> dict :
    m = resample_map(map_hwc, analysis_size, analysis_size) if analysis_size else np.asarray(map_hwc)
    fields = jacobian_fields(m)
    det, s1, s2 = fields["det"], fields["s1"], fields["s2"]
    positive = det > 0
    logdet = np.log(det[positive]) if positive.any() else np.array([np.nan])
    anisotropy = s1[positive] / np.maximum(s2[positive], 1e-12) if positive.any() else np.array([np.nan])
    return {"foldover_fraction" : float((det <= 0).mean()),
            "sdlogj" : float(np.std(logdet)), "mean_logdet" : float(np.mean(logdet)),
            "anisotropy_p50" : float(np.median(anisotropy)), "anisotropy_p95" : float(np.quantile(anisotropy, 0.95)),
            "out_of_bounds_fraction" : float(np.mean(np.any(np.abs(m) > 1, axis=-1))),
            "analysis_size" : int(m.shape[0])}


def per_line_jacobian(map_hwc : np.ndarray, positions : np.ndarray) -> list[dict] :
    """Mean |log det| along each ideal output line on the metric canvas (regional analysis)."""
    canvas = resample_map(map_hwc, CANVAS, CANVAS)
    det = jacobian_fields(canvas)["det"]
    distortion = np.abs(np.log(np.maximum(det, 1e-6)))
    folded = det <= 0
    rows = []
    for direction in ("horizontal", "vertical") :
        for p in positions :
            line = distortion[p, :] if direction == "horizontal" else distortion[:, p]
            fold = folded[p, :] if direction == "horizontal" else folded[:, p]
            rows.append({"direction" : direction, "position" : int(p), "abs_logdet" : float(line.mean()),
                         "fold_fraction" : float(fold.mean())})
    return rows


def gt_backward_map(uvmap : np.ndarray, out_h : int = 256, out_w : int = 256, stride : int = 2) -> np.ndarray :
    """Invert the ground-truth UV map into a backward map usable by the line metric.

    uv[a, b] is the flat-texture coordinate (u, v) in [0, 1] (align_corners=False
    on the 1000-px texture canvas) of image-frame pixel (a, b). A bm grid row i is
    stretched by the metric to canvas row r = i * 999 / (out_h - 1), whose texture
    coordinate is v = (r + 0.5) / 1000; the bm value there is the image point
    (align_corners=True) whose UV equals (u, v). Scattered linear interpolation,
    nearest-neighbour fill outside the convex hull.
    """
    from scipy.interpolate import griddata
    uv = np.asarray(uvmap, dtype=np.float64)
    huv, wuv = uv.shape[:2]
    rows, cols = np.mgrid[0 : huv : stride, 0 : wuv : stride]
    points = uv[rows, cols]
    keep = np.isfinite(points).all(axis=-1)
    if (keep.sum() < 10) :
        raise ValueError("UV map has too few finite points to invert")
    src = points[keep]
    values = np.stack([2 * cols[keep] / (wuv - 1) - 1, 2 * rows[keep] / (huv - 1) - 1], axis=-1)
    canvas_c = np.arange(out_w) * (CANVAS - 1) / (out_w - 1)
    canvas_r = np.arange(out_h) * (CANVAS - 1) / (out_h - 1)
    qv, qu = np.meshgrid((canvas_r + 0.5) / CANVAS, (canvas_c + 0.5) / CANVAS, indexing="ij")
    query = np.stack([qu.ravel(), qv.ravel()], axis=-1)
    linear = griddata(src, values, query, method="linear")
    missing = ~np.isfinite(linear).all(axis=-1)
    if (missing.any()) :
        linear[missing] = griddata(src, values, query[missing], method="nearest")
    return linear.reshape(out_h, out_w, 2).astype(np.float32)


def repair_foldover(map_hwc : np.ndarray, eps : float = 1e-4, sigma : float = 2.0,
                    max_iter : int = 50, dilate : int = 2) -> tuple[np.ndarray, dict] :
    """Smooth only where det(J) <= eps (plus a small margin) until no fold remains."""
    import cv2
    from scipy.ndimage import gaussian_filter
    m = np.asarray(map_hwc, dtype=np.float32).copy()
    kernel = np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)
    history = []
    for iteration in range(max_iter + 1) :
        det = jacobian_fields(m)["det"]
        bad = det <= eps
        history.append(float(bad.mean()))
        if (not bad.any() or iteration == max_iter) :
            break
        region = cv2.dilate(bad.astype(np.uint8), kernel).astype(bool)
        for c in range(2) :
            blurred = gaussian_filter(m[..., c], sigma, mode="nearest")
            m[..., c][region] = blurred[region]
    changed = float(np.mean(np.any(m != np.asarray(map_hwc, dtype=np.float32), axis=-1)))
    return m, {"iterations" : len(history) - 1, "fold_history" : history, "changed_fraction" : changed,
               "converged" : history[-1] == 0.0}
