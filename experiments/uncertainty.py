# experiments/uncertainty.py
"""E2: disagreement between maps as a training-free uncertainty proxy."""

import numpy as np

from evaluation.protocols.uvdoc import CANVAS, LINE_POSITIONS

from .maps import resample_map, to_pixels


def dispersion(maps : list[np.ndarray], source_size : tuple[int, int]) -> np.ndarray :
    """Per output pixel: sqrt(var_x + var_y) of the predicted source points, in source pixels."""
    if (len(maps) < 2) :
        raise ValueError("Dispersion needs at least two maps")
    width, height = source_size
    points = np.stack([to_pixels(m, width, height) for m in maps])
    return np.sqrt(points[..., 0].var(axis=0) + points[..., 1].var(axis=0)).astype(np.float32)


def per_line_uncertainty(uncertainty : np.ndarray, positions : np.ndarray = LINE_POSITIONS) -> list[dict] :
    """Mean uncertainty along each ideal output line on the 1000 x 1000 metric canvas.

    A horizontal line at texture row p must appear on output row p after a
    perfect rectification; the map is resized to the canvas exactly as the
    metric resizes the backward map (bilinear, align_corners=True).
    """
    canvas = resample_map(np.stack([uncertainty, uncertainty], axis=-1), CANVAS, CANVAS)[..., 0]
    rows = []
    for position in positions :
        rows.append({"direction" : "horizontal", "position" : int(position), "u" : float(canvas[position, :].mean())})
    for position in positions :
        rows.append({"direction" : "vertical", "position" : int(position), "u" : float(canvas[:, position].mean())})
    return rows


def boundary_baseline(position : int, canvas : int = CANVAS) -> float :
    """Naive proxy: lines closer to the page border are assumed more uncertain."""
    return float(abs(position - (canvas - 1) / 2))


def document_mask_from_uv(uvmap : np.ndarray, size : tuple[int, int]) -> np.ndarray :
    """Image-frame document mask (finite UV), resized to (W, H) with nearest neighbour."""
    import cv2
    valid = np.isfinite(uvmap).all(axis=-1).astype(np.uint8)
    return cv2.resize(valid, size, interpolation=cv2.INTER_NEAREST).astype(bool)


def occlusion_rectangle(mask : np.ndarray, fraction : float, seed : int) -> tuple[int, int, int, int] :
    """Axis-aligned rectangle (x0, y0, x1, y1) covering ~fraction of the document area."""
    rng = np.random.default_rng(seed)
    rows, cols = np.where(mask)
    if (not len(rows)) :
        raise ValueError("Empty document mask")
    area = fraction * len(rows)
    aspect = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
    h = int(np.clip(np.sqrt(area / aspect), 4, rows.max() - rows.min()))
    w = int(np.clip(area / max(h, 1), 4, cols.max() - cols.min()))
    best = None
    for _ in range(200) :
        y0 = int(rng.integers(rows.min(), max(rows.min() + 1, rows.max() - h + 1)))
        x0 = int(rng.integers(cols.min(), max(cols.min() + 1, cols.max() - w + 1)))
        covered = mask[y0 : y0 + h, x0 : x0 + w].mean()
        if (best is None or covered > best[0]) :
            best = (covered, (x0, y0, x0 + w, y0 + h))
        if (covered > 0.98) :
            break
    return best[1]


def apply_occlusion(image_rgb : np.ndarray, rect : tuple[int, int, int, int], mask : np.ndarray,
                    fill : str = "doc_median") -> np.ndarray :
    x0, y0, x1, y1 = rect
    out = image_rgb.copy()
    if (fill == "doc_median") :
        colour = np.median(image_rgb[mask], axis=0).astype(np.uint8)
    elif (fill == "gray") :
        colour = np.array([127, 127, 127], np.uint8)
    else :
        raise ValueError(f"Unknown occlusion fill {fill!r}")
    out[y0 : y1, x0 : x1] = colour
    return out


def region_split(consensus_map : np.ndarray, rect : tuple[int, int, int, int],
                 source_size : tuple[int, int]) -> np.ndarray :
    """Output pixels whose consensus source point falls inside the occluded rectangle."""
    width, height = source_size
    px = to_pixels(consensus_map, width, height)
    x0, y0, x1, y1 = rect
    return (px[..., 0] >= x0) & (px[..., 0] < x1) & (px[..., 1] >= y0) & (px[..., 1] < y1)
