# experiments/axisrefine/warp.py
"""S4: residual fields on a control grid, map extension, inversion and composition.

Units are canvas px of the 1000 x 1000 UVDoc line-metric canvas: an output
coordinate u in [-1, 1] (align_corners=True) sits at p = (u + 1) * 999 / 2.

A residual field is a pair of n x n control grids (theta_x, theta_y) whose
nodes are spread uniformly over the extended canvas [lo, hi]^2; between nodes
it is bilinear. It is the *forward* residual F(p) = p + f(p) that sends a point
of the front-end rectified image R0 to the flat page; the correction actually
applied is its inverse C = F^-1, and the final map is B = B_ens o C.
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..iterative import compose
from ..maps import resample_map


CANVAS = 1000
HALF = (CANVAS - 1) / 2


def norm_to_canvas(u) :
    return (np.asarray(u, dtype=np.float64) + 1.0) * HALF


def canvas_to_norm(p) :
    return np.asarray(p, dtype=np.float64) / HALF - 1.0


@dataclass(frozen=True)
class ControlGrid :
    n : int
    lo : float
    hi : float

    @classmethod
    def for_pad(cls, n : int, pad : float) -> "ControlGrid" :
        if (n < 4) :
            raise ValueError("The control grid needs at least 4 x 4 nodes")
        return cls(int(n), float(norm_to_canvas(-1.0 - pad)), float(norm_to_canvas(1.0 + pad)))

    @property
    def spacing(self) -> float :
        return (self.hi - self.lo) / (self.n - 1)

    def nodes(self) -> np.ndarray :
        return np.linspace(self.lo, self.hi, self.n)

    def fractional(self, values) -> np.ndarray :
        """Canvas coordinate -> fractional node index, clamped to the grid."""
        return np.clip((np.asarray(values, dtype=np.float64) - self.lo) / self.spacing, 0.0, self.n - 1.0)


def field_at(grid : ControlGrid, theta : np.ndarray, points : np.ndarray) -> np.ndarray :
    """Bilinear value of one residual component at N x 2 canvas points (x, y)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if (not len(points)) :
        return np.zeros(0)
    coords = np.stack([grid.fractional(points[:, 1]), grid.fractional(points[:, 0])])
    return ndimage.map_coordinates(np.asarray(theta, dtype=np.float64), coords, order=1, mode="nearest")


def extend_map(map_hwc : np.ndarray, pad : float) -> tuple[np.ndarray, float, float] :
    """Linearly extrapolate a normalized backward map to [-1 - e, 1 + e] on each axis.

    The extended lattice continues the original one (same spacing), so inside
    [-1, 1] the values are the original ones exactly. Outside, each pixel takes
    the nearest border value plus the border Jacobian times the offset. Returns
    the map and the actual extensions (ex, ey) in normalized units.
    """
    values = np.asarray(map_hwc, dtype=np.float64)
    height, width = values.shape[:2]
    px, py = int(round(pad * (width - 1) / 2)), int(round(pad * (height - 1) / 2))
    gy, gx = np.gradient(values, axis=(0, 1))
    cols = np.arange(-px, width + px)
    rows = np.arange(-py, height + py)
    cj, ci = np.clip(cols, 0, width - 1), np.clip(rows, 0, height - 1)
    dj, di = (cols - cj)[None, :, None], (rows - ci)[:, None, None]
    out = values[np.ix_(ci, cj)] + dj * gx[np.ix_(ci, cj)] + di * gy[np.ix_(ci, cj)]
    ex = px * 2.0 / (width - 1) if width > 1 else 0.0
    ey = py * 2.0 / (height - 1) if height > 1 else 0.0
    return np.ascontiguousarray(out, dtype=np.float32), ex, ey


@dataclass
class Inversion :
    correction : np.ndarray    # h x w x 2 normalized output -> R0 positions (C)
    max_error_px : float
    converged : bool
    iterations : int


def invert_residual(grid : ControlGrid, theta_x : np.ndarray, theta_y : np.ndarray, height : int, width : int,
                    iterations : int = 10, tol_px : float = 0.05) -> Inversion :
    """C(u) = F^-1(u) by the fixed-point iteration c <- u - f(c) on an h x w output lattice."""
    ys, xs = np.meshgrid(norm_to_canvas(np.linspace(-1, 1, height)), norm_to_canvas(np.linspace(-1, 1, width)),
                         indexing="ij")
    target = np.stack([xs.ravel(), ys.ravel()], axis=1)

    def residual(points : np.ndarray) -> np.ndarray :
        return np.stack([field_at(grid, theta_x, points), field_at(grid, theta_y, points)], axis=1)

    current = target - residual(target)
    done = 0
    for done in range(1, iterations + 1) :
        updated = target - residual(current)
        step = float(np.abs(updated - current).max()) if len(current) else 0.0
        current = updated
        if (step < tol_px / 10) :
            break
    error = float(np.abs(current + residual(current) - target).max()) if len(current) else 0.0
    correction = canvas_to_norm(current).reshape(height, width, 2).astype(np.float32)
    return Inversion(correction, error, error < tol_px, done)


def compose_extended(map_hwc : np.ndarray, correction : np.ndarray, pad : float,
                     out_height : int | None = None, out_width : int | None = None) -> np.ndarray :
    """B = B_ens o C, reading B_ens linearly extrapolated where C leaves [-1, 1].

    The smooth correction is first resampled to the output size; composition
    then happens once at full resolution (no image is resampled here).
    """
    height = out_height or map_hwc.shape[0]
    width = out_width or map_hwc.shape[1]
    extended, ex, ey = extend_map(map_hwc, pad)
    corr = resample_map(correction, height, width).astype(np.float64)
    corr[..., 0] /= (1.0 + ex)
    corr[..., 1] /= (1.0 + ey)
    return compose(extended, corr.astype(np.float32))


__all__ = ["CANVAS", "ControlGrid", "Inversion", "canvas_to_norm", "compose_extended", "extend_map", "field_at",
           "invert_residual", "norm_to_canvas"]
