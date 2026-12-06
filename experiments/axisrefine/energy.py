# experiments/axisrefine/energy.py
"""S3: per-axis residual solve by weighted linear least squares with IRLS.

For the y axis (horizontal cues) the energy is

    sum_l sum_k w_lk (p_lk.y + f_y(p_lk) - y_l)^2           straight horizontal cues, free levels y_l
  + gamma sum_b w_b (p_b.y + f_y(p_b) - target_b)^2          page boundary -> frame edge
  + lambda theta_y^T L theta_y                               thin-plate bending on the control grid
  + sum_j mu_j theta_yj^2                                    prior: stay close to the network

and symmetrically for the x axis with vertical cues. Each term is divided by
its number of rows so the weights do not depend on how many cues were found.
f is linear in the control values theta, so every step is a linear
solve. A correction larger than f_max stiffens the prior until it fits.
Huber reweighting and whole-cue rejection remove curved content that
was mistaken for a straight line.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import linalg, sparse

from .cues import Cue
from .warp import ControlGrid, field_at


FIELD_OF_AXIS = {"h" : 1, "v" : 0}   # horizontal cues constrain f_y, vertical cues f_x


def basis_matrix(grid : ControlGrid, points : np.ndarray) -> sparse.csr_matrix :
    """N x n^2 bilinear weights; row-major node index j = row * n + col (row = y)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = grid.n
    fx, fy = grid.fractional(points[:, 0]), grid.fractional(points[:, 1])
    x0 = np.minimum(np.floor(fx).astype(int), n - 2)
    y0 = np.minimum(np.floor(fy).astype(int), n - 2)
    tx, ty = fx - x0, fy - y0
    rows = np.repeat(np.arange(len(points)), 4)
    cols = np.stack([y0 * n + x0, y0 * n + x0 + 1, (y0 + 1) * n + x0, (y0 + 1) * n + x0 + 1], axis=1).ravel()
    vals = np.stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], axis=1).ravel()
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(points), n * n))


def bending_operator(n : int) -> sparse.csr_matrix :
    """Rows of D_xx, sqrt(2) D_xy and D_yy (index units) for the thin-plate energy."""
    index = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [], [], []
    r = 0
    for i in range(n) :
        for j in range(1, n - 1) :
            rows += [r, r, r]
            cols += [index[i, j - 1], index[i, j], index[i, j + 1]]
            vals += [1.0, -2.0, 1.0]
            r += 1
    for i in range(1, n - 1) :
        for j in range(n) :
            rows += [r, r, r]
            cols += [index[i - 1, j], index[i, j], index[i + 1, j]]
            vals += [1.0, -2.0, 1.0]
            r += 1
    s = np.sqrt(2.0)
    for i in range(n - 1) :
        for j in range(n - 1) :
            rows += [r, r, r, r]
            cols += [index[i, j], index[i, j + 1], index[i + 1, j], index[i + 1, j + 1]]
            vals += [s, -s, -s, s]
            r += 1
    return sparse.csr_matrix((vals, (rows, cols)), shape=(r, n * n))


_BENDING_CACHE : dict[int, sparse.csr_matrix] = {}


def _bending(n : int) -> sparse.csr_matrix :
    if (n not in _BENDING_CACHE) :
        _BENDING_CACHE[n] = bending_operator(n)
    return _BENDING_CACHE[n]


@dataclass
class AxisSolution :
    axis : str
    theta : np.ndarray                         # n x n control values, canvas px
    levels : dict[int, float] = field(default_factory=dict)
    kept : list[bool] = field(default_factory=list)
    iterations : int = 0
    rms_before_px : float | None = None
    rms_after_px : float | None = None

    @property
    def n_kept(self) -> int :
        return int(sum(self.kept))


def _coordinate(points : np.ndarray, axis : str) -> np.ndarray :
    return np.asarray(points, dtype=np.float64)[:, FIELD_OF_AXIS[axis]]


def straightness(cues : list[Cue], axis : str, grid : ControlGrid, theta : np.ndarray | None) -> float | None :
    """Weighted mean per-cue standard deviation (canvas px) of the corrected coordinate.

    Only free-level cues count (a boundary has no "straightness", it has a
    target). theta=None measures the uncorrected cues.
    """
    values, weights = [], []
    for cue in cues :
        if (cue.axis != axis or cue.target is not None or len(cue.points) < 2) :
            continue
        coord = _coordinate(cue.points, axis)
        if (theta is not None) :
            coord = coord + field_at(grid, theta, cue.points)
        values.append(float(np.std(coord)))
        weights.append(cue.weight)
    if (not values) :
        return None
    return float(np.average(values, weights=weights))


def solve_axis(cues : list[Cue], axis : str, grid : ControlGrid, bend : float = 10.0, prior : float = 0.001,
               boundary : float = 1.0, prior_weights : np.ndarray | None = None, huber_px : float = 1.5,
               reject_factor : float = 3.0, irls_iterations : int = 5, max_shift_px : float = 30.0) -> AxisSolution :
    """Solve one axis. ``prior_weights`` (n x n) multiplies mu per node (confidence from U).

    The cue design matrix is built once; IRLS only rescales its rows, and each
    iteration solves the (small, sparse) normal equations directly.
    """
    if (axis not in FIELD_OF_AXIS) :
        raise ValueError(f"axis must be 'h' or 'v', got {axis!r}")
    cues = [c for c in cues if c.axis == axis and len(c.points) >= (1 if c.target is not None else 2)]
    n = grid.n
    n2 = n * n
    if (not cues) :
        return AxisSolution(axis, np.zeros((n, n)), kept=[])
    free = [i for i, c in enumerate(cues) if c.target is None]
    level_index = {i : k for k, i in enumerate(free)}
    n_levels = len(free)
    n_unknowns = n2 + n_levels

    # Data rows: one per cue point. Free cue: phi.theta - level = -coord. Boundary: phi.theta = target - coord.
    sizes = np.array([len(c.points) for c in cues])
    owner = np.repeat(np.arange(len(cues)), sizes)
    points = np.concatenate([c.points for c in cues]).astype(np.float64)
    coord = _coordinate(points, axis)
    is_free = np.array([cues[i].target is None for i in owner])
    phi = basis_matrix(grid, points)
    free_rows = np.nonzero(is_free)[0]
    levels = sparse.csr_matrix((-np.ones(len(free_rows)), (free_rows, [level_index[i] for i in owner[free_rows]])),
                               shape=(len(points), n_levels))
    design = sparse.hstack([phi, levels]).tocsr()
    targets = np.array([cues[i].target if cues[i].target is not None else 0.0 for i in owner])
    rhs = np.where(is_free, -coord, targets - coord)
    cue_weight = np.array([cues[i].weight for i in owner])
    term_weight = np.where(is_free, 1.0, boundary)

    # Fixed rows: bending, prior, and (without boundary anchors) no global shift / scale change.
    bend_rows = _bending(n)
    fixed = [sparse.hstack([bend_rows, sparse.csr_matrix((bend_rows.shape[0], n_levels))]) *
             np.sqrt(bend / bend_rows.shape[0])]
    mu = prior * (np.ones(n2) if prior_weights is None else np.asarray(prior_weights, dtype=np.float64).ravel())
    fixed.append(sparse.hstack([sparse.diags(np.sqrt(np.maximum(mu, 0) / n2)), sparse.csr_matrix((n2, n_levels))]))
    if (is_free.all()) :
        nodes = np.arange(n2).reshape(n, n)
        mean_row = np.zeros(n_unknowns)
        mean_row[:n2] = 1.0 / n2
        slope_row = np.zeros(n_unknowns)
        first, last = (nodes[:, 0], nodes[:, -1]) if axis == "v" else (nodes[0], nodes[-1])
        slope_row[last] += 1.0 / n
        slope_row[first] -= 1.0 / n
        fixed.append(sparse.csr_matrix(np.stack([mean_row, slope_row])))
    fixed_matrix = sparse.vstack(fixed).tocsr()
    fixed_normal = (fixed_matrix.T @ fixed_matrix).toarray() + np.eye(n_unknowns) * 1e-9
    prior_normal = np.zeros((n_unknowns, n_unknowns))
    prior_normal[np.arange(n2), np.arange(n2)] = np.maximum(mu, 0) / n2

    before = straightness(cues, axis, grid, None)
    irls = np.ones(len(points))
    kept = np.ones(len(cues), bool)
    z = np.zeros(n_unknowns)
    iterations = 0
    for iterations in range(1, max(1, irls_iterations) + 1) :
        active = kept[owner]
        counts = np.where(is_free, max(int((active & is_free).sum()), 1), max(int((active & ~is_free).sum()), 1))
        scale2 = np.where(active, cue_weight * term_weight * irls / counts, 0.0)
        weighted = design.multiply(scale2[:, None]).tocsr()
        data_normal = (design.T @ weighted).toarray()
        data_rhs = weighted.T @ rhs
        # Dense solve: ~1.1k unknowns, and the level columns make the sparse factorization fill in anyway.
        z = linalg.solve(data_normal + fixed_normal, data_rhs, assume_a="pos")
        boost = 1.0
        while (np.abs(z[:n2]).max() > max_shift_px and boost < 4.0 ** 6) :
            # Too large a correction: stiffen the prior until the field fits the f_max box.
            boost *= 4.0
            z = linalg.solve(data_normal + fixed_normal + (boost - 1.0) * prior_normal, data_rhs, assume_a="pos")
        z[:n2] = np.clip(z[:n2], -max_shift_px, max_shift_px)
        residual = design @ z - rhs
        medians = np.array([float(np.median(np.abs(residual[owner == i]))) for i in range(len(cues))])
        typical = float(np.median(medians[kept])) if kept.any() else 0.0
        if (iterations > 1) :
            kept &= medians <= max(reject_factor * huber_px, 3.0 * typical)
        irls = np.minimum(1.0, huber_px / np.maximum(np.abs(residual), 1e-12))
    theta = z[:n2].reshape(n, n)
    level_values = {i : float(z[n2 + k]) for i, k in level_index.items()}
    kept_cues = [c for c, k in zip(cues, kept) if k]
    return AxisSolution(axis, theta, level_values, [bool(k) for k in kept], iterations, before,
                        straightness(kept_cues, axis, grid, theta))


__all__ = ["AxisSolution", "basis_matrix", "bending_operator", "solve_axis", "straightness"]
