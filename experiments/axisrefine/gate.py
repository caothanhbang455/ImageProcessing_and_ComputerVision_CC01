# experiments/axisrefine/gate.py
"""S5: per-axis acceptance without ground truth.

An axis is refined only if (1) enough cues cover enough of the page, (2) a
two-fold held-out check shows that a field fitted on half of the free cues
straightens the other half, in both directions, and (3) the final map stays
geometrically sane (no new foldover, bounded extra anisotropy, the inversion
converged). Boundary cues are always used for fitting but never for scoring:
they have a target, not a straightness. An axis with fewer than two free cues
cannot be validated and is rejected.
"""

from typing import Callable

import numpy as np

from ..jacobian import jacobian_stats
from .cues import Cue
from .energy import AxisSolution, straightness
from .warp import CANVAS, ControlGrid


def coverage(cues : list[Cue], axis : str, min_cues : int, min_cover : float) -> tuple[bool, dict] :
    mine = [c for c in cues if c.axis == axis]
    positions = [c.target if c.target is not None else c.position for c in mine]
    cover = (max(positions) - min(positions)) / (CANVAS - 1) if len(positions) > 1 else 0.0
    info = {"n_cues" : len(mine), "n_free" : sum(1 for c in mine if c.target is None), "cover" : round(float(cover), 4)}
    return (len(mine) >= min_cues and cover >= min_cover), info


def holdout_gains(cues : list[Cue], axis : str, grid : ControlGrid,
                  solve : Callable[[list[Cue], str], AxisSolution]) -> tuple[float, float] | None :
    """Gains 1 - S_after / S_before on each held-out half (free cues alternated by position)."""
    free = sorted([c for c in cues if c.axis == axis and c.target is None], key=lambda c : c.position)
    anchors = [c for c in cues if c.axis == axis and c.target is not None]
    folds = (free[0::2], free[1::2])
    if (not folds[0] or not folds[1]) :
        return None
    gains = []
    for test, train in ((folds[0], folds[1]), (folds[1], folds[0])) :
        solution = solve(train + anchors, axis)
        before = straightness(test, axis, grid, None)
        after = straightness(test, axis, grid, solution.theta)
        if (before is None or after is None) :
            return None
        gains.append(0.0 if before < 1e-6 else 1.0 - after / before)
    return float(gains[0]), float(gains[1])


def geometry_check(baseline_map : np.ndarray, refined_map : np.ndarray, max_anisotropy_increase : float,
                   analysis_size : int = 256) -> tuple[bool, dict] :
    before = jacobian_stats(baseline_map, analysis_size)
    after = jacobian_stats(refined_map, analysis_size)
    ok = (after["foldover_fraction"] <= before["foldover_fraction"] + 1e-4 and
          after["anisotropy_p95"] <= before["anisotropy_p95"] * (1 + max_anisotropy_increase))
    info = {"foldover_before" : before["foldover_fraction"], "foldover_after" : after["foldover_fraction"],
            "anisotropy_p95_before" : before["anisotropy_p95"], "anisotropy_p95_after" : after["anisotropy_p95"]}
    return bool(ok), info


__all__ = ["coverage", "geometry_check", "holdout_gains"]
