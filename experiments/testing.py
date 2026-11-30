# experiments/testing.py
"""Synthetic geometry shared by the experiment tests.

Kept inside the package (not ``tests/``) because some environments, including
Colab, have an unrelated top-level ``tests`` package installed that shadows
this repository's ``tests`` folder for ``from tests... import`` statements.
"""

import numpy as np

from geometry.coordinates import identity_backward_map


def smooth_uvmap(height : int = 120, width : int = 90, seed : int = 0) -> np.ndarray :
    """A plausible UV map in [0, 1] with a gentle bend and a NaN border."""
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, height), np.linspace(0, 1, width), indexing="ij")
    u = 0.05 + 0.9 * xx + 0.03 * np.sin(3 * yy + rng.uniform(0, 1))
    v = 0.05 + 0.9 * yy + 0.04 * np.sin(2.5 * xx + rng.uniform(0, 1))
    uv = np.stack([u, v], axis=-1)
    uv[:3] = np.nan
    uv[:, -2:] = np.nan
    return uv


def smooth_map(height : int, width : int, seed : int = 1, amplitude : float = 0.05) -> np.ndarray :
    """A smooth normalized backward map close to the identity."""
    rng = np.random.default_rng(seed)
    base = identity_backward_map(width, height)
    yy, xx = np.meshgrid(np.linspace(-1, 1, height), np.linspace(-1, 1, width), indexing="ij")
    base[..., 0] += amplitude * np.sin(2 * yy + rng.uniform(0, 3))
    base[..., 1] += amplitude * np.cos(3 * xx + rng.uniform(0, 3))
    return base.astype(np.float32)
