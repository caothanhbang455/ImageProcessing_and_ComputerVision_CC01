# tests/test_experiments_core.py
"""Exactness of the experiment building blocks against the shared code."""

import numpy as np
import pytest
import torch

from evaluation.protocols import uvdoc
from experiments.linescore import LineScorer
from experiments.maps import MapStore, NativeMap, dense_from_native, metric_map, resample_map
from experiments.transforms import TRANSFORMS, apply_image, canonicalize_grid, canonicalize_map, transformed_size
from geometry.coordinates import identity_backward_map
from geometry.sampling import sample_backward
from models.deep.doctr_family import warp_upstream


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
    rng = np.random.default_rng(seed)
    base = identity_backward_map(width, height)
    yy, xx = np.meshgrid(np.linspace(-1, 1, height), np.linspace(-1, 1, width), indexing="ij")
    base[..., 0] += amplitude * np.sin(2 * yy + rng.uniform(0, 3))
    base[..., 1] += amplitude * np.cos(3 * xx + rng.uniform(0, 3))
    return base.astype(np.float32)


def test_dense_from_native_equals_shared_doctr_postprocessing() :
    grid = np.moveaxis(smooth_map(32, 32, seed=3), -1, 0)
    source = np.random.default_rng(0).random((57, 41, 3))
    _, shared = warp_upstream(source, torch.from_numpy(grid)[None], 3)
    ours = dense_from_native(grid, (41, 57), "doctr_family")
    assert ours.shape == (57, 41, 2) and np.array_equal(ours, shared)


def test_dense_from_native_uvdoc_matches_official_upsample() :
    from geometry.grids import upsample_coarse_grid
    grid = np.moveaxis(smooth_map(45, 31, seed=4), -1, 0)
    expected = upsample_coarse_grid(torch.from_numpy(grid)[None], 70, 50)[0].permute(1, 2, 0).numpy()
    assert np.array_equal(dense_from_native(grid, (50, 70), "uvdoc_grid"), expected)


def test_metric_map_uses_coarse_grid_for_uvdoc_and_dense_for_doctr() :
    coarse = NativeMap("uvdoc_official", "identity", "original", "00000",
                       np.moveaxis(smooth_map(45, 31), -1, 0), (50, 70), {})
    assert metric_map(coarse).shape == (45, 31, 2)
    dense = NativeMap("doctr_geotr_official", "identity", "original", "00000",
                      np.moveaxis(smooth_map(16, 16), -1, 0), (50, 70), {})
    assert metric_map(dense).shape == (70, 50, 2)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_identity_model_is_recovered_under_every_transform(name) :
    """A 'model' that returns the identity map of whatever it sees maps back to the identity."""
    height, width = 23, 17
    w_t, h_t = transformed_size((width, height), name)
    predicted = identity_backward_map(w_t, h_t)
    recovered = canonicalize_map(predicted, name)
    assert recovered.shape == (height, width, 2)
    assert np.allclose(recovered, identity_backward_map(width, height), atol=1e-6)


def _bbox_model(image : np.ndarray, out_h : int = 40, out_w : int = 30) -> np.ndarray :
    """Equivariant toy model: map the output frame onto the bright rectangle's bounding box."""
    mask = image[..., 0] > 0.5
    rows, cols = np.where(mask)
    h, w = mask.shape
    x0, x1 = 2 * cols.min() / (w - 1) - 1, 2 * cols.max() / (w - 1) - 1
    y0, y1 = 2 * rows.min() / (h - 1) - 1, 2 * rows.max() / (h - 1) - 1
    yy, xx = np.meshgrid(np.linspace(y0, y1, out_h), np.linspace(x0, x1, out_w), indexing="ij")
    return np.stack([xx, yy], axis=-1).astype(np.float32)


@pytest.mark.parametrize("name", TRANSFORMS)
def test_equivariant_model_gives_the_same_canonical_map(name) :
    image = np.zeros((50, 36, 3), np.float32)
    image[7:41, 5:29] = 1.0
    reference = _bbox_model(image)
    transformed = apply_image(image, name)
    out_h, out_w = (30, 40) if name in ("rot90", "rot270") else (40, 30)
    recovered = canonicalize_map(_bbox_model(transformed, out_h, out_w), name)
    assert np.allclose(recovered, reference, atol=1e-6)
    # And sampling the original image with it reproduces the identity result.
    assert np.allclose(sample_backward(image, recovered, "normalized_minus1_plus1"),
                       sample_backward(image, reference, "normalized_minus1_plus1"), atol=1e-6)


def test_canonicalize_grid_round_trip_for_rot90_pair() :
    grid = np.moveaxis(smooth_map(45, 31), -1, 0)
    # rot90 then rot270 of the *values* frame must cancel when composed as maps.
    once = canonicalize_grid(grid, "rot90")
    assert once.shape == (2, 31, 45)
    back = canonicalize_grid(once, "rot270")
    assert np.allclose(back, grid, atol=1e-7)


def test_batched_line_scorer_is_bitwise_equal_to_shared_metric(tmp_path) :
    uv = smooth_uvmap()
    positions = np.array([50, 230, 500, 770, 950])
    scorer = LineScorer(uv, cache_path=tmp_path / "s.npz", positions=positions, chunk_size=3)
    for bm in (smooth_map(45, 31, seed=2), smooth_map(80, 60, seed=5, amplitude=0.12)) :
        ours, our_summary = scorer.score(bm)
        shared, shared_summary = uvdoc.compute_sample_lines(uv, bm, device="cpu", positions=positions)
        assert [r["value"] for r in ours] == [r["value"] for r in shared]
        assert our_summary == shared_summary
    cached = LineScorer(None, cache_path=tmp_path / "s.npz", positions=positions)
    assert np.array_equal(cached.stripes, scorer.stripes)


def test_resample_map_keeps_identity() :
    ident = identity_backward_map(31, 45)
    assert np.allclose(resample_map(ident, 90, 62), identity_backward_map(62, 90), atol=1e-6)


def test_map_store_round_trip_and_key_check(tmp_path) :
    store = MapStore(tmp_path)
    native = NativeMap("docgeonet_official", "rot90", "original", "00010",
                       np.zeros((2, 8, 8), np.float32), (40, 60), {"forward_ms" : 1.5})
    store.save(native)
    loaded = store.load("original", "docgeonet_official", "rot90", "00010")
    assert loaded.source_size == (40, 60) and loaded.info["forward_ms"] == 1.5
    with pytest.raises(ValueError) :
        store.path("../x", "docgeonet_official", "rot90", "00010")
