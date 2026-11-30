# tests/test_experiments_modules.py
"""Unit tests for the E2-E6 helpers, statistics and the Drive release builder."""

import json
import subprocess
import zipfile

import numpy as np
import pytest

from experiments import iterative, jacobian, resampling, stats, texture_swap, uncertainty
from experiments.linescore import LineScorer
from experiments.release import build_release, verify_release
from geometry.coordinates import identity_backward_map
from tests.test_experiments_core import smooth_map, smooth_uvmap


def _levenshtein(a : str, b : str) -> int :
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1) :
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1) :
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def test_edit_distance_matches_reference(monkeypatch) :
    import builtins
    real_import = builtins.__import__

    def no_rapidfuzz(name, *args, **kwargs) :
        if (name.startswith("rapidfuzz")) :
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_rapidfuzz)
    rng = np.random.default_rng(0)
    for _ in range(40) :
        a = "".join(rng.choice(list("abc "), int(rng.integers(0, 12))))
        b = "".join(rng.choice(list("abcd"), int(rng.integers(0, 12))))
        assert resampling.edit_distance(a, b) == _levenshtein(a, b)
    assert resampling.cer("hello  world", "hello world") == 0.0
    assert resampling.cer("", "x") is None


def test_jacobian_identity_and_fold_detection() :
    ident = identity_backward_map(64, 64)
    stats_ok = jacobian.jacobian_stats(ident, analysis_size=None)
    assert stats_ok["foldover_fraction"] == 0 and abs(stats_ok["mean_logdet"]) < 1e-6
    folded = ident.copy()
    folded[20:30, :, 0] = folded[20:30, ::-1, 0]       # mirrored band = orientation flip
    assert jacobian.jacobian_stats(folded, analysis_size=None)["foldover_fraction"] > 0.05
    repaired, info = jacobian.repair_foldover(folded, max_iter=200, sigma=3.0)
    assert jacobian.jacobian_stats(repaired, analysis_size=None)["foldover_fraction"] < \
        jacobian.jacobian_stats(folded, analysis_size=None)["foldover_fraction"]
    assert info["iterations"] >= 1


def test_ground_truth_map_straightens_lines() :
    uv = smooth_uvmap(500, 400, seed=3)
    bm = jacobian.gt_backward_map(uv, 96, 96, stride=2)
    positions = np.array([150, 500, 850])
    _, summary = LineScorer(uv, positions=positions).score(bm)
    distorted = LineScorer(uv, positions=positions).score(identity_backward_map(96, 96))[1]
    assert summary["horizontal"] < 1.5 and summary["vertical"] < 1.5
    assert summary["horizontal"] + summary["vertical"] < distorted["horizontal"] + distorted["vertical"]


def test_sparsification_oracle_has_zero_ause() :
    errors = np.random.default_rng(1).random(200)
    perfect = stats.sparsification(errors, errors, np.linspace(0, 0.9, 10))
    assert perfect["ause"] == pytest.approx(0.0, abs=1e-12)
    reversed_ = stats.sparsification(errors, -errors, np.linspace(0, 0.9, 10))
    assert reversed_["ause"] > 0.1


def test_paired_summary_and_holm() :
    rng = np.random.default_rng(2)
    base = rng.random(50) + 2
    better = base - 0.3 + 0.05 * rng.standard_normal(50)
    out = stats.paired_summary(base, better, n_boot=2000)
    assert out["diff_mean"] < 0 and out["diff_mean_ci"][1] < 0 and out["candidate_better"] > 40
    adjusted = stats.holm({"a" : 0.01, "b" : 0.04, "c" : None, "d" : 0.03})
    assert adjusted["a"] == pytest.approx(0.03) and adjusted["c"] is None and adjusted["b"] >= adjusted["d"]


def test_cluster_bootstrap_spearman_reports_samples() :
    groups = np.repeat(np.arange(10), 20)
    x = np.random.default_rng(0).random(200)
    out = stats.cluster_bootstrap_spearman(groups, x, x + 0.01, n_boot=50)
    assert out["pooled_spearman"] > 0.99 and out["n_samples"] == 10


def test_dispersion_zero_for_identical_maps_and_per_line_layout() :
    m = smooth_map(40, 30)
    u = uncertainty.dispersion([m, m.copy()], (300, 400))
    assert np.allclose(u, 0)
    lines = uncertainty.per_line_uncertainty(u + 1.0)
    assert len(lines) == 50 and all(abs(l["u"] - 1.0) < 1e-6 for l in lines)


def test_occlusion_rectangle_area_and_determinism() :
    mask = np.zeros((200, 150), bool)
    mask[20:180, 10:140] = True
    rect = uncertainty.occlusion_rectangle(mask, 0.2, seed=5)
    assert rect == uncertainty.occlusion_rectangle(mask, 0.2, seed=5)
    x0, y0, x1, y1 = rect
    assert 0.12 < (x1 - x0) * (y1 - y0) / mask.sum() < 0.3


def test_compose_with_identity_is_noop_and_crop_lift_round_trip() :
    m = smooth_map(60, 40)
    assert np.allclose(iterative.compose(m, identity_backward_map(40, 60)), m, atol=1e-5)
    affine, crop_size = iterative.crop_affine(m, (400, 600), margin=0.0)
    crop_identity = identity_backward_map(*crop_size)
    lifted = iterative.lift_crop_map(crop_identity, affine, crop_size, (400, 600))
    # The lifted crop frame covers the predicted footprint.
    assert lifted[..., 0].min() <= m[..., 0].min() + 0.02 and lifted[..., 0].max() >= m[..., 0].max() - 0.02
    assert lifted[..., 1].min() <= m[..., 1].min() + 0.02 and lifted[..., 1].max() >= m[..., 1].max() - 0.02


def test_axis_aligned_footprint_gives_axis_aligned_crop() :
    yy, xx = np.meshgrid(np.linspace(-0.5, 0.6, 50), np.linspace(-0.4, 0.3, 40), indexing="ij")
    footprint = np.stack([xx, yy], axis=-1).astype(np.float32)
    affine, (w, h) = iterative.crop_affine(footprint, (201, 301), margin=0.0)
    assert abs(affine[0, 1]) < 1e-6 and abs(affine[1, 0]) < 1e-6
    assert h > w     # stays portrait like the footprint


def test_render_with_map_baseline_equals_shared_texture_protocol(tmp_path) :
    import cv2
    from evaluation.protocols.uvdoc import unwarp_texture_from_grid
    rng = np.random.default_rng(0)
    texture = (rng.random((70, 50, 3)) * 255).astype(np.uint8)
    path = tmp_path / "t.png"
    cv2.imwrite(str(path), cv2.cvtColor(texture, cv2.COLOR_RGB2BGR))
    bm = smooth_map(45, 31)
    assert np.array_equal(resampling.render_with_map(texture, bm, "bilinear"), unwarp_texture_from_grid(path, bm))
    for sampler in ("bicubic", "lanczos") :
        assert resampling.render_with_map(texture, bm, sampler).shape == texture.shape


def test_textures_and_synthesis_control() :
    rng = np.random.default_rng(0)
    flat = np.full((120, 90, 3), 235, np.uint8)
    flat[::6] = 20
    for name in texture_swap.TEXTURES :
        out = texture_swap.make_texture(name, flat)
        assert out.shape == flat.shape and out.dtype == np.uint8
    uv = smooth_uvmap(120, 90)
    warped, valid = texture_swap.warp_with_uv(flat, uv)
    photo = (np.where(valid[..., None], warped, 0.3) * 255).astype(np.uint8)
    warped_ref = (warped * 255).astype(np.uint8)
    control, info = texture_swap.synthesize(photo, uv, warped_ref, flat)
    assert info["mae_vs_photo_in_document"] < 2.0
    blank, _ = texture_swap.synthesize(photo, uv, warped_ref, texture_swap.make_texture("blank", flat))
    assert np.abs(blank.astype(int) - photo.astype(int)).mean() > 5


def _git(root, *args) :
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_release_zip_matches_commit_and_verifies(tmp_path) :
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg/a.py").write_bytes(b"x = 1\r\nprint(x)\n")     # CRLF must survive byte-for-byte
    (repo / "README.md").write_text("hello\n")
    (repo / "notebooks").mkdir()
    (repo / "notebooks/big.ipynb").write_text("{}")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "init")
    with pytest.raises(RuntimeError) :
        build_release(repo, tmp_path / "x.zip")             # no upstream: refuse by default
    info = build_release(repo, tmp_path / "code.zip", require_pushed=False)
    out = tmp_path / "out"
    with zipfile.ZipFile(info["zip"]) as zf :
        zf.extractall(out)
    assert (out / "pkg/a.py").read_bytes() == b"x = 1\r\nprint(x)\n"
    check = verify_release(out)
    assert check["ok"] and check["commit"] == info["commit"] and check["files"] == 2
    manifest = json.loads((out / "SOURCE_VERSION.json").read_text())
    assert not (out / "notebooks").exists() and list(manifest["excluded_files"]) == ["notebooks/big.ipynb"]
    (out / "pkg/a.py").write_text("changed")
    assert verify_release(out)["mismatched"] == ["pkg/a.py"]
    (repo / "README.md").write_text("dirty\n")
    with pytest.raises(RuntimeError) :
        build_release(repo, tmp_path / "y.zip", require_pushed=False)
