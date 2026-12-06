"""AxisRefine (Stage 6): synthetic tests only, no datasets or weights."""

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from experiments.axisrefine.cues import Cue, extract_cues, render_r0
from experiments.axisrefine.energy import solve_axis, straightness
from experiments.axisrefine.frontend import FrontendCache, run_frontend
from experiments.axisrefine.gate import coverage, holdout_gains
from experiments.axisrefine.method import AxisRefineMethod, Variant
from experiments.axisrefine.warp import (ControlGrid, compose_extended, extend_map, field_at, invert_residual,
                                         norm_to_canvas)
from experiments.common import load_experiment_config
from experiments.predictors import Predictor
from experiments.testing import smooth_map
from geometry.coordinates import identity_backward_map
from models.interfaces import MethodResult


CONFIG_PATH = "configs/experiments/axisrefine.yaml"


@pytest.fixture(scope="module")
def config() :
    from experiments.common import REPO_ROOT
    return load_experiment_config(REPO_ROOT / CONFIG_PATH)


def _identity_predictor(model_id : str = "uvdoc_official") -> Predictor :
    """Always predicts the identity grid, which every flip leaves unchanged."""
    grid = np.moveaxis(identity_backward_map(31, 45), -1, 0).astype(np.float32)
    return Predictor(model_id, lambda image : (grid.copy(), {"forward_ms" : 0.0}), lambda path : None)


def _page(height : int = 600, width : int = 460, lines : int = 14, seed : int = 0) -> np.ndarray :
    """White page with left-aligned dark word bars and one vertical rule, on a dark background."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), 60, np.uint8)
    x0, y0, x1, y1 = 30, 30, width - 30, height - 30
    image[y0 : y1, x0 : x1] = 240
    for i in range(lines) :
        y = 70 + i * 34
        x = 60
        while (x < x1 - 120) :
            word = int(rng.integers(25, 60))
            image[y : y + 9, x : x + word] = 20
            x += word + 6
    image[60 : height - 60, width - 70 : width - 68] = 20
    return image


# --------------------------------------------------------------------------- S4 warp


def test_extend_map_keeps_interior_and_extrapolates_linearly() :
    base = identity_backward_map(40, 30)
    extended, ex, ey = extend_map(base, 0.1)
    px, py = (extended.shape[1] - 40) // 2, (extended.shape[0] - 30) // 2
    assert np.allclose(extended[py : py + 30, px : px + 40], base, atol=1e-6)
    expected = identity_backward_map(extended.shape[1], extended.shape[0])
    expected[..., 0] *= 1 + ex
    expected[..., 1] *= 1 + ey
    assert np.allclose(extended, expected, atol=1e-5)


def test_inversion_round_trip() :
    grid = ControlGrid.for_pad(12, 0.05)
    nodes = grid.nodes()
    yy, xx = np.meshgrid(nodes, nodes, indexing="ij")
    theta_x = 8 * np.sin(yy / 300)
    theta_y = 6 * np.cos(xx / 250)
    inversion = invert_residual(grid, theta_x, theta_y, 40, 30, iterations=20, tol_px=0.05)
    assert inversion.converged and inversion.max_error_px < 0.05
    c = norm_to_canvas(inversion.correction.reshape(-1, 2))
    forward = c + np.stack([field_at(grid, theta_x, c), field_at(grid, theta_y, c)], axis=1)
    target = norm_to_canvas(identity_backward_map(30, 40).reshape(-1, 2))
    assert np.abs(forward - target).max() < 0.05


def test_zero_residual_composes_to_the_same_map() :
    base = smooth_map(50, 40, seed=3)
    grid = ControlGrid.for_pad(8, 0.05)
    inversion = invert_residual(grid, np.zeros((8, 8)), np.zeros((8, 8)), 20, 16)
    composed = compose_extended(base, inversion.correction, 0.05)
    assert np.abs(composed - base).max() < 1e-4


# --------------------------------------------------------------------------- S3 energy


def _bent_lines(levels, bend, axis : str = "h") -> list[Cue] :
    """Cues whose points satisfy coord + f*(other) = level for a known residual f*."""
    other = np.linspace(80, 920, 40)
    cues = []
    for level in levels :
        coord = level - bend(other)
        points = np.stack([other, coord], axis=1) if axis == "h" else np.stack([coord, other], axis=1)
        cues.append(Cue(axis, "text", points))
    return cues


def test_solver_straightens_consistent_cues() :
    grid = ControlGrid.for_pad(16, 0.05)
    bend = lambda x : 6 * np.sin(2 * np.pi * x / 1000)
    cues = _bent_lines(np.linspace(100, 900, 12), bend)
    before = straightness(cues, "h", grid, None)
    solution = solve_axis(cues, "h", grid, bend=1.0, prior=0.01)
    after = straightness(cues, "h", grid, solution.theta)
    assert after < 0.3 * before
    assert all(solution.kept)


def test_solver_without_cues_is_identity_and_does_not_collapse() :
    grid = ControlGrid.for_pad(8, 0.05)
    assert np.all(solve_axis([], "v", grid).theta == 0)
    # Already straight lines at distinct levels: nothing to correct, and the lines must not merge.
    cues = _bent_lines([200, 500, 800], lambda x : 0 * x)
    solution = solve_axis(cues, "h", grid)
    assert np.abs(solution.theta).max() < 1e-3


def test_solver_rejects_an_inconsistent_cue() :
    grid = ControlGrid.for_pad(16, 0.05)
    cues = _bent_lines(np.linspace(100, 900, 10), lambda x : 0 * x)
    wild = np.stack([np.linspace(300, 700, 30), 500 + 40 * np.sin(np.linspace(0, 6 * np.pi, 30))], axis=1)
    cues.append(Cue("h", "text", wild))
    solution = solve_axis(cues, "h", grid, irls_iterations=5)
    assert solution.kept[-1] is False
    assert np.abs(solution.theta).max() < 2.0


def test_vertical_axis_uses_x() :
    grid = ControlGrid.for_pad(16, 0.05)
    cues = _bent_lines(np.linspace(150, 850, 8), lambda y : 5 * np.cos(2 * np.pi * y / 1000), axis="v")
    solution = solve_axis(cues, "v", grid, prior=0.01)
    assert straightness(cues, "v", grid, solution.theta) < 0.3 * straightness(cues, "v", grid, None)


# --------------------------------------------------------------------------- S5 gate


def test_gate_coverage_and_holdout() :
    grid = ControlGrid.for_pad(16, 0.05)
    good = _bent_lines(np.linspace(100, 900, 10), lambda x : 6 * np.sin(2 * np.pi * x / 1000))
    ok, info = coverage(good, "h", 3, 0.3)
    assert ok and info["n_free"] == 10
    solve = lambda cues, axis : solve_axis(cues, axis, grid, prior=0.01)
    gains = holdout_gains(good, "h", grid, solve)
    assert gains is not None and min(gains) > 0.3
    rng = np.random.default_rng(0)
    noise = [Cue("h", "text", np.stack([np.linspace(100, 900, 30), level + rng.normal(0, 4, 30)], axis=1))
             for level in np.linspace(100, 900, 10)]
    gains = holdout_gains(noise, "h", grid, solve)
    assert gains is not None and min(gains) < 0.1
    assert not coverage(good[:2], "h", 3, 0.3)[0]
    assert holdout_gains(good[:1], "h", grid, solve) is None


# --------------------------------------------------------------------------- S2 cues


def test_cues_on_a_synthetic_page() :
    image = _page()
    rendered = render_r0(image, identity_backward_map(image.shape[1], image.shape[0]), pad=0.05, long_side=600)
    from experiments.common import REPO_ROOT
    cfg = load_experiment_config(REPO_ROOT / CONFIG_PATH)["cues"]
    cues, stats = extract_cues(rendered, cfg)
    text = [c for c in cues if c.kind == "text"]
    assert len(text) >= 10
    assert all(np.std(c.points[:, 1]) < 3 for c in text)
    left = [c for c in cues if c.kind == "margin_left"]
    assert left and abs(left[0].position - norm_to_canvas(-1 + 2 * 60 / 459)) < 15
    assert any(c.kind == "segment" and c.axis == "v" for c in cues)
    kinds = {c.kind for c in cues}
    assert {"boundary_top", "boundary_bottom", "boundary_left", "boundary_right"} <= kinds
    assert stats["n_h"] >= 10 and stats["n_v"] >= 2


def test_blank_page_gives_no_text_cues() :
    image = np.full((300, 240, 3), 235, np.uint8)
    rendered = render_r0(image, identity_backward_map(240, 300), long_side=400)
    from experiments.common import REPO_ROOT
    cues, _ = extract_cues(rendered, load_experiment_config(REPO_ROOT / CONFIG_PATH)["cues"])
    assert not [c for c in cues if c.kind in ("text", "margin_left", "margin_right")]


# --------------------------------------------------------------------------- S0/S1 and the method


def test_frontend_crop_lifts_to_the_crop_rectangle(tmp_path) :
    image = _page(200, 160)
    cache = FrontendCache(tmp_path / "cache")
    front = run_frontend(_identity_predictor(), image, crop=True, margin=0.05, cache=cache)
    assert front.b_ens.shape[-1] == 2 and front.uncertainty is not None
    assert float(front.uncertainty.max()) < 1e-3          # identical members: no disagreement
    # Identity footprint covers the whole image; with a 5 % margin the crop extends past it.
    assert front.b_ens[..., 0].min() < -1 and front.b_ens[..., 0].max() > 1
    assert cache.misses == 5
    again = run_frontend(_identity_predictor(), image, crop=True, margin=0.05, cache=cache)
    assert cache.misses == 5 and np.allclose(again.b_ens, front.b_ens)


@pytest.mark.parametrize("name", ["A0", "A3", "A8", "A9"])
def test_method_returns_a_valid_result(config, name) :
    image = _page(240, 190)
    method = AxisRefineMethod(_identity_predictor(), config, Variant.from_config(name, config))
    result = method(image)
    assert isinstance(result, MethodResult) and result.status == "OK"
    assert result.backward_map.shape == (*image.shape[:2], 2)
    assert result.map_space == "normalized_minus1_plus1"
    assert np.isfinite(result.backward_map).all() and result.image.dtype == np.uint8
    json.dumps(result.metadata, allow_nan=False)
    assert result.metadata["variant"] == name


def test_method_refines_a_bent_page(config) :
    """A predictor that leaves a known smooth bend: the refined map should straighten text cues."""
    flat = _page(480, 380, lines=11)
    height, width = flat.shape[:2]
    bend = identity_backward_map(width, height)
    bend[..., 1] += 0.025 * np.sin(np.linspace(0, np.pi, width))[None, :]
    warped = cv2.remap(flat, ((bend[..., 0] + 1) * (width - 1) / 2).astype(np.float32),
                       ((bend[..., 1] + 1) * (height - 1) / 2).astype(np.float32), cv2.INTER_LINEAR)
    # The "network" predicts the identity, so the residual bend is all that AxisRefine sees.
    cfg = json.loads(json.dumps(config))
    cfg["gate"]["min_gain"] = 0.0
    method = AxisRefineMethod(_identity_predictor(), cfg, Variant("t", False, ("identity",), ("h",), False, True))
    result = method(warped)
    assert result.metadata["axis_h"]["accepted"], result.metadata
    record = result.metadata["axis_h"]
    assert record["straightness_after_px"] < 0.5 * record["straightness_before_px"]
    # Refined maps stay inside the source image (zero padding would read black for the UVDoc line metric).
    assert "clamped_fraction" in result.metadata and np.abs(result.backward_map).max() <= 1.0


def test_network_failure_is_reported() :
    broken = Predictor("uvdoc_official", lambda image : (_ for _ in ()).throw(RuntimeError("boom")), lambda p : None)
    from experiments.common import REPO_ROOT
    cfg = load_experiment_config(REPO_ROOT / CONFIG_PATH)
    result = AxisRefineMethod(broken, cfg, Variant.from_config("A0", cfg))(_page(100, 80))
    assert result.status == "FAILED" and "boom" in result.failure_reason


# --------------------------------------------------------------------------- integration with the shared runner


def test_run_variants_writes_shared_inference_runs(small_project, tmp_path, config) :
    from PIL import Image
    from data.manifests import load_records
    from experiments.axisrefine.run import run_variants
    records = load_records("uvdoc_benchmark", small_project)
    target = small_project / records[0].input_path
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_page(200, 160)).save(target)
    summaries = run_variants(records, _identity_predictor(), config, ["A0", "A8"], small_project,
                             tmp_path / "runs", tmp_path / "cache", stamp="test")
    assert [s["success"] for s in summaries] == [1, 1]
    for summary in summaries :
        run = Path(summary["run_dir"])
        rows = list(csv.DictReader((run / "samples.csv").open(encoding="utf-8")))
        assert rows[0]["status"] == "OK" and rows[0]["dense_artifact"]
        with np.load(run / rows[0]["dense_artifact"]) as data :
            assert str(data["map_space"].item()) == "normalized_minus1_plus1"
    # A8 reused the cached identity pass of A0: 1 (A0) + 4 crop passes (A8) network calls in total.
    assert summaries[-1]["cache_misses"] == 5


def test_analyze_pairs_samples_and_adjusts(tmp_path) :
    from experiments.axisrefine.analyze import compare, read_metrics
    rng = np.random.default_rng(0)
    base = rng.uniform(2, 4, 30)
    for name, values in (("A0", base), ("A8", base - 0.4 + rng.normal(0, 0.05, 30))) :
        folder = tmp_path / name / "metrics"
        folder.mkdir(parents=True)
        with (folder / "per_sample.csv").open("w", newline="", encoding="utf-8") as handle :
            writer = csv.DictWriter(handle, fieldnames=["sample_key", "metric_name", "value", "status"])
            writer.writeheader()
            for i, v in enumerate(values) :
                for metric in ("horizontal_line_std_px", "vertical_line_std_px") :
                    writer.writerow({"sample_key" : f"s{i}", "metric_name" : metric, "value" : v, "status" : "OK"})
    tables = {name : read_metrics(tmp_path / name) for name in ("A0", "A8")}
    rows = compare(tables, [["A8", "A0"]], n_boot=500)
    vertical = next(r for r in rows if r["metric"] == "vertical_line_std_px")
    assert vertical["diff_mean"] < -0.3 and vertical["candidate_better"] == 30 and vertical["harm_rate"] == 0
    assert vertical["wilcoxon_p_holm"] is not None and vertical["wilcoxon_p_holm"] < 0.001
    assert {r["metric"] for r in rows} >= {"mean_line_std_px"}
