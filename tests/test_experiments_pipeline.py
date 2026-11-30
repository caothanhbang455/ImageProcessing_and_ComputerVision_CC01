# tests/test_experiments_pipeline.py
"""End-to-end E0-E6 on a synthetic three-sample benchmark with fake models (CPU only)."""

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from experiments import pipeline
from experiments.common import ExperimentRun, load_experiment_config
from experiments.predictors import Predictor
from tests.test_experiments_core import smooth_uvmap


SAMPLES = ("00000", "00001", "00002")


def _write_rgb(path : Path, rgb : np.ndarray) -> None :
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


@pytest.fixture
def bench_project(tmp_path) -> Path :
    import hdf5storage
    from experiments.texture_swap import warp_with_uv
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "configs/datasets.yaml", root / "configs/datasets.yaml")
    bench = root / "dataset/UVDoc/UVDoc_benchmark"
    rows = []
    for i, sid in enumerate(SAMPLES) :
        geom = f"09_{i:05d}_1_0_0"
        uv = smooth_uvmap(400, 300, seed=i)
        flat = np.full((400, 300, 3), 230, np.uint8)
        flat[10::14, 20:280] = 25
        warped, valid = warp_with_uv(flat, uv)
        warped_u8 = (warped * 255).astype(np.uint8)
        photo = np.where(valid[..., None], warped_u8, np.uint8(90))
        _write_rgb(bench / "img" / f"{sid}.png", photo)
        _write_rgb(bench / "warped_textures" / f"{sid}.png", warped_u8)
        _write_rgb(bench / "texture_sample" / f"{sid}.png", flat)
        (bench / "uvmap").mkdir(parents=True, exist_ok=True)
        hdf5storage.savemat(str(bench / "uvmap" / f"{geom}.mat"), {"uv" : uv})
        (bench / "metadata_sample").mkdir(parents=True, exist_ok=True)
        (bench / "metadata_sample" / f"{sid}.json").write_text(json.dumps({"geom_name" : geom}))
        rows.append({"dataset" : "UVDoc Benchmark", "sample_id" : sid, "geom_name" : geom,
                     "image_path" : f"dataset/UVDoc/UVDoc_benchmark/img/{sid}.png",
                     "grid2d_path" : f"dataset/UVDoc/UVDoc_benchmark/grid2d/{geom}.mat",
                     "grid3d_path" : f"dataset/UVDoc/UVDoc_benchmark/grid3d/{geom}.mat",
                     "metadata_path" : f"dataset/UVDoc/UVDoc_benchmark/metadata_sample/{sid}.json",
                     "texture_name" : "t.png", "background_name" : "b.png", "annotation_status" : "valid"})
    meta = root / "dataset/_metadata"
    meta.mkdir(parents=True)
    with (meta / "uvdoc_benchmark_manifest.csv").open("w", newline="", encoding="utf-8") as handle :
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root


def fake_predictor(model_id : str, shape : tuple[int, int]) -> Predictor :
    """Content-dependent smooth grid so transforms and inputs give different maps."""
    h, w = shape

    def predict(rgb : np.ndarray) :
        level = float(rgb.mean()) / 255.0
        yy, xx = np.meshgrid(np.linspace(-0.9, 0.9, h), np.linspace(-0.9, 0.9, w), indexing="ij")
        grid = np.stack([xx + 0.03 * np.sin(3 * yy + level), yy + 0.03 * np.cos(2 * xx - level)])
        return grid.astype(np.float32), {"forward_ms" : 0.1}

    return Predictor(model_id, predict, pipeline.read_rgb)


def small_config() -> dict :
    config = load_experiment_config()
    config["e2"]["bootstrap"] = 50
    config["e2"]["occlusion"]["fractions"] = [0.2]
    config["e3"]["analysis_size"] = 64
    config["e3"]["gt_map"] = {"size" : 48, "stride" : 4}
    config["e5"]["textures"] = ["original", "blank", "rotated_text"]
    return config


def test_full_pipeline_runs_and_resumes(bench_project, tmp_path, monkeypatch) :
    import experiments.resampling as resampling
    monkeypatch.setattr(resampling, "ocr_text", lambda image, lang="eng", psm=3 : "ab " * int(image.mean() // 20))
    config = small_config()
    ctx = pipeline.open_context(bench_project, tmp_path / "run", config)
    assert [r.sample_id for r in ctx.records] == list(SAMPLES)
    predictors = [fake_predictor("doctr_geotr_official", (32, 32)), fake_predictor("docgeonet_official", (28, 28)),
                  fake_predictor("uvdoc_official", (45, 31))]
    for predictor in predictors :
        counts = pipeline.predict_condition(ctx, predictor, "original", config["e1"]["transforms"])
        assert counts["predicted"] == 3 * 6
    assert pipeline.score_e1(ctx)["scored"] > 0
    first = len(ctx.run.read_rows("e1_samples"))
    assert pipeline.score_e1(ctx)["scored"] == 0 and len(ctx.run.read_rows("e1_samples")) == first   # resume
    variants = {r["variant"] for r in ctx.run.read_rows("e1_samples")}
    assert {"tta:identity", "tta:rot90", "ens:axis_rot90", "ens:tta6_mean", "dense:identity", "xmodel:mean"} <= variants
    assert pipeline.analyze_e1(ctx, n_boot=200)
    assert {r["model_id"] for r in pipeline.e0_overview(ctx)} >= {"doctr_geotr_official", "cross_model"}

    pipeline.run_e2(ctx)
    assert pipeline.analyze_e2(ctx)
    for predictor in predictors :
        pipeline.predict_condition(ctx, predictor, "occl20s0", ["identity"],
                                   image_fn=pipeline.occlusion_image_fn(ctx, 0.2, 0))
    pipeline.score_e2_occlusion(ctx)
    regions = ctx.run.read_rows("e2occ_regions")
    assert len(regions) == 3 and all(r["u_inside_occluded"] != "" for r in regions)

    pipeline.run_e3(ctx)
    gt_rows = [r for r in ctx.run.read_rows("e3_maps") if r["model_id"] == "ground_truth"]
    assert len(gt_rows) == 3 and all(float(r["line_mean"]) < 3 for r in gt_rows)

    pipeline.run_e4(ctx)
    cer_rows = ctx.run.read_rows("e4_cer")
    assert {r["status"] for r in cer_rows} == {"OK", "NOT_APPLICABLE"}
    assert any(r["model_id"] == "ground_truth" for r in cer_rows)

    pipeline.synthesize_e5(ctx)
    for predictor in predictors :
        for texture in config["e5"]["textures"] :
            pipeline.predict_condition(ctx, predictor, f"tex_{texture}", ["identity"],
                                       image_fn=pipeline.e5_image_fn(ctx, texture))
    pipeline.score_e5(ctx)
    assert any("blank vs control" == r["variant"] for r in pipeline.analyze_e5(ctx, n_boot=200))

    for predictor in predictors :
        pipeline.predict_e6(ctx, predictor)
    pipeline.score_e6(ctx)
    assert {r["variant"] for r in ctx.run.read_rows("e6_samples")} == {"compose_2pass", "aadd_crop"}
    assert pipeline.analyze_e6(ctx, n_boot=200)

    assert sum(pipeline.prepare_e0_textures(ctx).values()) == 9
    octave = pipeline.run_e0_octave(ctx)
    assert octave and octave[0]["status"] in ("UNAVAILABLE_DEPENDENCY", "OK", "FAILED")

    report = pipeline.write_report(ctx)
    assert report.is_file() and "E1" in report.read_text(encoding="utf-8")

    changed = small_config()
    changed["e1"]["transforms"] = ["identity"]
    with pytest.raises(RuntimeError) :
        ExperimentRun(tmp_path / "run", changed)


def test_stage4_regression_reader(bench_project, tmp_path) :
    ctx = pipeline.open_context(bench_project, tmp_path / "run2", small_config())
    pipeline.predict_condition(ctx, fake_predictor("doctr_geotr_official", (32, 32)), "original", ["identity"])
    pipeline.score_e1(ctx, models=["doctr_geotr_official"])
    rows = {r["sample_id"] : r for r in ctx.run.read_rows("e1_samples") if r["variant"] == "tta:identity"}
    csv_path = tmp_path / "comparison_per_sample.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle :
        writer = csv.writer(handle)
        writer.writerow(["metric", "horizontal_line_std_px", "vertical_line_std_px"])
        writer.writerow(["method", "doctr_geotr_official", "doctr_geotr_official"])
        writer.writerow(["sample_key", "", ""])
        for sid, row in rows.items() :
            writer.writerow([f"UVDoc_Benchmark_rendered_{sid}", row["horizontal"], row["vertical"]])
    out = pipeline.regression_vs_stage4(ctx, csv_path)
    assert out == [{"model_id" : "doctr_geotr_official", "n_values" : 6, "max_abs_diff" : 0.0, "status" : "PASS"}]
