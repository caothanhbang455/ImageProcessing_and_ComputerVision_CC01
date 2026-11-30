# tests/test_doctr_family.py
"""DocTr/DocGeoNet adapter checks that need no CUDA, weights, or real datasets."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from data.manifests import load_records
from evaluation.runner import evaluate_inference_run
from models.deep.doctr_family import (MODEL_IDS, LoadedBaseline, SegmentedBackwardMapNet,
                                      import_upstream_modules, load_baseline_config, load_baseline_model,
                                      load_prefixed_state, predict_baseline_from_rgb,
                                      preprocess_upstream_rgb, verify_baseline_source, verify_checkpoints)
from scripts.run_baseline import run_baseline_records
from scripts.verify_baseline_reference import compare_images


SOURCE_ROOT = Path(__file__).resolve().parents[1]


class FakeU2NETP(torch.nn.Module) :
    """Seven sigmoid-like outputs; the fused map keeps the left 3/4 of the page."""

    def forward(self, x) :
        mask = torch.zeros_like(x[:, :1])
        mask[..., : x.shape[-1] * 3 // 4] = 0.9
        return tuple(mask for _ in range(7))


class FakeRectifier(torch.nn.Module) :
    """Pixel-coordinate backward map with a small sinusoidal warp, like GeoTr's output units."""

    def __init__(self, tuple_output : bool = False) :
        super().__init__()
        self.tuple_output = tuple_output
        self.seen = None

    def forward(self, x) :
        self.seen = x.detach().clone()
        _, _, h, w = x.shape
        yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32),
                                indexing="ij")
        bm = torch.stack([xx + 3 * torch.sin(yy / 17), yy + 2 * torch.cos(xx / 23)])[None]
        return (None, None, bm) if self.tuple_output else bm


def fake_loaded(model_id : str = "doctr_geotr_official", tmp_path : Path = Path(".")) -> LoadedBaseline :
    cfg = load_baseline_config(model_id)
    inference = cfg["inference"]
    net = SegmentedBackwardMapNet(FakeU2NETP(), FakeRectifier(cfg["architecture"]["output_index"] is not None),
                                  cfg["architecture"]["output_index"], inference["bm_scale"],
                                  inference["bm_margin"], inference["mask_threshold"]).eval()
    return LoadedBaseline(model_id, net, torch.device("cpu"), cfg, tmp_path, cfg["source"]["commit"],
                          {"inference.py" : "synthetic"}, {"segmentation" : tmp_path / "seg.pth",
                                                            "rectification" : tmp_path / "rec.pth"},
                          {"segmentation" : "a" * 64, "rectification" : "b" * 64}, False)


def upstream_transcription(loaded : LoadedBaseline, rgb : np.ndarray) -> np.ndarray :
    """Line-by-line transcription of the authors' rec() loop, run on CPU."""
    inference = loaded.config["inference"]
    im_ori = rgb / 255.
    h, w, _ = im_ori.shape
    im = cv2.resize(im_ori, (inference["input_width"], inference["input_height"]))
    im = im.transpose(2, 0, 1)
    im = torch.from_numpy(im).float().unsqueeze(0)
    with torch.no_grad() :
        bm, _ = loaded.model(im)
        bm = bm.cpu()
        bm0 = cv2.resize(bm[0, 0].numpy(), (w, h))
        bm1 = cv2.resize(bm[0, 1].numpy(), (w, h))
        bm0 = cv2.blur(bm0, (3, 3))
        bm1 = cv2.blur(bm1, (3, 3))
        lbl = torch.from_numpy(np.stack([bm0, bm1], axis=2)).unsqueeze(0)
        out = F.grid_sample(torch.from_numpy(im_ori).permute(2, 0, 1).unsqueeze(0).float(), lbl, align_corners=True)
        return ((out[0] * 255).permute(1, 2, 0).numpy()).astype(np.uint8)


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_configs_match_upstream_constants(model_id) :
    cfg = load_baseline_config(model_id)
    expected = {"doctr_geotr_official" : (288, 286.8), "docgeonet_official" : (256, 255.0)}[model_id]
    assert (cfg["inference"]["input_width"], cfg["inference"]["bm_scale"]) == expected
    assert cfg["inference"]["align_corners"] is True


def test_edited_config_constant_is_rejected(tmp_path) :
    cfg = yaml.safe_load((SOURCE_ROOT / "configs/models/doctr_geotr_official.yaml").read_text(encoding="utf-8"))
    cfg["inference"]["bm_scale"] = 288.0
    path = tmp_path / "edited.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="inference settings") :
        load_baseline_config(path)
    cfg["inference"]["bm_scale"] = 286.8
    cfg["checkpoints"]["rectification"]["sha256"] = "not-a-digest"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256") :
        load_baseline_config(path)


def test_preprocess_matches_upstream_float64_path() :
    rgb = np.random.default_rng(3).integers(0, 256, (37, 52, 3), dtype=np.uint8)
    tensor, source = preprocess_upstream_rgb(rgb, 288, 288)
    assert source.dtype == np.float64
    expected = torch.from_numpy(cv2.resize(rgb / 255., (288, 288)).transpose(2, 0, 1)).float().unsqueeze(0)
    assert torch.equal(tensor, expected)
    with pytest.raises(ValueError) :
        preprocess_upstream_rgb(rgb[..., 0], 288, 288)


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_prediction_equals_upstream_transcription(model_id) :
    loaded = fake_loaded(model_id)
    rgb = np.random.default_rng(7).integers(0, 256, (61, 45, 3), dtype=np.uint8)
    prediction = predict_baseline_from_rgb(loaded, rgb, return_dense_map=True)
    result = prediction.result
    assert result.status == "OK" and result.image.dtype == np.uint8 and result.image.shape == rgb.shape
    np.testing.assert_array_equal(result.image, upstream_transcription(loaded, rgb))
    assert result.backward_map.shape == (61, 45, 2) and result.map_space == "normalized_minus1_plus1"
    assert result.valid_mask.shape == (61, 45)
    size = loaded.config["inference"]["input_width"]
    assert prediction.model_bm.shape == (2, size, size)
    assert 0.7 < prediction.mask_foreground_fraction < 0.8
    json.dumps(result.metadata, allow_nan=False)


def test_segmented_net_masks_input_and_normalizes() :
    rectifier = FakeRectifier()
    net = SegmentedBackwardMapNet(FakeU2NETP(), rectifier, None, 286.8, 0.99, 0.5)
    x = torch.ones((1, 3, 288, 288))
    bm, msk = net(x)
    assert rectifier.seen[..., 216:].abs().sum() == 0 and rectifier.seen[..., :216].min() == 1
    assert set(torch.unique(msk).tolist()) == {0.0, 1.0}
    raw = FakeRectifier()(x)
    torch.testing.assert_close(bm, (2 * (raw / 286.8) - 1) * 0.99)


def test_prefixed_state_loading_is_complete(tmp_path) :
    source = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    path = tmp_path / "weights.pth"
    torch.save({"module." + k : v for k, v in source.state_dict().items()}, path)
    target = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    report = load_prefixed_state(target, path, 7)
    assert report["loaded_keys"] == len(source.state_dict()) and report["ignored_checkpoint_keys"] == 0
    for key, value in source.state_dict().items() :
        assert torch.equal(target.state_dict()[key], value)
    with pytest.raises(ValueError, match="absent") :
        load_prefixed_state(target, path, 6)
    legacy = {"module." + k : v for k, v in source.state_dict().items() if not k.endswith("num_batches_tracked")}
    torch.save(legacy, path)
    assert load_prefixed_state(target, path, 7)["missing_batchnorm_counters"] == 1


def test_upstream_imports_do_not_leak_between_checkouts(tmp_path) :
    for name, value in (("first", "A"), ("second", "B")) :
        folder = tmp_path / name
        folder.mkdir()
        (folder / "extractor.py").write_text(f"VALUE = {value!r}\n", encoding="utf-8")
        (folder / "seg.py").write_text("from extractor import VALUE\nclass U2NETP:\n    tag = VALUE\n", encoding="utf-8")
    sentinel = object()
    sys.modules["seg"] = sentinel
    try :
        a = import_upstream_modules(tmp_path / "first", ["seg", "extractor"], ["seg"])
        b = import_upstream_modules(tmp_path / "second", ["seg", "extractor"], ["seg"])
        assert (a["seg"].U2NETP.tag, b["seg"].U2NETP.tag) == ("A", "B")
        assert sys.modules["seg"] is sentinel and "extractor" not in sys.modules
        assert str(tmp_path / "first") not in sys.path
    finally :
        sys.modules.pop("seg", None)


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable")
def test_source_verification_requires_commit_and_clean_files(tmp_path) :
    cfg = load_baseline_config("docgeonet_official")
    for name in cfg["source"]["inference_files"] :
        (tmp_path / name).write_text("# upstream\n", encoding="utf-8")
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "fixture"], check=True)
    with pytest.raises(RuntimeError, match="commit mismatch") :
        verify_baseline_source(tmp_path, cfg)
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    local = {**cfg, "source" : {**cfg["source"], "commit" : head}}
    assert set(verify_baseline_source(tmp_path, local)) == set(cfg["source"]["inference_files"])
    (tmp_path / "model.py").write_text("# edited\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="local changes") :
        verify_baseline_source(tmp_path, local)


def test_checkpoint_checks(tmp_path) :
    cfg = load_baseline_config("doctr_geotr_official")
    paths = {"segmentation" : tmp_path / "seg.pth", "rectification" : tmp_path / "geotr.pth"}
    paths["segmentation"].write_bytes(b"<html>quota exceeded</html>")
    paths["rectification"].write_bytes(b"x" * (2 * 1024 * 1024))
    with pytest.raises(ValueError, match="too small") :
        verify_checkpoints(cfg, paths)
    paths["segmentation"].write_bytes(b"y" * (2 * 1024 * 1024))
    with pytest.raises(ValueError, match="authors' file has") :
        verify_checkpoints(cfg, paths)
    # The shipped configs pin the authors' real digests, so fake files must fail them.
    for role in ("segmentation", "rectification") :
        cfg["checkpoints"][role].pop("bytes")
    assert all(cfg["checkpoints"][role]["sha256"] for role in ("segmentation", "rectification"))
    with pytest.raises(RuntimeError, match="mismatch") :
        verify_checkpoints(cfg, paths)
    unpinned = json.loads(json.dumps(cfg))
    for role in ("segmentation", "rectification") :
        unpinned["checkpoints"][role]["sha256"] = None
    assert set(verify_checkpoints(unpinned, paths)) == {"segmentation", "rectification"}
    with pytest.raises(RuntimeError, match="not pinned") :
        verify_checkpoints(unpinned, paths, require_pinned=True)


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the CPU-only refusal")
def test_loader_refuses_cpu_because_upstream_calls_cuda() :
    with pytest.raises(RuntimeError, match="CUDA") :
        load_baseline_model("doctr_geotr_official", device="cpu")


def test_parity_comparison_statuses() :
    a = np.zeros((10, 10, 3), dtype=np.uint8)
    assert compare_images(a, a.copy())["status"] == "PASS"
    b = a.copy()
    b[0, 0, 0] = 1
    big = np.zeros((100, 100, 3), dtype=np.uint8)
    flipped = big.copy()
    flipped[0, 0, 0] = 1
    assert compare_images(big, flipped)["status"] == "REVIEW_REQUIRED"
    assert compare_images(a, b + 50)["status"] == "FAIL"
    assert compare_images(a, a[:5])["status"] == "FAIL"


def _rows(path : Path) -> list[dict] :
    with path.open(newline="", encoding="utf-8") as handle :
        return list(csv.DictReader(handle))


def test_baseline_run_is_evaluable_and_uvdoc_is_not_applicable(small_project, tmp_path) :
    root = small_project
    shutil.copyfile(SOURCE_ROOT / "configs/evaluation.yaml", root / "configs/evaluation.yaml")
    rec = load_records("dir300", root)[0]
    for logical in (rec.input_path, rec.reference_path) :
        (root / logical).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.random.default_rng(1).integers(0, 256, (40, 30, 3), dtype=np.uint8)).save(root / logical)
    loaded = fake_loaded("docgeonet_official", tmp_path)
    run = tmp_path / "inference_dir300"
    summary = run_baseline_records([rec], loaded, root, run)
    assert summary["success"] == 1 and summary["max_peak_vram_mb"] is None
    provenance = json.loads((run / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["method_id"] == "docgeonet_official"
    assert provenance["official_source_commit"] == loaded.source_commit
    assert set(provenance["checkpoint_sha256"]) == {"segmentation", "rectification"}
    assert _rows(run / "diagnostics/timings.csv")[0]["status"] == "OK"
    assert (run / "report.md").is_file()
    result = evaluate_inference_run(root, run, "dir300_matlab_v1", tmp_path / "evaluation_dir300")
    assert result["status_counts"] == {"OK" : 1}
    assert (tmp_path / "evaluation_dir300/prepared_predictions/reference_input/8_rec.png").is_file()

    bench = load_records("uvdoc_benchmark", root)[0]
    (root / bench.input_path).parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (30, 40), color=(200, 190, 180)).save(root / bench.input_path)
    bench_run = tmp_path / "inference_bench"
    run_baseline_records([bench], loaded, root, bench_run)
    result = evaluate_inference_run(root, bench_run, "uvdoc_lines_official_n25_v1", tmp_path / "evaluation_bench")
    assert result["status_counts"] == {"NOT_APPLICABLE" : 1}

    # With the dense normalized map saved, the UVDoc texture protocol applies
    # the method's own final map to the benchmark's warped texture.
    dense_run = tmp_path / "inference_bench_dense"
    run_baseline_records([bench], loaded, root, dense_run, save_dense_maps=True)
    texture = root / f"dataset/UVDoc/UVDoc_benchmark/warped_textures/{bench.sample_id}.png"
    texture.parent.mkdir(parents=True, exist_ok=True)
    texture_rgb = np.random.default_rng(4).integers(0, 256, (40, 30, 3), dtype=np.uint8)
    assert cv2.imwrite(str(texture), cv2.cvtColor(texture_rgb, cv2.COLOR_RGB2BGR))
    result = evaluate_inference_run(root, dense_run, "uvdoc_texture_prepare_v1", tmp_path / "evaluation_texture")
    assert result["status_counts"] == {"OK" : 1}
    assert _rows(tmp_path / "evaluation_texture/samples.csv")[0]["backward_map_source"] == "dense_map 40x30"
    prepared = cv2.cvtColor(cv2.imread(str(tmp_path / f"evaluation_texture/prepared_predictions/uwp_texture/{bench.sample_id}.png")),
                            cv2.COLOR_BGR2RGB)
    # Same input size as the texture, so the authors' own warp of the texture is reproduced exactly.
    source = torch.from_numpy(texture_rgb.transpose(2, 0, 1) / 255.0).float()[None]
    pred =predict_baseline_from_rgb(loaded, np.asarray(Image.open(root / bench.input_path).convert("RGB")),
                                     return_dense_map=True).result.backward_map
    expected = F.grid_sample(source, torch.from_numpy(pred)[None], align_corners=True)
    np.testing.assert_array_equal(prepared, (expected[0].numpy().transpose(1, 2, 0) * 255).astype(np.uint8))


def test_uvdoc_runs_still_use_their_coarse_grid(small_project, monkeypatch, tmp_path) :
    """Regression: a UVDoc run with both grid and dense map is scored from the 45x31 grid."""
    from data.manifests import manifest_path
    from data.paths import PathResolver
    from evaluation.protocols import uvdoc
    from models.deep.uvdoc import LoadedUVDoc, hash_file, load_uvdoc_config
    from scripts import run_inference

    class GridModel(torch.nn.Module) :
        def forward(self, x) :
            yy, xx = torch.meshgrid(torch.linspace(-0.9, 0.9, 45), torch.linspace(-0.8, 0.8, 31), indexing="ij")
            return torch.stack([xx, yy])[None], torch.zeros((1, 3, 45, 31))

    root = small_project
    shutil.copyfile(SOURCE_ROOT / "configs/evaluation.yaml", root / "configs/evaluation.yaml")
    monkeypatch.setattr(run_inference, "verify_source", lambda *_ : {"model.py" : "fixture"})
    rec = load_records("uvdoc_benchmark", root)[0]
    for logical in (rec.input_path, f"dataset/UVDoc/UVDoc_benchmark/warped_textures/{rec.sample_id}.png") :
        (root / logical).parent.mkdir(parents=True, exist_ok=True)
        rgb = np.random.default_rng(9).integers(0, 256, (36, 28, 3), dtype=np.uint8)
        assert cv2.imwrite(str(root / logical), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    loaded = LoadedUVDoc(GridModel().eval(), torch.device("cpu"), load_uvdoc_config(),
                         tmp_path, tmp_path / "none", "fixture", "fixture")
    run = tmp_path / "uvdoc_run"
    run_inference.run_records([rec], PathResolver(root), loaded, run,
                              hash_file(manifest_path("uvdoc_benchmark", root)), save_dense_maps=True)
    result = evaluate_inference_run(root, run, "uvdoc_texture_prepare_v1", tmp_path / "uvdoc_texture")
    assert result["status_counts"] == {"OK" : 1}
    assert _rows(tmp_path / "uvdoc_texture/samples.csv")[0]["backward_map_source"] == "coarse_grid 45x31"
    texture = root / f"dataset/UVDoc/UVDoc_benchmark/warped_textures/{rec.sample_id}.png"
    grid = uvdoc.load_predicted_grid(next((run / "predictions/uvdoc_official/coarse_grids").glob("*.npz")), rec.sample_key)
    prepared = cv2.imread(str(tmp_path / f"uvdoc_texture/prepared_predictions/uwp_texture/{rec.sample_id}.png"))
    np.testing.assert_array_equal(cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB), uvdoc.unwarp_texture_from_grid(texture, grid))


def test_dense_identity_map_scores_like_coarse_identity_grid() :
    from evaluation.protocols import uvdoc

    ys, xs = np.meshgrid(np.linspace(0, 1, uvdoc.CANVAS), np.linspace(0, 1, uvdoc.CANVAS), indexing="ij")
    uv = np.stack((xs, ys), axis=-1).astype(np.float32)

    def identity(h, w) :
        gy, gx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
        return np.stack((gx, gy), axis=-1).astype(np.float32)

    positions = np.array([200, 500, 800])
    coarse, _ = uvdoc.compute_sample_lines(uv, identity(45, 31), positions=positions)
    dense, _ = uvdoc.compute_sample_lines(uv, identity(120, 90), positions=positions)
    for a, b in zip(coarse, dense) :
        assert a["value"] == pytest.approx(b["value"], abs=1e-6)


def test_run_method_rejects_reserved_provenance_keys(small_project, tmp_path) :
    from models.interfaces import MethodResult
    from scripts.run_method import run_method

    rec = load_records("dir300", small_project)[0]
    with pytest.raises(ValueError, match="cannot override") :
        run_method([rec], lambda image : MethodResult("OK", image), small_project, tmp_path / "run",
                   "identity", provenance={"manifest_sha256" : "forged"})
    assert not (tmp_path / "run").exists()
