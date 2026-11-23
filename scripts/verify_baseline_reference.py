# scripts/verify_baseline_reference.py
"""Compare the team's DocTr/DocGeoNet adapter with the authors' own inference.py.

The unmodified upstream script runs in a separate Python process on a
temporary byte-for-byte copy of the input image, so it cannot touch the
dataset. Its PNG is then compared pixel-by-pixel with the adapter output.
DocTr's IllTr is disabled (empty --IllTr_path), matching the geometric scope.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.images import read_image
from models.deep.doctr_family import (MODEL_IDS, LoadedBaseline, load_baseline_model,
                                      predict_baseline_from_rgb, release_baseline)


STAGED_NAME = "sample"


def upstream_command(loaded : LoadedBaseline, distorted : Path, save : Path, scratch : Path) -> tuple[list[str], Path] :
    """Command line for the pinned upstream inference.py and the PNG it writes."""
    script = loaded.source_dir / "inference.py"
    seg, rec = loaded.checkpoint_paths["segmentation"], loaded.checkpoint_paths["rectification"]
    if (loaded.model_id == "doctr_geotr_official") :
        command = [sys.executable, str(script), "--distorrted_path", f"{distorted}/",
                   "--gsave_path", f"{save}/", "--isave_path", f"{scratch}/",
                   "--Seg_path", str(seg), "--GeoTr_path", str(rec), "--IllTr_path", ""]
        return command, save / f"{STAGED_NAME}_geo.png"
    if (loaded.model_id == "docgeonet_official") :
        command = [sys.executable, str(script), "--seg_model_path", str(seg), "--rec_model_path", str(rec),
                   "--distorrted_path", f"{distorted}/", "--save_path", f"{save}/"]
        return command, save / f"{STAGED_NAME}_rec.png"
    raise ValueError(f"Unsupported baseline: {loaded.model_id}")


def compare_images(reference : np.ndarray, candidate : np.ndarray) -> dict :
    if (reference.shape != candidate.shape) :
        return {"status" : "FAIL", "reason" : f"shape {candidate.shape} != upstream {reference.shape}",
                "max_abs_diff" : None, "differing_pixel_fraction" : None}
    diff = np.abs(reference.astype(np.int16) - candidate.astype(np.int16))
    max_diff = int(diff.max())
    fraction = float(np.any(diff > 0, axis=-1).mean())
    if (max_diff == 0) :
        status, reason = "PASS", "pixel-exact"
    elif (max_diff <= 2 and fraction < 1e-3) :
        # GPU kernels are not bitwise deterministic across processes; a few
        # truncation flips at the uint8 cast are reported, never hidden.
        status, reason = "REVIEW_REQUIRED", "tiny rounding differences; inspect diff image"
    else :
        status, reason = "FAIL", "outputs differ beyond rounding"
    return {"status" : status, "reason" : reason, "max_abs_diff" : max_diff,
            "differing_pixel_fraction" : fraction}


def compare_with_upstream_inference(loaded : LoadedBaseline, input_path : Path, output_dir : Path,
                                    timeout_s : int = 900) -> dict :
    source_image = Path(input_path).resolve()
    if (not source_image.is_file()) :
        raise FileNotFoundError(f"Input image unavailable: {source_image}")
    output = Path(output_dir)
    if (output.exists()) :
        raise FileExistsError(f"Refusing to reuse a parity directory: {output}")
    output.mkdir(parents=True)
    with TemporaryDirectory(prefix="baseline_parity_") as temporary :
        work = Path(temporary)
        distorted, save, scratch = work / "distorted", work / "rec", work / "unused"
        distorted.mkdir()
        staged = distorted / f"{STAGED_NAME}{source_image.suffix}"
        shutil.copyfile(source_image, staged)
        command, produced = upstream_command(loaded, distorted, save, scratch)
        process = subprocess.run(command, cwd=str(work), text=True, capture_output=True, timeout=timeout_s)
        (output / "upstream_stdout.txt").write_text(process.stdout + "\n--- stderr ---\n" + process.stderr,
                                                    encoding="utf-8")
        if (process.returncode != 0 or not produced.is_file()) :
            report = {"status" : "FAIL", "reason" : f"upstream inference.py exited with {process.returncode}",
                      "model_id" : loaded.model_id}
            (output / "parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            return report
        upstream_bgr = cv2.imread(str(produced), cv2.IMREAD_COLOR)
        shutil.copyfile(produced, output / "upstream.png")

    ours = predict_baseline_from_rgb(loaded, read_image(source_image, mode="RGB")).result.image
    cv2.imwrite(str(output / "adapter.png"), cv2.cvtColor(ours, cv2.COLOR_RGB2BGR))
    upstream_rgb = cv2.cvtColor(upstream_bgr, cv2.COLOR_BGR2RGB)
    report = {"model_id" : loaded.model_id, "input" : str(source_image),
              "source_commit" : loaded.source_commit, "checkpoint_sha256" : loaded.checkpoint_sha256,
              **compare_images(upstream_rgb, ours)}
    if (report["max_abs_diff"]) :
        diff = np.abs(upstream_rgb.astype(np.int16) - ours.astype(np.int16)).max(axis=-1)
        cv2.imwrite(str(output / "diff_x50.png"), np.clip(diff * 50, 0, 255).astype(np.uint8))
    (output / "parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int :
    parser = argparse.ArgumentParser(description="Run the authors' inference.py against the team's adapter")
    parser.add_argument("--model", required=True, choices=MODEL_IDS)
    parser.add_argument("--image", required=True, help="Resolved real image path, never modified")
    parser.add_argument("--source-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True, help="New dedicated comparison directory")
    args = parser.parse_args()
    loaded = load_baseline_model(args.model, device=args.device, source_dir=args.source_dir,
                                 checkpoint_dir=args.checkpoint_dir)
    try :
        report = compare_with_upstream_inference(loaded, Path(args.image), Path(args.output))
    finally :
        release_baseline(loaded)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 2


if (__name__ == "__main__") :
    raise SystemExit(main())
