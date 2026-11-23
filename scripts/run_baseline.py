# scripts/run_baseline.py
"""Pinned official DocTr (GeoTr) / DocGeoNet inference on Stage 1 records.

Runs are saved by scripts/run_method.py, so they share the Stage 3 artifact
layout and can be evaluated with scripts/evaluate.py. These models return
dense backward maps, not UVDoc (2,45,31) grids, so UVDoc line/texture
protocols correctly report them as not applicable. No metrics, training,
or tuning are performed here.
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Callable
from uuid import uuid4

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.manifests import DATASET_KEYS, load_records
from data.paths import project_root
from data.records import SampleRecord
from models.deep.doctr_family import (MODEL_IDS, LoadedBaseline, load_baseline_model,
                                      predict_baseline_from_rgb, release_baseline)
from models.interfaces import MethodResult
from scripts.run_method import run_method


DIAGNOSTIC_FIELDS = ("sample_key", "status", "source_width", "source_height", "preprocess_ms",
                     "forward_ms", "warp_ms", "end_to_end_ms", "peak_vram_mb", "mask_foreground_fraction",
                     "outside_normalized_fraction", "failure_reason")


def baseline_method(loaded : LoadedBaseline, save_dense_maps : bool = False) -> Callable[[np.ndarray], MethodResult] :
    def method(image_rgb : np.ndarray) -> MethodResult :
        return predict_baseline_from_rgb(loaded, image_rgb, return_dense_map=save_dense_maps).result
    return method


def baseline_provenance(loaded : LoadedBaseline) -> dict :
    return {"official_source_url" : loaded.config["source"]["repository"],
            "official_source_commit" : loaded.source_commit,
            "official_source_file_sha256" : loaded.source_file_sha256,
            "checkpoint_sha256" : loaded.checkpoint_sha256,
            "checkpoint_paths" : {role : str(path) for role, path in loaded.checkpoint_paths.items()},
            "checkpoint_pinned" : loaded.checkpoint_pinned,
            "parameter_counts" : loaded.parameter_counts,
            "weight_loading" : loaded.weight_loading}


def baseline_environment(loaded : LoadedBaseline) -> dict :
    device = loaded.device
    cuda = device.type == "cuda" and torch.cuda.is_available()
    return {"torch" : torch.__version__, "cuda_version" : torch.version.cuda, "device" : str(device),
            "gpu" : torch.cuda.get_device_name(device) if cuda else None,
            "gpu_total_memory_mb" : round(torch.cuda.get_device_properties(device).total_memory / 2 ** 20, 1) if cuda else None,
            "precision" : "float32", "batch_size" : 1, "network_device" : str(device),
            "warp_device" : loaded.config["inference"]["warp_device"],
            "timing" : "CUDA synchronized around the network forward pass"}


def _read_csv(path : Path) -> list[dict[str, str]] :
    with path.open(newline="", encoding="utf-8") as handle :
        return list(csv.DictReader(handle))


def write_diagnostics(output : Path) -> dict :
    """Collect per-sample timings/VRAM from saved metadata into diagnostics/."""
    rows = []
    for sample in _read_csv(output / "samples.csv") :
        row = {"sample_key" : sample["sample_key"], "status" : sample["status"],
               "end_to_end_ms" : sample.get("end_to_end_ms", ""), "failure_reason" : sample.get("failure_reason", "")}
        if (sample["status"] == "OK" and sample.get("metadata_artifact")) :
            meta = json.loads((output / sample["metadata_artifact"]).read_text(encoding="utf-8"))
            width, height = meta["source_size"]
            row.update(source_width=width, source_height=height,
                       peak_vram_mb=round(meta["peak_vram_mb"], 1) if meta.get("peak_vram_mb") is not None else "",
                       mask_foreground_fraction=round(meta["mask_foreground_fraction"], 4),
                       outside_normalized_fraction=round(meta["grid_diagnostics"]["outside_normalized_fraction"], 4))
            row.update({k : round(v, 3) for k, v in meta["timings_ms"].items()})
        rows.append(row)
    folder = output / "diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "timings.csv").open("w", newline="", encoding="utf-8") as handle :
        writer = csv.DictWriter(handle, fieldnames=DIAGNOSTIC_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    ok = [r for r in rows if r["status"] == "OK"]
    vram = [float(r["peak_vram_mb"]) for r in ok if r.get("peak_vram_mb") not in ("", None)]
    stats = {"mean_forward_ms" : round(mean(float(r["forward_ms"]) for r in ok), 3) if ok else None,
             "mean_warp_ms" : round(mean(float(r["warp_ms"]) for r in ok), 3) if ok else None,
             "max_peak_vram_mb" : max(vram) if vram else None,
             "low_mask_samples" : [r["sample_key"] for r in ok if r["mask_foreground_fraction"] < 0.05]}
    (folder / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def write_report(output : Path, loaded : LoadedBaseline, summary : dict, stats : dict) -> None :
    lines = [f"# Baseline inference: `{loaded.model_id}`", "",
             "Predictions and geometry diagnostics only. No benchmark accuracy is claimed.", "",
             f"- Attempted records: **{summary['attempted']}**",
             f"- Successful predictions: **{summary['success']}**",
             f"- Missing inputs: **{summary['unavailable']}**",
             f"- Failed predictions: **{summary['failed']}**", "",
             f"- Official source: `{loaded.config['source']['repository']}` @ `{loaded.source_commit}`",
             *[f"- {role} checkpoint SHA-256: `{digest}`" for role, digest in loaded.checkpoint_sha256.items()],
             f"- Checkpoint digests pinned in config: **{loaded.checkpoint_pinned}**",
             f"- Mean forward / warp time (ms): {stats['mean_forward_ms']} / {stats['mean_warp_ms']}",
             f"- Max peak allocated VRAM (MB): {stats['max_peak_vram_mb']}", ""]
    if (stats["low_mask_samples"]) :
        lines += ["Samples whose document mask covers < 5% of the input (inspect visually):",
                  ", ".join(f"`{k}`" for k in stats["low_mask_samples"]), ""]
    lines += ["`samples.csv` keeps every attempted identity, `artifacts.csv` every saved file with SHA-256,",
              "and `diagnostics/timings.csv` per-sample timing, VRAM and mask coverage.",
              "Pixel parity with the authors' inference.py is a separate gate (scripts/verify_baseline_reference.py).", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_baseline_records(records : list[SampleRecord], loaded : LoadedBaseline, root : str | Path,
                         output_dir : str | Path, save_dense_maps : bool = False) -> dict :
    """Run one dataset/variant through a loaded baseline and save an evaluable run."""
    output = Path(output_dir)
    config = {"model" : loaded.config, "save_dense_maps" : save_dense_maps}
    summary = run_method(records, baseline_method(loaded, save_dense_maps), root, output, loaded.model_id,
                         config=config, provenance=baseline_provenance(loaded),
                         environment=baseline_environment(loaded))
    stats = write_diagnostics(output)
    write_report(output, loaded, summary, stats)
    return {**summary, **stats}


def selected_records(dataset : str, root : Path, sample_ids : list[str] | None = None,
                     limit : int | None = None, variant : str | None = None,
                     select_all : bool = False) -> list[SampleRecord] :
    """Require an explicit selection; never run a whole dataset by accident."""
    if (not select_all and not sample_ids and limit is None) :
        raise ValueError("Specify --sample-id, --limit, or --all")
    if (limit is not None and limit < 1) :
        raise ValueError("--limit must be positive")
    records = load_records(dataset, root, variant=variant)
    if (sample_ids) :
        missing = set(sample_ids) - {r.sample_id for r in records}
        if (missing) :
            raise ValueError(f"Requested IDs not in {dataset} manifest: {sorted(missing)}")
        records = [r for r in records if r.sample_id in set(sample_ids)]
    return records[:limit] if limit is not None else records


def main() -> int :
    parser = argparse.ArgumentParser(description="Pinned official DocTr/DocGeoNet inference; no evaluation or training")
    parser.add_argument("--model", required=True, choices=MODEL_IDS)
    parser.add_argument("--root", default=None)
    parser.add_argument("--dataset", required=True, choices=DATASET_KEYS)
    parser.add_argument("--variant", default=None, help="DocUNet: crop or original; DIR300: dist")
    parser.add_argument("--sample-id", action="append", default=[], help="Repeat for multiple sample IDs")
    parser.add_argument("--limit", type=int, default=None, help="Process the first N manifest records")
    parser.add_argument("--all", action="store_true", help="Process every record of the dataset/variant")
    parser.add_argument("--source-dir", default=None, help="Pinned upstream Git checkout")
    parser.add_argument("--checkpoint-dir", default=None, help="Folder holding both upstream .pth files")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default=None)
    parser.add_argument("--save-dense-maps", action="store_true", help="Large: full-resolution H x W x 2 maps")
    parser.add_argument("--require-pinned-checkpoints", action="store_true")
    args = parser.parse_args()

    root = project_root(args.root)
    if (args.dataset == "uvdoc_benchmark" and not args.save_dense_maps) :
        print("WARNING: UVDoc line/texture protocols score these models from the dense normalized "
              "backward map; without --save-dense-maps they will be NOT_APPLICABLE.", flush=True)
    records = selected_records(args.dataset, root, args.sample_id, args.limit, args.variant, args.all)
    loaded = load_baseline_model(args.model, device=args.device, source_dir=args.source_dir,
                                 checkpoint_dir=args.checkpoint_dir,
                                 require_pinned_checkpoints=args.require_pinned_checkpoints)
    run_id = f"{args.model}_{args.dataset}_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:6]
    run_path = Path(args.output) if args.output else root / "runs/inference" / run_id
    try :
        summary = run_baseline_records(records, loaded, root, run_path, save_dense_maps=args.save_dense_maps)
    finally :
        release_baseline(loaded)
    print("Run directory:", run_path)
    print(json.dumps(summary, indent=2))
    return 0 if summary["success"] == summary["attempted"] else 2


if (__name__ == "__main__") :
    raise SystemExit(main())
