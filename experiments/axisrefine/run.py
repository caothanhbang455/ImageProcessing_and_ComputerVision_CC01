# experiments/axisrefine/run.py
"""E7 inference: one shared-format inference run per AxisRefine ablation variant.

Every variant goes through ``scripts.run_method.run_method`` unchanged, so the
shared evaluator scores it like any other method. Native network outputs are
cached per image (``--cache-dir``), so the forward passes happen once per model
and image no matter how many variants are run.

Example (Colab, repository root, CUDA runtime)::

    python -m experiments.axisrefine.run --model doctr_geotr_official --dataset uvdoc_benchmark --all \\
        --source-dir /content/baseline_sources/doctr_geotr_official --checkpoint-dir checkpoints/doctr_geotr_official

    python scripts/evaluate.py --inference-run runs/inference/<printed id> --protocol uvdoc_lines_official_n25_v1
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from data.paths import project_root
from scripts.run_baseline import selected_records
from scripts.run_method import run_method

from ..common import REPO_ROOT, config_digest, load_experiment_config, source_version
from ..predictors import Predictor, doctr_family_predictor, uvdoc_predictor
from .frontend import FrontendCache
from .method import AxisRefineMethod, SolutionCache, Variant


DEFAULT_CONFIG = REPO_ROOT / "configs/experiments/axisrefine.yaml"


def load_axisrefine_config(path : str | Path | None = None) -> dict :
    return load_experiment_config(path or DEFAULT_CONFIG)


def disable_tf32() -> None :
    """Stage 5 saw up to ~0.2 px per image between GPU environments; remove one source of it."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_predictor(model_id : str, device : str, source_dir : str | None, checkpoint : str | None) -> tuple[Predictor, dict, object] :
    if (model_id == "uvdoc_official") :
        from models.deep.uvdoc import load_uvdoc_config, load_uvdoc_model
        loaded = load_uvdoc_model(load_uvdoc_config(), device=device, source_dir=source_dir, checkpoint_path=checkpoint)
        provenance = {"official_source_commit" : loaded.source_commit, "checkpoint_sha256" : loaded.checkpoint_sha256}
        return uvdoc_predictor(loaded), provenance, loaded
    from models.deep.doctr_family import load_baseline_model
    from scripts.run_baseline import baseline_provenance
    loaded = load_baseline_model(model_id, device=device, source_dir=source_dir, checkpoint_dir=checkpoint)
    return doctr_family_predictor(loaded), baseline_provenance(loaded), loaded


SHORT_NAMES = {"doctr_geotr_official" : "geotr", "docgeonet_official" : "docgeonet", "uvdoc_official" : "uvdoc",
               "uvdoc_benchmark" : "uvbench", "uvdoc_final" : "uvfinal"}


def variant_run_dir(output_root : Path, variant : str, model_id : str, dataset : str, stamp : str) -> Path :
    """Short on purpose: Windows without long-path support (and cv2.imwrite) stops at 260 characters."""
    return output_root / f"ar_{variant}_{SHORT_NAMES.get(model_id, model_id)}_{SHORT_NAMES.get(dataset, dataset)}_{stamp}"


def completed_summary(output : Path) -> dict | None :
    """A run is complete only once run_method wrote summary.json (it is written last)."""
    path = output / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def set_aside(output : Path) -> Path :
    """Move an interrupted run out of the way (never delete it); run_method refuses to overwrite."""
    target = output.parent / "_incomplete" / f"{output.name}__{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    target.parent.mkdir(parents=True, exist_ok=True)
    output.rename(target)
    return target


def run_variants(records : list, predictor : Predictor, config : dict, variants : list[str], root : Path,
                 output_root : Path, cache_dir : Path | None, provenance : dict | None = None,
                 environment : dict | None = None, stamp : str | None = None,
                 solutions_dir : Path | None = None, resume : bool = False) -> list[dict] :
    """Run each variant into its own inference directory; returns one summary per variant.

    With ``resume`` (and a fixed ``stamp``), completed variant runs are skipped
    and an interrupted one is set aside and rerun; the front-end and solution
    caches make the already processed images cheap the second time.
    """
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cache = FrontendCache(cache_dir)
    solutions = SolutionCache(solutions_dir)
    digest = config_digest(config)
    dataset = records[0].dataset.lower().replace(" ", "_")
    summaries = []
    for name in variants :
        variant = Variant.from_config(name, config)
        method_id = f"axisrefine_{name}"
        output = variant_run_dir(output_root, name, predictor.model_id, dataset, stamp)
        if (resume and output.exists()) :
            done = completed_summary(output)
            if (done is not None) :
                summaries.append({"variant" : name, "resumed" : "skipped_complete", **done})
                print(f"[{name}] already complete: {output}", flush=True)
                continue
            print(f"[{name}] interrupted run set aside: {set_aside(output)}", flush=True)
        method = AxisRefineMethod(predictor, config, variant, cache, solutions)
        summary = run_method(records, method, root, output, method_id,
                             config={"axisrefine" : config, "config_sha256" : digest, "variant" : name,
                                     "model_id" : predictor.model_id},
                             provenance={**(provenance or {}), "experiment_code" : source_version(REPO_ROOT)},
                             environment={**(environment or {}), "tf32" : False})
        summaries.append({"variant" : name, "run_dir" : str(output), "cache_hits" : cache.hits,
                          "cache_misses" : cache.misses, **summary})
        print(f"[{name}] {output} ok={summary.get('success')}/{summary.get('attempted')}", flush=True)
    return summaries


def main() -> int :
    parser = argparse.ArgumentParser(description="AxisRefine E7 inference (training-free; no evaluation here)")
    parser.add_argument("--model", required=True, choices=["doctr_geotr_official", "docgeonet_official", "uvdoc_official"])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--variant", default=None, help="Dataset input variant (DocUNet: crop, DIR300: dist)")
    parser.add_argument("--sample-id", action="append", default=[])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--ablation", action="append", default=[], help="Repeatable; default: every ablation in the config")
    parser.add_argument("--config", default=None)
    parser.add_argument("--root", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--source-dir", default=None)
    parser.add_argument("--checkpoint", default=None, help="DocTr family: checkpoint dir; UVDoc: checkpoint file")
    parser.add_argument("--output-root", default=None, help="Default: <root>/runs/inference")
    parser.add_argument("--cache-dir", default=None, help="Default: <root>/runs/experiments/axisrefine_cache/<dataset>")
    args = parser.parse_args()

    root = project_root(args.root)
    config = load_axisrefine_config(args.config)
    variants = args.ablation or list(config["ablations"])
    unknown = set(variants) - set(config["ablations"])
    if (unknown) :
        raise SystemExit(f"Unknown ablations: {sorted(unknown)}")
    records = selected_records(args.dataset, root, args.sample_id, args.limit, args.variant, args.all)
    disable_tf32()
    predictor, provenance, loaded = load_predictor(args.model, args.device, args.source_dir, args.checkpoint)
    environment = {"torch" : torch.__version__, "device" : args.device,
                   "gpu" : torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    output_root = Path(args.output_root) if args.output_root else root / "runs/inference"
    cache_dir = Path(args.cache_dir) if args.cache_dir else root / "runs/experiments/axisrefine_cache" / args.dataset
    try :
        summaries = run_variants(records, predictor, config, variants, root, output_root, cache_dir,
                                 provenance, environment)
    finally :
        loaded.model.to("cpu")
        if (torch.cuda.is_available()) :
            torch.cuda.empty_cache()
    index = output_root / f"axisrefine_index_{args.model}_{args.dataset}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps(summaries, indent=2, default=str), encoding="utf-8")
    print("Index:", index)
    return 0 if all(s.get("success") == s.get("attempted") for s in summaries) else 2


if (__name__ == "__main__") :
    raise SystemExit(main())
