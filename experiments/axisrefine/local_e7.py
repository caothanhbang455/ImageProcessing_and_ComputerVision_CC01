# experiments/axisrefine/local_e7.py
"""Unattended, resumable E7 on one machine: inference -> shared evaluation -> paired tables.

Every step is idempotent, so the whole command can simply be started again
after a crash, a reboot or a closed laptop:

* inference: one fixed-name run per (model, variant); complete runs are
  skipped, an interrupted one is set aside and redone from the per-image
  caches (network outputs and refinement solutions);
* evaluation: one fixed-name shared evaluation run per inference run, skipped
  when complete, set aside and redone when interrupted;
* analysis: the paired tables are rewritten at the end of every pass.

``--supervise`` reruns the worker until it succeeds (or ``--max-restarts``),
and on Windows asks the OS not to sleep while it runs. Progress goes to
``<work>/progress.log`` and ``<work>/state.json``.

A variant whose evaluation is complete is never run again, so the bulky
inference runs and network caches may live on scratch disk
(``--inference-root``, ``--cache-dir``) while the evaluations, the solution
cache and the tables stay under ``--root`` (Colab: Drive holds the small,
durable part; ``/content`` the rest, which is rebuilt from the solution cache).

Example::

    python -m experiments.axisrefine.local_e7 --supervise --tag local_v1 \\
        --sources ../baseline_sources --device cuda
"""

import argparse
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from data.manifests import load_records
from data.paths import project_root

from .analyze import compare, read_metrics, write_rows
from .run import completed_summary, disable_tf32, load_axisrefine_config, load_predictor, run_variants, set_aside, \
    variant_run_dir


PROTOCOL = "uvdoc_lines_official_n25_v1"


class Progress :
    def __init__(self, work : Path) :
        self.work = work
        work.mkdir(parents=True, exist_ok=True)
        self.state_path = work / "state.json"
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.is_file() else {}

    def log(self, message : str) -> None :
        line = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}Z {message}"
        print(line, flush=True)
        with (self.work / "progress.log").open("a", encoding="utf-8") as handle :
            handle.write(line + "\n")

    def set(self, key : str, value) -> None :
        self.state[key] = value
        self.state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=2, default=str), encoding="utf-8")
        temporary.replace(self.state_path)


def keep_awake(enable : bool = True) -> None :
    """Windows: keep the system (not the display) awake while this process runs."""
    if (sys.platform != "win32") :
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if enable else 0))


def evaluation_dir(root : Path, inference_run : Path) -> Path :
    return root / "runs/evaluation" / f"{inference_run.name}__lines"


def evaluated(root : Path, inference_run : Path) -> bool :
    return (evaluation_dir(root, inference_run) / "metrics/summary.csv").is_file()


def evaluate_run(root : Path, inference_run : Path, progress : Progress, device : str) -> Path :
    from evaluation.runner import evaluate_inference_run
    output = evaluation_dir(root, inference_run)
    if (evaluated(root, inference_run)) :
        return output
    if (output.exists()) :
        progress.log(f"interrupted evaluation set aside: {set_aside(output)}")
    progress.log(f"evaluate {inference_run.name}")
    evaluate_inference_run(root, inference_run, PROTOCOL, output, device=device)
    # Keep the gate counts next to the evaluation: the inference run may live on scratch disk.
    gates = progress.state.get("gate_stats", {})
    gates[inference_run.name] = gate_stats(inference_run)
    progress.set("gate_stats", gates)
    return output


def gate_stats(inference_run : Path) -> dict :
    """Acceptance counts per axis from the saved per-image metadata."""
    counts = {"n" : 0, "refined" : 0, "accepted_h" : 0, "accepted_v" : 0, "cached" : 0}
    folder = next((inference_run / "predictions").glob("*/metadata"), None)
    if (folder is None) :
        return counts
    for file in folder.glob("*.json") :
        meta = json.loads(file.read_text(encoding="utf-8"))
        counts["n"] += 1
        counts["refined"] += meta.get("refine_status") == "refined"
        counts["accepted_h"] += bool((meta.get("axis_h") or {}).get("accepted"))
        counts["accepted_v"] += bool((meta.get("axis_v") or {}).get("accepted"))
        counts["cached"] += bool(meta.get("solution_cached"))
    return counts


def summarize(root : Path, work : Path, config : dict, runs : dict[str, dict[str, Path]], progress : Progress) -> None :
    lines = ["# E7 local run: AxisRefine on UVDoc Benchmark", "",
             f"Updated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC. Protocol `{PROTOCOL}`; px on the 1000 x 1000 canvas.",
             "Δ = candidate − baseline (negative = better). p = Wilcoxon, Holm-adjusted within each metric.", ""]
    for model, variants in runs.items() :
        tables = {}
        for name, run in variants.items() :
            output = evaluation_dir(root, run)
            if ((output / "metrics/per_sample.csv").is_file()) :
                tables[name] = read_metrics(output)
        if (not tables) :
            continue
        rows = compare(tables, config["comparisons"], config["harm_threshold_px"])
        write_rows(rows, work / f"{model}_comparisons.csv")
        lines += [f"## {model}", "", "| Variant | H mean | V mean | refined | H acc. | V acc. |", "|---|---:|---:|---:|---:|---:|"]
        for name in variants :
            if (name not in tables) :
                continue
            h = np.mean(list(tables[name].get("horizontal_line_std_px", {}).values()) or [np.nan])
            v = np.mean(list(tables[name].get("vertical_line_std_px", {}).values()) or [np.nan])
            g = progress.state.get("gate_stats", {}).get(variants[name].name) or gate_stats(variants[name])
            lines.append(f"| {name} | {h:.3f} | {v:.3f} | {g['refined']}/{g['n']} | {g['accepted_h']} | {g['accepted_v']} |")
        lines += ["", "| Comparison | Metric | Δ mean | Δ median | better | harm | p (Holm) |", "|---|---|---:|---:|---:|---:|---:|"]
        for r in rows :
            if (r["metric"] not in ("horizontal_line_std_px", "vertical_line_std_px")) :
                continue
            p = r.get("wilcoxon_p_holm")
            lines.append(f"| {r['comparison']} | {r['metric'].split('_')[0]} | {r.get('diff_mean', float('nan')):+.3f} | "
                         f"{r.get('diff_median', float('nan')):+.3f} | {r.get('candidate_better')}/{r['n']} | "
                         f"{(r.get('harm_rate') or 0):.0%} | {'' if p is None else f'{p:.3g}'} |")
        lines.append("")
    (work / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    progress.log(f"summary written: {work / 'summary.md'}")


def worker(args : argparse.Namespace) -> int :
    root = project_root(args.root)
    config = load_axisrefine_config(args.config)
    work = root / "runs/experiments" / f"axisrefine_e7_{args.tag}"
    progress = Progress(work)
    keep_awake(True)
    disable_tf32()
    models = args.model or list(config["models"])
    variants = args.ablation or list(config["ablations"])
    records = load_records(args.dataset, root)
    if (args.limit) :
        records = records[: args.limit]
    dataset = records[0].dataset.lower().replace(" ", "_")
    output_root = Path(args.inference_root) if args.inference_root else root / "runs/inference"
    cache_dir = Path(args.cache_dir) if args.cache_dir else root / "runs/experiments/axisrefine_cache" / args.dataset
    solutions_dir = Path(args.solutions_dir) if args.solutions_dir else root / "runs/experiments/axisrefine_solutions" / args.dataset
    sources = Path(args.sources).resolve()
    progress.log(f"start: models={models} variants={variants} images={len(records)} tag={args.tag} device={args.device}")
    runs : dict[str, dict[str, Path]] = {}
    for model in models :
        runs[model] = {v : variant_run_dir(output_root, v, model, dataset, args.tag) for v in variants}
        pending = [v for v, path in runs[model].items() if not evaluated(root, path)]
        if (all(completed_summary(runs[model][v]) for v in pending)) :
            progress.log(f"{model}: nothing to infer ({len(variants) - len(pending)}/{len(variants)} variants already evaluated)")
        else :
            checkpoint = None if model == "uvdoc_official" else str(root / "checkpoints" / model)
            predictor, provenance, loaded = load_predictor(model, args.device, str(sources / model), checkpoint)
            progress.log(f"{model}: model loaded")
            try :
                summaries = run_variants(records, predictor, config, pending, root, output_root, cache_dir, provenance,
                                         {"device" : args.device, "runner" : "local_e7"}, stamp=args.tag,
                                         solutions_dir=solutions_dir, resume=True)
            finally :
                loaded.model.to("cpu")
                import torch
                if (torch.cuda.is_available()) :
                    torch.cuda.empty_cache()
            progress.set(f"inference_{model}", summaries)
            progress.log(f"{model}: inference done")
        for name, run in runs[model].items() :
            evaluate_run(root, run, progress, args.eval_device)
        progress.set(f"evaluation_{model}", "done")
        summarize(root, work, config, runs, progress)
    progress.set("finished", True)
    progress.log("all done")
    return 0


def supervise(args : argparse.Namespace, argv : list[str]) -> int :
    root = project_root(args.root)
    work = root / "runs/experiments" / f"axisrefine_e7_{args.tag}"
    progress = Progress(work)
    keep_awake(True)
    child = [sys.executable, "-m", "experiments.axisrefine.local_e7", *[a for a in argv if a != "--supervise"]]
    for attempt in range(1, args.max_restarts + 2) :
        progress.log(f"supervisor: attempt {attempt}")
        code = subprocess.call(child, cwd=str(root))
        if (code == 0) :
            progress.log("supervisor: finished")
            return 0
        progress.log(f"supervisor: worker exited with {code}; restarting in {args.restart_delay}s")
        time.sleep(args.restart_delay)
    progress.log("supervisor: giving up")
    return 1


def main() -> int :
    parser = argparse.ArgumentParser(description="Resumable local E7 (inference, evaluation, tables)")
    parser.add_argument("--tag", required=True, help="Fixed run tag; reuse it to resume")
    parser.add_argument("--root", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset", default="uvdoc_benchmark")
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--ablation", action="append", default=[])
    parser.add_argument("--limit", type=int, default=None, help="Smoke test on the first N images")
    parser.add_argument("--sources", required=True, help="Folder with the pinned upstream checkouts, one per model id")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--eval-device", default="cpu")
    parser.add_argument("--inference-root", default=None, help="Default: <root>/runs/inference (bulky; may be scratch)")
    parser.add_argument("--cache-dir", default=None, help="Network-output cache; default under <root>/runs/experiments")
    parser.add_argument("--solutions-dir", default=None, help="Refinement-solution cache (small); default under <root>/runs/experiments")
    parser.add_argument("--supervise", action="store_true")
    parser.add_argument("--max-restarts", type=int, default=20)
    parser.add_argument("--restart-delay", type=int, default=60)
    argv = sys.argv[1:]
    args = parser.parse_args(argv)
    if (args.supervise) :
        return supervise(args, argv)
    try :
        return worker(args)
    except Exception :
        traceback.print_exc()
        work = project_root(args.root) / "runs/experiments" / f"axisrefine_e7_{args.tag}"
        Progress(work).log("worker crashed:\n" + traceback.format_exc())
        return 3


if (__name__ == "__main__") :
    raise SystemExit(main())
