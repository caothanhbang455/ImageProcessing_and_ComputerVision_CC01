# experiments/axisrefine/analyze.py
"""E7 tables from shared evaluation runs: paired comparisons along the ablation ladder.

Input: one evaluation run (``runs/evaluation/<id>``, produced by
``scripts/evaluate.py``) per ablation variant of one model and dataset. For
every comparison listed in the config and every metric, the per-sample paired
difference (candidate - baseline) is summarized with Wilcoxon, bootstrap CIs,
the share of images made worse by more than the noise floor, and Holm-adjusted
p-values within each metric. Lower is better for the line metrics; for metrics
where higher is better the sign convention is reported, not flipped.

Usage::

    python -m experiments.axisrefine.analyze --eval A0=runs/evaluation/<id> --eval A8=runs/evaluation/<id> \\
        --out runs/experiments/axisrefine_e7/doctr_uvdoc_benchmark.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..stats import holm, paired_summary
from .run import load_axisrefine_config


def read_metrics(eval_dir : str | Path) -> dict[str, dict[str, float]] :
    """{metric_name: {sample_key: value}} for OK rows of metrics/per_sample.csv."""
    table : dict[str, dict[str, float]] = {}
    with (Path(eval_dir) / "metrics/per_sample.csv").open(newline="", encoding="utf-8") as handle :
        for row in csv.DictReader(handle) :
            if (row["status"] != "OK" or row["value"] in ("", None)) :
                continue
            table.setdefault(row["metric_name"], {})[row["sample_key"]] = float(row["value"])
    if ("horizontal_line_std_px" in table and "vertical_line_std_px" in table) :
        h, v = table["horizontal_line_std_px"], table["vertical_line_std_px"]
        table["mean_line_std_px"] = {k : (h[k] + v[k]) / 2 for k in h.keys() & v.keys()}
    return table


def compare(tables : dict[str, dict[str, dict[str, float]]], comparisons : list[list[str]],
            harm_px : float = 0.2, n_boot : int = 10000, seed : int = 0) -> list[dict] :
    rows = []
    for candidate, baseline in comparisons :
        if (candidate not in tables or baseline not in tables) :
            continue
        for metric in sorted(tables[candidate].keys() & tables[baseline].keys()) :
            cand, base = tables[candidate][metric], tables[baseline][metric]
            keys = sorted(cand.keys() & base.keys())
            if (len(keys) < 2) :
                continue
            a = np.array([base[k] for k in keys])
            b = np.array([cand[k] for k in keys])
            summary = paired_summary(a, b, n_boot, seed)
            diff = b - a
            rows.append({"comparison" : f"{candidate}-{baseline}", "candidate" : candidate, "baseline" : baseline,
                         "metric" : metric, **summary,
                         "harm_rate" : float(np.mean(diff > harm_px)) if metric.endswith("_px") else None})
    for metric in {r["metric"] for r in rows} :
        mine = [r for r in rows if r["metric"] == metric]
        adjusted = holm({r["comparison"] : r.get("wilcoxon_p") for r in mine})
        for r in mine :
            r["wilcoxon_p_holm"] = adjusted[r["comparison"]]
    return rows


def write_rows(rows : list[dict], out : str | Path) -> Path :
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["comparison", "candidate", "baseline", "metric", "n", "baseline_mean", "candidate_mean", "diff_mean",
              "diff_median", "diff_mean_ci", "diff_median_ci", "candidate_better", "ties", "harm_rate", "wilcoxon_p",
              "wilcoxon_p_holm", "ttest_p"]
    with out.open("w", newline="", encoding="utf-8") as handle :
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows :
            writer.writerow({k : (json.dumps(v) if isinstance(v, tuple) else v) for k, v in row.items()})
    return out


def main() -> int :
    parser = argparse.ArgumentParser(description="Paired E7 comparisons from shared evaluation runs")
    parser.add_argument("--eval", action="append", required=True, help="VARIANT=path/to/runs/evaluation/<id>")
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    config = load_axisrefine_config(args.config)
    tables = {}
    for item in args.eval :
        name, _, path = item.partition("=")
        if (not path) :
            raise SystemExit(f"Expected VARIANT=path, got {item!r}")
        tables[name] = read_metrics(path)
    rows = compare(tables, config["comparisons"], config["harm_threshold_px"])
    print("Wrote", write_rows(rows, args.out), f"({len(rows)} rows)")
    return 0


if (__name__ == "__main__") :
    raise SystemExit(main())
