# experiments/pipeline.py
"""Stages E0-E6 on the UVDoc Benchmark, called cell by cell from the Colab notebook.

Every stage is resumable: predictions are saved per (condition, model,
transform, sample) and measurements are appended per row, so a disconnected
Colab session continues where it stopped. GPU is used only for the networks;
all metric computations run on CPU.
"""

import csv
import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np

from data.manifests import load_records, manifest_path
from data.paths import PathResolver
from evaluation.protocols import uvdoc as uvdoc_protocol

from .common import ExperimentRun, as_float, load_experiment_config, sha256_file, write_json
from .ensemble import axis_composite, combine, dense_map
from .linescore import LineScorer
from .maps import FAMILIES, MapStore, NativeMap, metric_map
from .predictors import Predictor, predict_canonical


BENCH = "dataset/UVDoc/UVDoc_benchmark"
SAMPLE_FIELDS = ("sample_id", "model_id", "variant", "condition", "horizontal", "vertical", "mean",
                 "h_valid", "v_valid", "h_missing", "v_missing")
LINE_FIELDS = ("sample_id", "model_id", "variant", "condition", "direction", "position", "value")


# --------------------------------------------------------------------------- context


@dataclass
class Context :
    root : Path
    run : ExperimentRun
    config : dict
    resolver : PathResolver
    records : list
    store : MapStore
    uvdoc_source : Path | None = None

    @property
    def models(self) -> list[str] :
        return list(self.config["models"])

    def log(self, message : str) -> None :
        print(message, flush=True)


def open_context(root : str | Path, run_dir : str | Path, config : dict | None = None,
                 uvdoc_source : str | Path | None = None) -> Context :
    root = Path(root).resolve()
    config = config or load_experiment_config()
    unknown = set(config["models"]) - set(FAMILIES)
    if (unknown) :
        raise ValueError(f"Unknown models in config: {sorted(unknown)}")
    records = load_records(config["dataset"], root, variant=config.get("variant"))
    wanted = config.get("sample_ids")
    if (wanted) :
        records = [r for r in records if r.sample_id in set(wanted)]
        if (len(records) != len(set(wanted))) :
            raise ValueError("Some configured sample_ids are not in the manifest")
    run = ExperimentRun(run_dir, config, root=root,
                        extra={"manifest_sha256" : sha256_file(manifest_path(config["dataset"], root)),
                               "n_records" : len(records)})
    return Context(root, run, config, PathResolver(root), records, MapStore(run.dir / "maps"),
                   Path(uvdoc_source) if uvdoc_source else None)


def _bench_path(ctx : Context, folder : str, sample_id : str, suffix : str = ".png") -> Path :
    return ctx.resolver.resolve(f"{BENCH}/{folder}/{sample_id}{suffix}")


def read_rgb(path : Path) -> np.ndarray :
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if (bgr is None) :
        raise ValueError(f"Cannot decode {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def uvmap_for(ctx : Context, record) -> np.ndarray :
    return uvdoc_protocol.load_uvmap(record, ctx.resolver)


def scorer_for(ctx : Context, record) -> LineScorer :
    cache = ctx.run.dir / "cache/stripes" / f"{record.sample_id}.npz"
    uv = None if cache.is_file() else uvmap_for(ctx, record)
    return LineScorer(uv, cache_path=cache, chunk_size=ctx.config["line_metric"].get("chunk_size", 10))


def _score_rows(scorer : LineScorer, bm : np.ndarray, base : dict) -> tuple[dict, list[dict]] :
    lines, summary = scorer.score(bm)
    h, v = summary["horizontal"], summary["vertical"]
    sample = {**base, "horizontal" : h, "vertical" : v, "mean" : (h + v) / 2 if h is not None and v is not None else None,
              "h_valid" : summary["horizontal_valid_lines"], "v_valid" : summary["vertical_valid_lines"],
              "h_missing" : summary["horizontal_missing_lines"], "v_missing" : summary["vertical_missing_lines"]}
    return sample, [{**base, "direction" : l["direction"], "position" : l["position"], "value" : l["value"]} for l in lines]


def _record_scores(ctx : Context, table : str, scorer : LineScorer, bm : np.ndarray, base : dict) -> dict :
    sample, lines = _score_rows(scorer, bm, base)
    ctx.run.append_rows(f"{table}_lines", lines, LINE_FIELDS)
    ctx.run.append_rows(f"{table}_samples", [sample], SAMPLE_FIELDS)
    return sample


# --------------------------------------------------------------------------- predictions


def predict_condition(ctx : Context, predictor : Predictor, condition : str = "original",
                      transforms : Iterable[str] = ("identity",),
                      image_fn : Callable[[Any, Predictor], np.ndarray] | None = None) -> dict :
    """Save canonical native maps for every record x transform not yet stored."""
    transforms = list(transforms)
    counts = {"predicted" : 0, "skipped" : 0}
    for index, record in enumerate(ctx.records, start=1) :
        todo = [t for t in transforms if not ctx.store.exists(condition, predictor.model_id, t, record.sample_id)]
        counts["skipped"] += len(transforms) - len(todo)
        if (not todo) :
            continue
        if (image_fn is not None) :
            rgb = image_fn(record, predictor)
        else :
            rgb = predictor.decode(ctx.resolver.resolve(record.input_path))
        source_size = (rgb.shape[1], rgb.shape[0])
        for transform in todo :
            grid, info = predict_canonical(predictor, rgb, transform)
            ctx.store.save(NativeMap(predictor.model_id, transform, condition, record.sample_id, grid, source_size, info))
            counts["predicted"] += 1
        if (index % 10 == 0) :
            ctx.log(f"  {predictor.model_id} [{condition}] {index}/{len(ctx.records)}")
    return counts


def load_native(ctx : Context, condition : str, model_id : str, transform : str, sample_id : str) -> NativeMap | None :
    if (not ctx.store.exists(condition, model_id, transform, sample_id)) :
        return None
    return ctx.store.load(condition, model_id, transform, sample_id)


# --------------------------------------------------------------------------- E0a + E1 scoring


def _e1_variants(ctx : Context, natives : dict[str, NativeMap]) -> list[tuple[str, Callable[[], np.ndarray]]] :
    cfg = ctx.config["e1"]
    dense_cache : dict[str, np.ndarray] = {}

    def dense(t : str) -> np.ndarray :
        if (t not in dense_cache) :
            dense_cache[t] = dense_map(natives[t])
        return dense_cache[t]

    variants = []
    for t in cfg["transforms"] :
        if (t in natives) :
            variants.append((f"tta:{t}", lambda t=t : metric_map(natives[t])))
    if ("identity" in natives and natives["identity"].family == "uvdoc_grid") :
        # Control: ensembles use dense maps; this isolates the extra interpolation for UVDoc.
        variants.append(("dense:identity", lambda : dense("identity")))
    for name, spec in cfg["ensembles"].items() :
        if (spec["how"] == "axis_composite") :
            if (spec["x_from"] in natives and spec["y_from"] in natives) :
                variants.append((f"ens:{name}", lambda s=spec : axis_composite(dense(s["x_from"]), dense(s["y_from"]))))
        elif (all(t in natives for t in spec["transforms"])) :
            variants.append((f"ens:{name}", lambda s=spec : combine([dense(t) for t in s["transforms"]], s["how"])))
    return variants


def score_e1(ctx : Context, models : list[str] | None = None) -> dict :
    """Score every TTA map, every ensemble and the cross-model ensembles (CPU)."""
    models = models or ctx.models
    done = ctx.run.done_keys("e1_samples", ("sample_id", "model_id", "variant"))
    counts = {"scored" : 0, "missing_predictions" : 0}
    for index, record in enumerate(ctx.records, start=1) :
        sid = record.sample_id
        scorer = None
        identity_dense = []
        for model_id in models :
            natives = {t : n for t in ctx.config["e1"]["transforms"]
                       if (n := load_native(ctx, "original", model_id, t, sid)) is not None}
            if ("identity" not in natives) :
                counts["missing_predictions"] += 1
                continue
            identity_dense.append(natives["identity"])
            for name, make in _e1_variants(ctx, natives) :
                if ((sid, model_id, name) in done) :
                    continue
                scorer = scorer or scorer_for(ctx, record)
                _record_scores(ctx, "e1", scorer, make(), {"sample_id" : sid, "model_id" : model_id,
                                                          "variant" : name, "condition" : "original"})
                counts["scored"] += 1
        if (len(identity_dense) >= 2) :
            maps = None
            for how in ctx.config["e1"]["cross_model"] :
                name = f"xmodel:{how}"
                if ((sid, "cross_model", name) in done) :
                    continue
                maps = maps or [dense_map(n) for n in identity_dense]
                scorer = scorer or scorer_for(ctx, record)
                _record_scores(ctx, "e1", scorer, combine(maps, how), {"sample_id" : sid, "model_id" : "cross_model",
                                                                       "variant" : name, "condition" : "original"})
                counts["scored"] += 1
        if (index % 5 == 0) :
            ctx.log(f"  E1 scoring {index}/{len(ctx.records)}")
    return counts


def e1_variant_map(ctx : Context, sample_id : str, model_id : str, variant : str) -> np.ndarray :
    """Rebuild the map behind one e1 row (used for official parity of non-identity maps)."""
    if (model_id == "cross_model") :
        natives = [load_native(ctx, "original", m, "identity", sample_id) for m in ctx.models]
        return combine([dense_map(n) for n in natives if n is not None], variant.split(":")[1])
    natives = {t : n for t in ctx.config["e1"]["transforms"]
               if (n := load_native(ctx, "original", model_id, t, sample_id)) is not None}
    for name, make in _e1_variants(ctx, natives) :
        if (name == variant) :
            return make()
    raise KeyError(f"No map for {sample_id}/{model_id}/{variant}")


PARITY_FIELDS = ("sample_id", "model_id", "variant", "status", "reason", "max_abs", "differing_lines",
                 "worst_line", "placement_mismatches")


def official_parity(ctx : Context, combos : list[tuple[str, str]], sample_ids : list[str] | None = None) -> list[dict] :
    """Independent official-code check (shared verify_official_line_parity) for chosen maps."""
    if (ctx.uvdoc_source is None) :
        raise ValueError("official_parity needs the pinned UVDoc checkout (uvdoc_source)")
    sample_ids = sample_ids or ctx.config["parity_sample_ids"]
    done = ctx.run.done_keys("e0_parity", ("sample_id", "model_id", "variant"))
    lines = {}
    for row in ctx.run.read_rows("e1_lines") :
        if (row["sample_id"] in sample_ids) :
            lines.setdefault((row["sample_id"], row["model_id"], row["variant"]), []).append(
                {"direction" : row["direction"], "position" : int(row["position"]), "value" : as_float(row["value"])})
    results = []
    for sid in sample_ids :
        for model_id, variant in combos :
            if ((sid, model_id, variant) in done or (sid, model_id, variant) not in lines) :
                continue
            bm = e1_variant_map(ctx, sid, model_id, variant)
            parity = uvdoc_protocol.verify_official_line_parity(ctx.uvdoc_source, ctx.root / BENCH, sid, bm,
                                                                lines[(sid, model_id, variant)])
            row = {"sample_id" : sid, "model_id" : model_id, "variant" : variant, **parity}
            ctx.run.append_rows("e0_parity", [row], PARITY_FIELDS)
            results.append(row)
    return results


def regression_vs_stage4(ctx : Context, comparison_per_sample_csv : str | Path) -> list[dict] :
    """Identity scores must equal the verified Stage 4 per-sample values exactly."""
    with Path(comparison_per_sample_csv).open(encoding="utf-8", newline="") as handle :
        rows = list(csv.reader(handle))
    metrics, methods = rows[0][1:], rows[1][1:]
    stage4 = {}
    for row in rows[3:] :
        sid = row[0].rsplit("_", 1)[-1]
        for metric, method, value in zip(metrics, methods, row[1:]) :
            stage4[(sid, method, metric)] = as_float(value)
    ours = {(r["sample_id"], r["model_id"]) : r for r in ctx.run.read_rows("e1_samples") if r["variant"] == "tta:identity"}
    out = []
    for method in sorted(set(methods)) :
        diffs = []
        for (sid, model_id), row in ours.items() :
            if (model_id != method) :
                continue
            for metric, column in (("horizontal_line_std_px", "horizontal"), ("vertical_line_std_px", "vertical")) :
                expected = stage4.get((sid, method, metric))
                if (expected is not None and as_float(row[column]) is not None) :
                    diffs.append(abs(as_float(row[column]) - expected))
        # Same session: exact. A new Colab session may pick other cuDNN kernels, so a
        # few-ulp change in the network output can move a line score slightly.
        status = ("NOT_COMPARED" if not diffs else "PASS" if max(diffs) == 0 else
                  "DIFFERS_LE_0.01PX" if max(diffs) <= 0.01 else "DIFFERS")
        out.append({"model_id" : method, "n_values" : len(diffs), "max_abs_diff" : max(diffs) if diffs else None,
                    "status" : status})
    ctx.run.write_table("e0_stage4_regression", out, ("model_id", "n_values", "max_abs_diff", "status"))
    return out


# --------------------------------------------------------------------------- table helpers for analysis


def sample_table(ctx : Context, table : str) -> dict[tuple[str, str], dict[str, dict[str, float | None]]] :
    """{(model_id, variant): {sample_id: {horizontal, vertical, mean}}}."""
    out : dict = {}
    for row in ctx.run.read_rows(table) :
        key = (row["model_id"], row["variant"] if "variant" in row else row["condition"])
        out.setdefault(key, {})[row["sample_id"]] = {m : as_float(row[m]) for m in ("horizontal", "vertical", "mean")}
    return out


def _paired(base : dict, cand : dict, metric : str, n_boot : int, seed : int) -> dict :
    from .stats import paired_summary
    ids = sorted(set(base) & set(cand))
    return paired_summary([base[i][metric] for i in ids], [cand[i][metric] for i in ids], n_boot, seed)


SUMMARY_FIELDS = ("model_id", "variant", "metric", "n", "baseline_mean", "candidate_mean", "diff_mean",
                  "diff_mean_ci", "diff_median", "diff_median_ci", "candidate_better", "wilcoxon_p",
                  "wilcoxon_p_holm", "ttest_p", "note")


def analyze_e1(ctx : Context, n_boot : int = 10000) -> list[dict] :
    from .stats import holm
    table = sample_table(ctx, "e1_samples")
    seed = ctx.config.get("bootstrap_seed", 0)
    rows = []
    for model_id in ctx.models :
        base = table.get((model_id, "tta:identity"))
        if (not base) :
            continue
        candidates = sorted(v for (m, v) in table if m == model_id and v != "tta:identity")
        oracle = {}
        tta = [v for v in candidates if v.startswith("tta:")] + ["tta:identity"]
        for sid in base :
            options = [table[(model_id, v)][sid]["mean"] for v in tta
                       if sid in table.get((model_id, v), {}) and table[(model_id, v)][sid]["mean"] is not None]
            best = min(options) if options else None
            oracle[sid] = {"horizontal" : None, "vertical" : None, "mean" : best}
        for metric in ("horizontal", "vertical", "mean") :
            block = []
            for variant in candidates :
                block.append({"model_id" : model_id, "variant" : variant, "metric" : metric,
                              **_paired(base, table[(model_id, variant)], metric, n_boot, seed)})
            if (metric == "mean") :
                block.append({"model_id" : model_id, "variant" : "oracle:best_tta", "metric" : metric,
                              "note" : "uses ground truth to choose; an upper bound, not a method",
                              **_paired(base, oracle, metric, n_boot, seed)})
            adjusted = holm({r["variant"] : r.get("wilcoxon_p") for r in block if not r["variant"].startswith("oracle")})
            for r in block :
                r["wilcoxon_p_holm"] = adjusted.get(r["variant"])
            rows.extend(block)
    for variant in sorted(v for (m, v) in table if m == "cross_model") :
        for model_id in ctx.models :
            base = table.get((model_id, "tta:identity"))
            if (base) :
                for metric in ("horizontal", "vertical", "mean") :
                    rows.append({"model_id" : "cross_model", "variant" : f"{variant} vs {model_id}", "metric" : metric,
                                 **_paired(base, table[("cross_model", variant)], metric, n_boot, seed)})
    ctx.run.write_table("e1_summary", rows, SUMMARY_FIELDS)
    return rows


# --------------------------------------------------------------------------- E2 uncertainty


E2_FIELDS = ("sample_id", "set", "target_model", "target_variant", "direction", "position", "u", "error", "boundary")
E2_SAMPLE_FIELDS = ("sample_id", "set", "target_model", "target_variant", "mean_u", "error")


def run_e2(ctx : Context) -> dict :
    from .uncertainty import boundary_baseline, dispersion, per_line_uncertainty
    errors = {}
    for row in ctx.run.read_rows("e1_lines") :
        errors[(row["sample_id"], row["model_id"], row["variant"], row["direction"], int(row["position"]))] = as_float(row["value"])
    sample_err = {(r["sample_id"], r["model_id"], r["variant"]) : as_float(r["mean"]) for r in ctx.run.read_rows("e1_samples")}
    done = {k[:2] for k in ctx.run.done_keys("e2_samples", ("sample_id", "set"))}
    transforms = ctx.config["e1"]["transforms"]
    counts = {"samples" : 0}
    for record in ctx.records :
        sid = record.sample_id
        sets : dict[str, tuple[list[np.ndarray], list[tuple[str, str]]]] = {}
        identity = {}
        for model_id in ctx.models :
            natives = [load_native(ctx, "original", model_id, t, sid) for t in transforms]
            natives = [n for n in natives if n is not None]
            if (len(natives) == len(transforms)) :
                sets[f"tta6:{model_id}"] = (natives, [(model_id, "tta:identity"), (model_id, "ens:tta6_mean")])
            if (natives and natives[0].transform == "identity") :
                identity[model_id] = natives[0]
        if (len(identity) >= 2) :
            sets["cross_model"] = (list(identity.values()),
                                   [(m, "tta:identity") for m in identity] + [("cross_model", "xmodel:mean")])
        for name, (natives, targets) in sets.items() :
            if ((sid, name) in done) :
                continue
            maps = [dense_map(n) for n in natives]
            u_map = dispersion(maps, natives[0].source_size)
            per_line = per_line_uncertainty(u_map)
            line_rows, sample_rows = [], []
            for model_id, variant in targets :
                for line in per_line :
                    err = errors.get((sid, model_id, variant, line["direction"], line["position"]))
                    line_rows.append({"sample_id" : sid, "set" : name, "target_model" : model_id, "target_variant" : variant,
                                      **line, "error" : err, "boundary" : boundary_baseline(line["position"])})
                sample_rows.append({"sample_id" : sid, "set" : name, "target_model" : model_id, "target_variant" : variant,
                                    "mean_u" : float(u_map.mean()), "error" : sample_err.get((sid, model_id, variant))})
            ctx.run.append_rows("e2_lines", line_rows, E2_FIELDS)
            ctx.run.append_rows("e2_samples", sample_rows, E2_SAMPLE_FIELDS)
        counts["samples"] += 1
    return counts


E2_SUMMARY_FIELDS = ("set", "target_model", "target_variant", "n_samples", "n_lines", "pooled_spearman", "pooled_ci",
                     "within_sample_mean_spearman", "boundary_pooled_spearman", "ause_uncertainty", "ause_boundary",
                     "ause_random", "consensus_failure_rate", "per_sample_spearman", "per_sample_ci", "meets_success")


def analyze_e2(ctx : Context) -> list[dict] :
    from .stats import bootstrap_ci, cluster_bootstrap_spearman, sparsification, spearman
    cfg = ctx.config["e2"]
    fractions = cfg["sparsification_fractions"]
    groups : dict = {}
    for row in ctx.run.read_rows("e2_lines") :
        groups.setdefault((row["set"], row["target_model"], row["target_variant"]), []).append(row)
    samples : dict = {}
    for row in ctx.run.read_rows("e2_samples") :
        samples.setdefault((row["set"], row["target_model"], row["target_variant"]), []).append(row)
    out = []
    rng = np.random.default_rng(ctx.config.get("bootstrap_seed", 0))
    for key, rows in sorted(groups.items()) :
        sid = np.array([r["sample_id"] for r in rows])
        u = np.array([as_float(r["u"]) if as_float(r["u"]) is not None else np.nan for r in rows])
        e = np.array([as_float(r["error"]) if as_float(r["error"]) is not None else np.nan for r in rows])
        b = np.array([float(r["boundary"]) for r in rows])
        corr = cluster_bootstrap_spearman(sid, u, e, n_boot=min(cfg["bootstrap"], 2000), seed=0)
        boundary = cluster_bootstrap_spearman(sid, b, e, n_boot=200, seed=0)
        sp_u, sp_b = sparsification(e, u, fractions), sparsification(e, b, fractions)
        sp_r = sparsification(e, rng.random(len(e)), fractions)
        ok = np.isfinite(u) & np.isfinite(e)
        consensus = float(np.mean((e[ok] >= np.quantile(e[ok], 0.75)) & (u[ok] <= np.median(u[ok])))) if ok.any() else None
        srows = samples.get(key, [])
        mu = np.array([as_float(r["mean_u"]) for r in srows], dtype=float)
        se = np.array([as_float(r["error"]) if as_float(r["error"]) is not None else np.nan for r in srows], dtype=float)
        per_sample = spearman(mu, se)
        keep = np.isfinite(mu) & np.isfinite(se)
        def rho_or_nan(s : np.ndarray) -> float :
            value = spearman(s[:, 0], s[:, 1])
            return np.nan if value is None else value

        ci = bootstrap_ci(np.stack([mu[keep], se[keep]], axis=1),
                          lambda x, axis : np.array([rho_or_nan(s) for s in x]),
                          n_boot=1000) if keep.sum() >= 5 else (None, None)
        out.append({"set" : key[0], "target_model" : key[1], "target_variant" : key[2], "n_samples" : corr["n_samples"],
                    "n_lines" : corr["n_lines"], "pooled_spearman" : corr["pooled_spearman"], "pooled_ci" : corr["pooled_ci"],
                    "within_sample_mean_spearman" : corr["within_sample_mean_spearman"],
                    "boundary_pooled_spearman" : boundary["pooled_spearman"], "ause_uncertainty" : sp_u["ause"],
                    "ause_boundary" : sp_b["ause"], "ause_random" : sp_r["ause"], "consensus_failure_rate" : consensus,
                    "per_sample_spearman" : per_sample, "per_sample_ci" : ci,
                    "meets_success" : (corr["pooled_spearman"] or 0) >= cfg["success"]["per_line_spearman"] and
                                      sp_u["ause"] is not None and sp_b["ause"] is not None and sp_u["ause"] < sp_b["ause"]})
        write_json(ctx.run.path("e2", "sparsification", f"{key[0]}__{key[1]}__{key[2]}.json".replace(":", "-")),
                   {"uncertainty" : sp_u, "boundary" : sp_b, "random" : sp_r})
    ctx.run.write_table("e2_summary", out, E2_SUMMARY_FIELDS)
    return out


def occlusion_condition(fraction : float, seed : int) -> str :
    return f"occl{int(round(fraction * 100)):02d}s{seed}"


def occlusion_image_fn(ctx : Context, fraction : float, seed : int) -> Callable :
    """image_fn for predict_condition; the rectangle depends only on (sample, fraction, seed)."""
    from .uncertainty import apply_occlusion, document_mask_from_uv, occlusion_rectangle
    fill = ctx.config["e2"]["occlusion"]["fill"]
    condition = occlusion_condition(fraction, seed)

    def image_fn(record, predictor : Predictor) -> np.ndarray :
        rgb = predictor.decode(ctx.resolver.resolve(record.input_path))
        meta = ctx.run.path("e2", "occlusion", condition, f"{record.sample_id}.json")
        if (meta.is_file()) :
            rect = tuple(json.loads(meta.read_text())["rect"])
            mask = document_mask_from_uv(uvmap_for(ctx, record), (rgb.shape[1], rgb.shape[0]))
        else :
            mask = document_mask_from_uv(uvmap_for(ctx, record), (rgb.shape[1], rgb.shape[0]))
            rect = occlusion_rectangle(mask, fraction, seed * 1000003 + zlib.crc32(record.sample_id.encode()))
            write_json(meta, {"rect" : list(rect), "fraction" : fraction, "seed" : seed,
                              "covered_document_fraction" : float(mask[rect[1]:rect[3], rect[0]:rect[2]].sum() / mask.sum())})
        return apply_occlusion(rgb, rect, mask, fill)

    return image_fn


OCC_FIELDS = ("sample_id", "condition", "u_inside_occluded", "u_inside_original", "u_outside_occluded",
              "u_outside_original", "inside_fraction") + tuple(
              f"shift_{part}_{m}" for m in ("doctr_geotr_official", "docgeonet_official", "uvdoc_official")
              for part in ("inside", "outside"))


def score_e2_occlusion(ctx : Context) -> dict :
    from .uncertainty import dispersion, region_split
    from .maps import to_pixels
    occ = ctx.config["e2"]["occlusion"]
    done_scores = ctx.run.done_keys("e2occ_samples", ("sample_id", "model_id", "condition"))
    done_regions = ctx.run.done_keys("e2occ_regions", ("sample_id", "condition"))
    for record in ctx.records :
        sid = record.sample_id
        scorer = None
        originals = {m : load_native(ctx, "original", m, "identity", sid) for m in ctx.models}
        for fraction in occ["fractions"] :
            for seed in occ["seeds"] :
                condition = occlusion_condition(fraction, seed)
                occluded = {m : load_native(ctx, condition, m, "identity", sid) for m in ctx.models}
                for model_id, native in occluded.items() :
                    if (native is not None and (sid, model_id, condition) not in done_scores) :
                        scorer = scorer or scorer_for(ctx, record)
                        _record_scores(ctx, "e2occ", scorer, metric_map(native),
                                       {"sample_id" : sid, "model_id" : model_id, "variant" : "tta:identity",
                                        "condition" : condition})
                present = [m for m in ctx.models if occluded[m] is not None and originals[m] is not None]
                if (len(present) < 2 or (sid, condition) in done_regions) :
                    continue
                meta = json.loads(ctx.run.path("e2", "occlusion", condition, f"{sid}.json").read_text())
                size = occluded[present[0]].source_size
                occ_maps = [dense_map(occluded[m]) for m in present]
                org_maps = [dense_map(originals[m]) for m in present]
                inside = region_split(combine(occ_maps, "mean"), tuple(meta["rect"]), size)
                u_occ, u_org = dispersion(occ_maps, size), dispersion(org_maps, size)
                row = {"sample_id" : sid, "condition" : condition, "inside_fraction" : float(inside.mean())}
                for name, field in (("inside", inside), ("outside", ~inside)) :
                    row[f"u_{name}_occluded"] = float(u_occ[field].mean()) if field.any() else None
                    row[f"u_{name}_original"] = float(u_org[field].mean()) if field.any() else None
                for m, a, b in zip(present, occ_maps, org_maps) :
                    shift = np.linalg.norm(to_pixels(a, *size) - to_pixels(b, *size), axis=-1)
                    row[f"shift_inside_{m}"] = float(shift[inside].mean()) if inside.any() else None
                    row[f"shift_outside_{m}"] = float(shift[~inside].mean()) if (~inside).any() else None
                ctx.run.append_rows("e2occ_regions", [row], OCC_FIELDS)
    return {"done" : True}


# --------------------------------------------------------------------------- E3 Jacobian


E3_FIELDS = ("sample_id", "model_id", "variant", "foldover_fraction", "sdlogj", "mean_logdet", "anisotropy_p50",
             "anisotropy_p95", "out_of_bounds_fraction", "line_mean", "repaired_line_mean", "repaired_horizontal",
             "repaired_vertical", "repair_iterations", "repair_changed_fraction", "repaired_foldover_fraction")
E3_LINE_FIELDS = ("sample_id", "model_id", "direction", "position", "abs_logdet", "fold_fraction", "error")


def gt_map_for(ctx : Context, record) -> np.ndarray :
    from .jacobian import gt_backward_map
    cache = ctx.run.dir / "cache/gt" / f"{record.sample_id}.npz"
    if (cache.is_file()) :
        with np.load(cache) as data :
            return data["bm"]
    cfg = ctx.config["e3"]["gt_map"]
    bm = gt_backward_map(uvmap_for(ctx, record), cfg["size"], cfg["size"], cfg["stride"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, bm=bm)
    return bm


def run_e3(ctx : Context, extra_variants : tuple[str, ...] = ("ens:axis_rot90", "ens:tta6_mean")) -> dict :
    from .jacobian import jacobian_stats, per_line_jacobian, repair_foldover
    cfg = ctx.config["e3"]
    line_err = {}
    for row in ctx.run.read_rows("e1_lines") :
        if (row["variant"] == "tta:identity") :
            line_err[(row["sample_id"], row["model_id"], row["direction"], int(row["position"]))] = as_float(row["value"])
    sample_err = {(r["sample_id"], r["model_id"], r["variant"]) : as_float(r["mean"]) for r in ctx.run.read_rows("e1_samples")}
    done = ctx.run.done_keys("e3_maps", ("sample_id", "model_id", "variant"))
    for index, record in enumerate(ctx.records, start=1) :
        sid = record.sample_id
        scorer = None
        jobs = [("ground_truth", "gt", lambda : gt_map_for(ctx, record))]
        for model_id in ctx.models :
            jobs.append((model_id, "tta:identity", lambda m=model_id : e1_variant_map(ctx, sid, m, "tta:identity")))
            for variant in extra_variants :
                jobs.append((model_id, variant, lambda m=model_id, v=variant : e1_variant_map(ctx, sid, m, v)))
        for model_id, variant, make in jobs :
            if ((sid, model_id, variant) in done) :
                continue
            try :
                bm = make()
            except (KeyError, FileNotFoundError, AttributeError) :
                continue
            stats = jacobian_stats(bm, cfg["analysis_size"])
            row = {"sample_id" : sid, "model_id" : model_id, "variant" : variant, **stats,
                   "line_mean" : sample_err.get((sid, model_id, variant))}
            if (model_id == "ground_truth") :
                scorer = scorer or scorer_for(ctx, record)
                sample, _ = _score_rows(scorer, bm, {"sample_id" : sid, "model_id" : "ground_truth",
                                                     "variant" : "gt", "condition" : "original"})
                row["line_mean"] = sample["mean"]
            if (stats["foldover_fraction"] > 0 and model_id != "ground_truth") :
                repaired, info = repair_foldover(bm, **cfg["repair"])
                scorer = scorer or scorer_for(ctx, record)
                sample, _ = _score_rows(scorer, repaired, {"sample_id" : sid, "model_id" : model_id,
                                                           "variant" : variant, "condition" : "repaired"})
                row.update({"repaired_line_mean" : sample["mean"], "repaired_horizontal" : sample["horizontal"],
                            "repaired_vertical" : sample["vertical"], "repair_iterations" : info["iterations"],
                            "repair_changed_fraction" : info["changed_fraction"],
                            "repaired_foldover_fraction" : jacobian_stats(repaired, cfg["analysis_size"])["foldover_fraction"]})
            ctx.run.append_rows("e3_maps", [row], E3_FIELDS)
            if (variant == "tta:identity") :
                lines = per_line_jacobian(bm, uvdoc_protocol.LINE_POSITIONS)
                ctx.run.append_rows("e3_lines", [{"sample_id" : sid, "model_id" : model_id, **l,
                                                  "error" : line_err.get((sid, model_id, l["direction"], l["position"]))}
                                                 for l in lines], E3_LINE_FIELDS)
        if (index % 10 == 0) :
            ctx.log(f"  E3 {index}/{len(ctx.records)}")
    return {"done" : True}


# --------------------------------------------------------------------------- E4 resampling / OCR


E4_FIELDS = ("sample_id", "model_id", "variant", "sampler", "status", "cer", "chars_reference", "chars_hypothesis",
             "line_mean", "line_horizontal", "line_vertical")


def run_e4(ctx : Context, models : list[str] | None = None) -> dict :
    from .resampling import cer, normalize_text, ocr_text, render_with_map, variant_map
    cfg = ctx.config["e4"]
    models = models or ctx.models
    wanted = set(cfg["sample_ids"] or [r.sample_id for r in ctx.records])
    reference_cache = {r["sample_id"] : r["text"] for r in ctx.run.read_rows("e4_reference")}
    done = ctx.run.done_keys("e4_cer", ("sample_id", "model_id", "variant", "sampler"))
    ocr = cfg["ocr"]
    for index, record in enumerate([r for r in ctx.records if r.sample_id in wanted], start=1) :
        sid = record.sample_id
        if (sid not in reference_cache) :
            text = normalize_text(ocr_text(read_rgb(_bench_path(ctx, "texture_sample", sid)), ocr["lang"], ocr["psm"]))
            ctx.run.append_rows("e4_reference", [{"sample_id" : sid, "text" : text}], ("sample_id", "text"))
            reference_cache[sid] = text
        reference = reference_cache[sid]
        texture = read_rgb(_bench_path(ctx, "warped_textures", sid))
        scorer = None
        jobs = []
        for model_id in models :
            native = load_native(ctx, "original", model_id, "identity", sid)
            if (native is None) :
                continue
            for name, variant in cfg["variants"].items() :
                jobs.append((model_id, name, variant["sampler"], lambda n=native, v=variant : variant_map(n, v),
                             variant["upsample"] != "official" or variant["blur"] != "official"))
        for sampler in cfg["gt_samplers"] :
            jobs.append(("ground_truth", "gt", sampler, lambda : gt_map_for(ctx, record), False))
        for model_id, name, sampler, make, changes_geometry in jobs :
            if ((sid, model_id, name, sampler) in done) :
                continue
            bm = make()
            row = {"sample_id" : sid, "model_id" : model_id, "variant" : name, "sampler" : sampler,
                   "chars_reference" : len(reference)}
            if (bm is None) :
                ctx.run.append_rows("e4_cer", [{**row, "status" : "NOT_APPLICABLE"}], E4_FIELDS)
                continue
            hypothesis = normalize_text(ocr_text(render_with_map(texture, bm, sampler), ocr["lang"], ocr["psm"]))
            row.update({"status" : "OK", "cer" : cer(reference, hypothesis), "chars_hypothesis" : len(hypothesis)})
            if (changes_geometry) :
                scorer = scorer or scorer_for(ctx, record)
                sample, _ = _score_rows(scorer, bm, {"sample_id" : sid, "model_id" : model_id, "variant" : name,
                                                     "condition" : "original"})
                row.update({"line_mean" : sample["mean"], "line_horizontal" : sample["horizontal"],
                            "line_vertical" : sample["vertical"]})
            ctx.run.append_rows("e4_cer", [row], E4_FIELDS)
        if (index % 5 == 0) :
            ctx.log(f"  E4 {index}/{len(wanted)}")
    return {"done" : True}


# --------------------------------------------------------------------------- E5 texture swap


E5_INPUT_FIELDS = ("sample_id", "texture", "document_pixels", "shading_p05", "shading_p95", "mae_vs_photo_in_document",
                   "rewarp_mae_vs_warped_texture")


def synthesize_e5(ctx : Context) -> dict :
    from .texture_swap import make_texture, synthesize, warp_with_uv
    cfg = ctx.config["e5"]
    done = ctx.run.done_keys("e5_inputs", ("sample_id", "texture"))
    for index, record in enumerate(ctx.records, start=1) :
        sid = record.sample_id
        todo = [t for t in cfg["textures"] if (sid, t) not in done]
        if (not todo) :
            continue
        photo = read_rgb(ctx.resolver.resolve(record.input_path))
        uv = uvmap_for(ctx, record)
        warped_ref = read_rgb(_bench_path(ctx, "warped_textures", sid))
        flat = read_rgb(_bench_path(ctx, "texture_sample", sid))
        rewarp, valid = warp_with_uv(flat, uv)
        ref_small = cv2.resize(warped_ref, (rewarp.shape[1], rewarp.shape[0])).astype(np.float32) / 255.0
        rewarp_mae = float(np.abs(rewarp[valid] - ref_small[valid]).mean() * 255) if valid.any() else None
        for texture in todo :
            image, info = synthesize(photo, uv, warped_ref, make_texture(texture, flat, cfg["seed"]), cfg["shading_sigma"])
            target = ctx.run.path("e5", "inputs", texture, f"{sid}.png")
            if (not cv2.imwrite(str(target), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))) :
                raise OSError(f"Could not write {target}")
            ctx.run.append_rows("e5_inputs", [{"sample_id" : sid, "texture" : texture, **info,
                                               "rewarp_mae_vs_warped_texture" : rewarp_mae}], E5_INPUT_FIELDS)
        if (index % 10 == 0) :
            ctx.log(f"  E5 synthesis {index}/{len(ctx.records)}")
    return {"done" : True}


def e5_image_fn(ctx : Context, texture : str) -> Callable :
    def image_fn(record, predictor : Predictor) -> np.ndarray :
        return predictor.decode(ctx.run.dir / "e5" / "inputs" / texture / f"{record.sample_id}.png")
    return image_fn


def score_e5(ctx : Context) -> dict :
    cfg = ctx.config["e5"]
    done = ctx.run.done_keys("e5_samples", ("sample_id", "model_id", "condition", "variant"))
    for record in ctx.records :
        sid = record.sample_id
        scorer = None
        for texture in cfg["textures"] :
            condition = f"tex_{texture}"
            for model_id in ctx.models :
                for transform in cfg["transforms"] :
                    native = load_native(ctx, condition, model_id, transform, sid)
                    variant = f"tta:{transform}"
                    if (native is None or (sid, model_id, condition, variant) in done) :
                        continue
                    scorer = scorer or scorer_for(ctx, record)
                    _record_scores(ctx, "e5", scorer, metric_map(native), {"sample_id" : sid, "model_id" : model_id,
                                                                          "variant" : variant, "condition" : condition})
    return {"done" : True}


def analyze_e5(ctx : Context, n_boot : int = 10000) -> list[dict] :
    from .stats import holm
    rows = ctx.run.read_rows("e5_samples")
    table : dict = {}
    for r in rows :
        table.setdefault((r["model_id"], r["condition"], r["variant"]), {})[r["sample_id"]] = {
            m : as_float(r[m]) for m in ("horizontal", "vertical", "mean")}
    real = sample_table(ctx, "e1_samples")
    seed = ctx.config.get("bootstrap_seed", 0)
    out = []
    for model_id in ctx.models :
        control = table.get((model_id, "tex_original", "tta:identity"))
        if (not control) :
            continue
        for metric in ("horizontal", "vertical", "mean") :
            block = []
            if ((model_id, "tta:identity") in real) :
                block.append({"model_id" : model_id, "variant" : "control vs real photo", "metric" : metric,
                              "note" : "synthesis artifact (baseline = real photo)",
                              **_paired(real[(model_id, "tta:identity")], control, metric, n_boot, seed)})
            for texture in ctx.config["e5"]["textures"] :
                if (texture == "original" or (model_id, f"tex_{texture}", "tta:identity") not in table) :
                    continue
                block.append({"model_id" : model_id, "variant" : f"{texture} vs control", "metric" : metric,
                              **_paired(control, table[(model_id, f"tex_{texture}", "tta:identity")], metric, n_boot, seed)})
            adjusted = holm({r["variant"] : r.get("wilcoxon_p") for r in block if "control vs" not in r["variant"]})
            for r in block :
                r["wilcoxon_p_holm"] = adjusted.get(r["variant"])
            out.extend(block)
    ctx.run.write_table("e5_summary", out, SUMMARY_FIELDS)
    return out


# --------------------------------------------------------------------------- E6 second pass


def predict_e6(ctx : Context, predictor : Predictor) -> dict :
    from .iterative import crop_affine, crop_image, rectify
    variants = ctx.config["e6"]["variants"]
    counts = {"predicted" : 0}
    for record in ctx.records :
        sid = record.sample_id
        first = load_native(ctx, "original", predictor.model_id, "identity", sid)
        if (first is None) :
            continue
        need_compose = "compose_2pass" in variants and not ctx.store.exists("e6_pass2", predictor.model_id, "identity", sid)
        need_crop = "aadd_crop" in variants and not ctx.store.exists("e6_aadd", predictor.model_id, "identity", sid)
        if (not (need_compose or need_crop)) :
            continue
        rgb = predictor.decode(ctx.resolver.resolve(record.input_path))
        b1 = dense_map(first)
        if (need_compose) :
            rectified = rectify(rgb, b1)
            grid, info = predict_canonical(predictor, rectified, "identity")
            ctx.store.save(NativeMap(predictor.model_id, "identity", "e6_pass2", sid, grid,
                                     (rectified.shape[1], rectified.shape[0]), info))
            counts["predicted"] += 1
        if (need_crop) :
            affine, crop_size = crop_affine(b1, first.source_size, ctx.config["e6"]["aadd_margin"])
            crop = crop_image(rgb, affine, crop_size)
            grid, info = predict_canonical(predictor, crop, "identity")
            info = {**info, "affine" : affine.tolist(), "crop_size" : list(crop_size)}
            ctx.store.save(NativeMap(predictor.model_id, "identity", "e6_aadd", sid, grid, crop_size, info))
            counts["predicted"] += 1
    return counts


E6_EXTRA_FIELDS = ("sample_id", "model_id", "double_vs_single_mae", "sharpness_single", "sharpness_double")


def score_e6(ctx : Context, image_checks : bool = True) -> dict :
    from .iterative import compose, lift_crop_map, rectify, sharpness
    done = ctx.run.done_keys("e6_samples", ("sample_id", "model_id", "variant"))
    done_img = ctx.run.done_keys("e6_images", ("sample_id", "model_id"))
    for index, record in enumerate(ctx.records, start=1) :
        sid = record.sample_id
        scorer = None
        for model_id in ctx.models :
            first = load_native(ctx, "original", model_id, "identity", sid)
            if (first is None) :
                continue
            b1 = None
            second = load_native(ctx, "e6_pass2", model_id, "identity", sid)
            if (second is not None and (sid, model_id, "compose_2pass") not in done) :
                b1 = dense_map(first)
                composed = compose(b1, dense_map(second))
                scorer = scorer or scorer_for(ctx, record)
                _record_scores(ctx, "e6", scorer, composed, {"sample_id" : sid, "model_id" : model_id,
                                                            "variant" : "compose_2pass", "condition" : "original"})
                if (image_checks and (sid, model_id) not in done_img) :
                    rgb = read_rgb(ctx.resolver.resolve(record.input_path))
                    single = rectify(rgb, composed)
                    double = rectify(rectify(rgb, b1), dense_map(second))
                    ctx.run.append_rows("e6_images", [{"sample_id" : sid, "model_id" : model_id,
                                                       "double_vs_single_mae" : float(np.abs(single.astype(np.float32) -
                                                                                             double.astype(np.float32)).mean()),
                                                       "sharpness_single" : sharpness(single),
                                                       "sharpness_double" : sharpness(double)}], E6_EXTRA_FIELDS)
            crop = load_native(ctx, "e6_aadd", model_id, "identity", sid)
            if (crop is not None and (sid, model_id, "aadd_crop") not in done) :
                lifted = lift_crop_map(dense_map(crop), np.asarray(crop.info["affine"]), tuple(crop.info["crop_size"]),
                                       first.source_size)
                scorer = scorer or scorer_for(ctx, record)
                _record_scores(ctx, "e6", scorer, lifted, {"sample_id" : sid, "model_id" : model_id,
                                                          "variant" : "aadd_crop", "condition" : "original"})
        if (index % 10 == 0) :
            ctx.log(f"  E6 scoring {index}/{len(ctx.records)}")
    return {"done" : True}


def analyze_e6(ctx : Context, n_boot : int = 10000) -> list[dict] :
    real = sample_table(ctx, "e1_samples")
    e6 = sample_table(ctx, "e6_samples")
    seed = ctx.config.get("bootstrap_seed", 0)
    out = []
    for (model_id, variant), cand in sorted(e6.items()) :
        base = real.get((model_id, "tta:identity"))
        if (base) :
            for metric in ("horizontal", "vertical", "mean") :
                out.append({"model_id" : model_id, "variant" : variant, "metric" : metric,
                            **_paired(base, cand, metric, n_boot, seed)})
    ctx.run.write_table("e6_summary", out, SUMMARY_FIELDS)
    return out


# --------------------------------------------------------------------------- E0b Octave visual metrics


E0_OCTAVE_FIELDS = ("model_id", "protocol_id", "status", "ms_ssim", "ad", "ld", "n_samples", "published_ms_ssim",
                    "published_ad", "abs_diff_ms_ssim", "abs_diff_ad", "within_tolerance", "shims", "reason")


def prepare_e0_textures(ctx : Context, models : list[str] | None = None) -> dict :
    """Unwarped textures exactly as the shared texture protocol builds them (CPU)."""
    counts = {}
    for model_id in models or ctx.models :
        folder = ctx.run.dir / "e0" / "octave" / model_id / "pred"
        folder.mkdir(parents=True, exist_ok=True)
        made = 0
        for record in ctx.records :
            target = folder / f"{record.sample_id}.png"
            native = load_native(ctx, "original", model_id, "identity", record.sample_id)
            if (target.is_file() or native is None) :
                continue
            image = uvdoc_protocol.unwarp_texture_from_grid(_bench_path(ctx, "warped_textures", record.sample_id),
                                                            metric_map(native), device="cpu")
            if (not cv2.imwrite(str(target), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))) :
                raise OSError(f"Could not write {target}")
            made += 1
        counts[model_id] = made
    return counts


def run_e0_octave(ctx : Context, models : list[str] | None = None) -> list[dict] :
    from .octave_eval import compile_siftflow, octave_status, prepare_eval_dir, run_uvdoc_visual
    cfg = ctx.config["e0"]["octave"]
    status = octave_status()
    rows = []
    done = {r["model_id"] for r in ctx.run.read_rows("e0_octave") if r["status"] == "OK"}
    if (not status["ready"]) :
        row = {"model_id" : "all", "protocol_id" : cfg["protocol_id"], "status" : "UNAVAILABLE_DEPENDENCY",
               "reason" : json.dumps(status)}
        ctx.run.append_rows("e0_octave", [row], E0_OCTAVE_FIELDS)
        return [row]
    if (ctx.uvdoc_source is None) :
        raise ValueError("Octave metrics need the pinned UVDoc checkout (uvdoc_source)")
    eval_dir = prepare_eval_dir(ctx.uvdoc_source, ctx.run.dir / "e0" / "octave")
    ctx.log(f"  SIFT flow build: {compile_siftflow(eval_dir)}")
    gt_dir = ctx.resolver.resolve(f"{BENCH}/texture_sample/{ctx.records[0].sample_id}.png").parent
    published, tol = cfg["published_reference"], cfg["tolerance"]
    for model_id in models or ctx.models :
        if (model_id in done) :
            continue
        pred_dir = ctx.run.dir / "e0" / "octave" / model_id / "pred"
        result = run_uvdoc_visual(eval_dir, gt_dir, pred_dir, cfg["allow_shims"])
        protocol = cfg["protocol_id"] + ("_shimmed" if result.get("shims") else "")
        row = {"model_id" : model_id, "protocol_id" : protocol, "status" : result["status"],
               "shims" : ",".join(result.get("shims", [])), "reason" : result.get("reason", "")}
        if (result["status"] == "OK") :
            ref = published.get(model_id, {})
            row.update({"ms_ssim" : result["ms_ssim"], "ad" : result["ad"], "ld" : result["ld"],
                        "n_samples" : sum(1 for r in result["per_sample"] if r["ms_ssim"] > 0),
                        "published_ms_ssim" : ref.get("ms_ssim"), "published_ad" : ref.get("ad")})
            if (ref) :
                row["abs_diff_ms_ssim"] = abs(result["ms_ssim"] - ref["ms_ssim"])
                row["abs_diff_ad"] = abs(result["ad"] - ref["ad"])
                row["within_tolerance"] = row["abs_diff_ms_ssim"] <= tol["ms_ssim"] and row["abs_diff_ad"] <= tol["ad"]
            write_json(ctx.run.path("e0", "octave", model_id, "per_sample.json"), result["per_sample"])
        ctx.run.append_rows("e0_octave", [row], E0_OCTAVE_FIELDS)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- report


def _fmt(value : Any, digits : int = 3) -> str :
    if (value is None or value == "") :
        return ""
    if (isinstance(value, bool) or str(value) in ("True", "False")) :
        return str(value)
    try :
        number = float(value)
    except (TypeError, ValueError) :
        return str(value)
    if (isinstance(value, str) and value.strip().isdigit()) :
        return value
    return f"{number:.{digits}f}"


def _md_table(rows : list[dict], columns : list[str]) -> list[str] :
    if (not rows) :
        return ["_(no rows yet)_", ""]
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(_fmt(r.get(c)) for c in columns) + " |" for r in rows]
    return lines + [""]


def write_report(ctx : Context) -> Path :
    """Compile the current tables into report.md (rerun any time; it only reads tables)."""
    run = ctx.run
    lines = [f"# {ctx.config['experiment_id']}: training-free dewarping diagnostics", "",
             f"- Run: `{run.dir.name}`; samples: {len(ctx.records)}; models: {', '.join(ctx.models)}",
             f"- Config SHA-256: `{run.digest}`",
             f"- Code: `{json.loads((run.dir / 'provenance.json').read_text())['code']}`",
             "- All UVDoc line scores and texture unwarping on CPU. Differences are candidate - baseline;",
             "  negative = lower (better) line deviation. Oracle rows use ground truth and are upper bounds.", ""]
    lines += ["## E0 One evaluator for all models", ""]
    lines += _md_table(run.read_rows("e0_overview"), ["model_id", "variant", "n", "horizontal", "vertical", "mean"])
    lines += ["Official-code parity (independent process):", ""]
    lines += _md_table(run.read_rows("e0_parity"), ["sample_id", "model_id", "variant", "status", "max_abs", "differing_lines"])
    lines += ["Stage 4 regression:", ""]
    lines += _md_table(run.read_rows("e0_stage4_regression"), ["model_id", "n_values", "max_abs_diff", "status"])
    lines += ["Octave visual metrics (own protocol ID; not MATLAB):", ""]
    lines += _md_table(run.read_rows("e0_octave"), ["model_id", "protocol_id", "status", "ms_ssim", "ad", "ld",
                                                    "published_ms_ssim", "published_ad", "within_tolerance"])
    summary_cols = ["model_id", "variant", "metric", "n", "baseline_mean", "candidate_mean", "diff_mean",
                    "diff_median", "candidate_better", "wilcoxon_p_holm"]
    lines += ["## E1 Axis-changing TTA and ensembles (vertical lines)", ""]
    lines += _md_table([r for r in run.read_rows("e1_summary") if r["metric"] == "vertical"], summary_cols)
    lines += ["## E1 Mean line deviation", ""]
    lines += _md_table([r for r in run.read_rows("e1_summary") if r["metric"] == "mean"], summary_cols)
    lines += ["## E2 Disagreement as uncertainty", ""]
    lines += _md_table(run.read_rows("e2_summary"), ["set", "target_model", "target_variant", "pooled_spearman",
                                                     "within_sample_mean_spearman", "boundary_pooled_spearman",
                                                     "ause_uncertainty", "ause_boundary", "ause_random",
                                                     "consensus_failure_rate", "meets_success"])
    occ = run.read_rows("e2occ_regions")
    if (occ) :
        by_cond : dict = {}
        for r in occ :
            by_cond.setdefault(r["condition"], []).append(r)
        rows = []
        for cond, items in sorted(by_cond.items()) :
            row = {"condition" : cond, "n" : len(items)}
            for key in ("u_inside_occluded", "u_inside_original", "u_outside_occluded", "u_outside_original") :
                values = [as_float(i[key]) for i in items if as_float(i[key]) is not None]
                row[key] = float(np.mean(values)) if values else None
            rows.append(row)
        lines += ["Occlusion (uncertainty in px, mean over samples):", ""]
        lines += _md_table(rows, ["condition", "n", "u_inside_occluded", "u_inside_original",
                                  "u_outside_occluded", "u_outside_original"])
    lines += ["## E3 Jacobian / foldover", ""]
    e3 = run.read_rows("e3_maps")
    agg : dict = {}
    for r in e3 :
        agg.setdefault((r["model_id"], r["variant"]), []).append(r)
    rows = []
    for (model_id, variant), items in sorted(agg.items()) :
        row = {"model_id" : model_id, "variant" : variant, "n" : len(items)}
        for key in ("foldover_fraction", "sdlogj", "anisotropy_p95", "line_mean", "repaired_line_mean") :
            values = [as_float(i[key]) for i in items if as_float(i[key]) is not None]
            row[key] = float(np.mean(values)) if values else None
        row["maps_with_folds"] = sum(1 for i in items if (as_float(i["foldover_fraction"]) or 0) > 0)
        rows.append(row)
    lines += _md_table(rows, ["model_id", "variant", "n", "maps_with_folds", "foldover_fraction", "sdlogj",
                              "anisotropy_p95", "line_mean", "repaired_line_mean"])
    lines += ["## E4 OCR: geometry vs resampling (CER, unshaded textures)", ""]
    cer_agg : dict = {}
    for r in run.read_rows("e4_cer") :
        if (r["status"] == "OK" and as_float(r["cer"]) is not None) :
            cer_agg.setdefault((r["model_id"], r["variant"], r["sampler"]), []).append(as_float(r["cer"]))
    lines += _md_table([{"model_id" : k[0], "variant" : k[1], "sampler" : k[2], "n" : len(v),
                         "mean_cer" : float(np.mean(v)), "median_cer" : float(np.median(v))}
                        for k, v in sorted(cer_agg.items())], ["model_id", "variant", "sampler", "n", "mean_cer", "median_cer"])
    lines += ["## E5 Content swap on the same geometry (benchmark variant)", ""]
    lines += _md_table([r for r in run.read_rows("e5_summary") if r["metric"] in ("horizontal", "vertical")], summary_cols)
    lines += ["## E6 Training-free second pass", ""]
    lines += _md_table(run.read_rows("e6_summary"), summary_cols)
    target = run.path("report.md")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


# --------------------------------------------------------------------------- overview tables


def e0_overview(ctx : Context) -> list[dict] :
    """One evaluator, all models: mean H/V line deviation of the identity maps."""
    table = sample_table(ctx, "e1_samples")
    out = []
    for model_id in ctx.models + ["cross_model"] :
        for (m, variant), values in table.items() :
            if (m != model_id or variant not in ("tta:identity", "xmodel:mean", "xmodel:median")) :
                continue
            vals = list(values.values())
            row = {"model_id" : model_id, "variant" : variant, "n" : len(vals)}
            for metric in ("horizontal", "vertical", "mean") :
                finite = [v[metric] for v in vals if v[metric] is not None]
                row[metric] = float(np.mean(finite)) if finite else None
            out.append(row)
    ctx.run.write_table("e0_overview", out, ("model_id", "variant", "n", "horizontal", "vertical", "mean"))
    return out
