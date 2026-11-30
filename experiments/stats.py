# experiments/stats.py
"""Paired per-sample comparisons, multiplicity control, and clustered bootstrap."""

import numpy as np


def _finite_pairs(a, b) -> tuple[np.ndarray, np.ndarray] :
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    return a[keep], b[keep]


def bootstrap_ci(values : np.ndarray, statistic, n_boot : int = 10000, seed : int = 0,
                 level : float = 0.95) -> tuple[float, float] :
    values = np.asarray(values, dtype=float)
    if (len(values) < 2) :
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), (n_boot, len(values)))
    stats = statistic(values[idx], axis=1)
    alpha = (1 - level) / 2
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha))


def paired_summary(baseline, candidate, n_boot : int = 10000, seed : int = 0) -> dict :
    """candidate - baseline; negative = candidate has lower (better) line error."""
    from scipy import stats
    a, b = _finite_pairs(baseline, candidate)
    diff = b - a
    out = {"n" : int(len(diff)), "baseline_mean" : float(a.mean()) if len(a) else None,
           "candidate_mean" : float(b.mean()) if len(b) else None}
    if (len(diff) < 2) :
        return out
    out.update({"diff_mean" : float(diff.mean()), "diff_median" : float(np.median(diff)),
                "diff_mean_ci" : bootstrap_ci(diff, np.mean, n_boot, seed),
                "diff_median_ci" : bootstrap_ci(diff, np.median, n_boot, seed),
                "candidate_better" : int((diff < 0).sum()), "ties" : int((diff == 0).sum())})
    nonzero = diff[diff != 0]
    out["wilcoxon_p"] = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) >= 2 else None
    out["ttest_p"] = float(stats.ttest_1samp(diff, 0.0).pvalue) if np.std(diff) > 0 else None
    return out


def holm(pvalues : dict[str, float | None]) -> dict[str, float | None] :
    """Holm-Bonferroni adjusted p-values (None stays None)."""
    items = sorted(((p, k) for k, p in pvalues.items() if p is not None))
    m = len(items)
    adjusted, running = {}, 0.0
    for rank, (p, key) in enumerate(items) :
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return {k : adjusted.get(k) for k in pvalues}


def spearman(x, y) -> float | None :
    from scipy import stats
    a, b = _finite_pairs(x, y)
    if (len(a) < 3 or np.std(a) == 0 or np.std(b) == 0) :
        return None
    return float(stats.spearmanr(a, b).statistic)


def cluster_bootstrap_spearman(groups, x, y, n_boot : int = 2000, seed : int = 0) -> dict :
    """Pooled Spearman over lines with a CI that resamples whole samples (no pseudo-replication)."""
    groups = np.asarray(groups)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    groups, x, y = groups[keep], x[keep], y[keep]
    labels = np.unique(groups)
    index = {label : np.where(groups == label)[0] for label in labels}
    rho = spearman(x, y)
    within = [spearman(x[i], y[i]) for i in index.values()]
    within = [r for r in within if r is not None]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot) :
        pick = rng.choice(labels, len(labels), replace=True)
        rows = np.concatenate([index[label] for label in pick])
        value = spearman(x[rows], y[rows])
        if (value is not None) :
            boots.append(value)
    ci = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))) if boots else (None, None)
    return {"pooled_spearman" : rho, "pooled_ci" : ci, "within_sample_mean_spearman" :
            float(np.mean(within)) if within else None, "n_lines" : int(len(x)), "n_samples" : int(len(labels))}


def sparsification(errors, uncertainty, fractions) -> dict :
    """Mean error of the lines kept after removing the most uncertain fraction.

    Returns the curve for the uncertainty ranking, the oracle (error) ranking,
    and AUSE = area between them (trapezoid over the removed fractions).
    """
    errors, uncertainty = _finite_pairs(errors, uncertainty)
    fractions = np.asarray(fractions, dtype=float)
    n = len(errors)
    if (n == 0) :
        return {"fractions" : fractions.tolist(), "curve" : [], "oracle" : [], "ause" : None}
    by_u = errors[np.argsort(-uncertainty, kind="stable")]
    by_e = np.sort(errors)[::-1]

    def curve(order) :
        return [float(order[int(round(f * n)) :].mean()) if int(round(f * n)) < n else float("nan")
                for f in fractions]

    c_u, c_o = curve(by_u), curve(by_e)
    gap = np.asarray(c_u) - np.asarray(c_o)
    ok = np.isfinite(gap)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz   # NumPy 1.x has only trapz
    ause = float(trapezoid(gap[ok], fractions[ok])) if ok.sum() >= 2 else None
    return {"fractions" : fractions.tolist(), "curve" : c_u, "oracle" : c_o, "ause" : ause,
            "mean_error" : float(errors.mean())}
