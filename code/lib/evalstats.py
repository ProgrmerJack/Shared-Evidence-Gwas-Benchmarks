"""Shared evaluation statistics for the corrected analyses (analysis notes, A2/A4/A5, Amendment 1).

- top1_per_locus: expected correctness under a uniform random tie-break among tied maxima.
- weighted AUPRC / AUROC (step-wise AP as sklearn's average_precision_score; trapezoid AUROC), with
  row weights so that cluster-bootstrap resamples can be evaluated without copying data.
- mcnemar_expected: exact McNemar on expected discordant counts.
- cluster bootstrap over gene components (optionally stratified), MDE80 for paired differences.

Reproduction (see reproduce/manifest.yaml):
  Result: shared helpers (splits, statistics, tests), imported by the stages.
  Former path: scripts/lib/evalstats.py
End of reproduction notes.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

Z975 = 1.959963984540054


# ----------------------------------------------------------------------------- top-1
def top1_per_locus(frame: pd.DataFrame, score, locus="locus", y="y") -> pd.Series:
    """Series locus -> expected top-1 correctness in [0,1]. score: column name or array aligned to rows."""
    s = frame[score].to_numpy(dtype=float) if isinstance(score, str) else np.asarray(score, dtype=float)
    if len(s) != len(frame):
        raise ValueError("score length != frame length")
    if np.isnan(s).any():
        raise ValueError("NaN scores")
    d = pd.DataFrame({"l": frame[locus].to_numpy(), "y": frame[y].to_numpy(), "s": s})
    mx = d.groupby("l")["s"].transform("max")
    at = d[d["s"] == mx]
    out = at.groupby("l")["y"].mean()
    npos = d.groupby("l")["y"].sum()
    if (npos == 0).any():
        raise ValueError("a locus has no positive")
    return out.reindex(npos.index)


def n_tied_loci(frame, score, locus="locus") -> int:
    s = frame[score].to_numpy(dtype=float) if isinstance(score, str) else np.asarray(score, dtype=float)
    d = pd.DataFrame({"l": frame[locus].to_numpy(), "s": s})
    mx = d.groupby("l")["s"].transform("max")
    return int((d[d["s"] == mx].groupby("l").size() > 1).sum())


# ----------------------------------------------------------------------------- ranking metrics
def _distinct_threshold_cumsums(score, y, W):
    """score, y: (n,), W: (B, n) non-negative weights. Returns cumulative TP and total weight at each
    distinct threshold (descending), shapes (B, K)."""
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]  # last index of each distinct value
    Wo = W[:, order]
    tp = np.cumsum(Wo * y[order][None, :], axis=1)[:, last]
    tw = np.cumsum(Wo, axis=1)[:, last]
    return tp, tw


def weighted_ap(score, y, W) -> np.ndarray:
    """Average precision (sklearn definition) for each weight row of W (B, n)."""
    score = np.asarray(score, float); y = np.asarray(y, float); W = np.atleast_2d(np.asarray(W, float))
    tp, tw = _distinct_threshold_cumsums(score, y, W)
    P = tp[:, -1]
    if np.any(P <= 0):
        raise ValueError("no positive weight in a resample")
    prec = np.divide(tp, tw, out=np.zeros_like(tp), where=tw > 0)
    dtp = np.diff(np.c_[np.zeros(len(tp)), tp], axis=1)
    return (dtp * prec).sum(axis=1) / P


def weighted_auroc(score, y, W) -> np.ndarray:
    score = np.asarray(score, float); y = np.asarray(y, float); W = np.atleast_2d(np.asarray(W, float))
    tp, tw = _distinct_threshold_cumsums(score, y, W)
    fp = tw - tp
    P, N = tp[:, -1:], fp[:, -1:]
    if np.any(P <= 0) or np.any(N <= 0):
        raise ValueError("resample lacks positives or negatives")
    tpr = np.c_[np.zeros(len(tp)), tp / P]
    fpr = np.c_[np.zeros(len(fp)), fp / N]
    return np.trapezoid(tpr, fpr, axis=1)


def per_locus_ap(frame, score, locus="locus", y="y") -> pd.Series:
    """AP within each locus that has >= 1 negative (loci with only positives are skipped)."""
    s = frame[score].to_numpy(float) if isinstance(score, str) else np.asarray(score, float)
    d = pd.DataFrame({"l": frame[locus].to_numpy(), "y": frame[y].to_numpy(float), "s": s})
    out = {}
    for lid, g in d.groupby("l", sort=True):
        if 0 < g["y"].sum() < len(g):
            out[lid] = float(weighted_ap(g["s"].to_numpy(), g["y"].to_numpy(), np.ones((1, len(g))))[0])
    return pd.Series(out)


# ----------------------------------------------------------------------------- paired tests
def mcnemar_exact(b10: int, b01: int) -> float:
    if b10 < 0 or b01 < 0:
        raise ValueError("negative discordant count")
    n = b10 + b01
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * stats.binom.cdf(min(b10, b01), n, 0.5)))


def mcnemar_expected(a, b) -> dict:
    """a, b: per-locus expected correctness (same order). Expected discordant counts under independent
    random tie-breaks, rounded, then exact McNemar."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    if np.any((a < 0) | (a > 1) | (b < 0) | (b > 1)):
        raise ValueError("correctness outside [0,1]")
    b10 = float(np.sum(a * (1 - b))); b01 = float(np.sum((1 - a) * b))
    r10, r01 = int(round(b10)), int(round(b01))
    return {"b10": r10, "b01": r01, "b10_expected": round(b10, 3), "b01_expected": round(b01, 3),
            "p": mcnemar_exact(r10, r01)}


def wilson(k, n, z=Z975):
    if n <= 0:
        raise ValueError("n must be > 0")
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


# ----------------------------------------------------------------------------- bootstrap
def cluster_boot_weights(clusters, n_boot: int, seed: int, strata=None) -> np.ndarray:
    """clusters: array (n_units,) of cluster ids per unit (locus). Returns integer weights (n_boot, n_units):
    each resample draws clusters with replacement (within each stratum if strata given) and every unit
    of a drawn cluster gets +1."""
    clusters = np.asarray(clusters)
    strata = np.zeros(len(clusters), dtype=int) if strata is None else np.asarray(strata)
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(clusters)), dtype=np.int32)
    for st in pd.unique(strata):
        idx_st = np.nonzero(strata == st)[0]
        cl = clusters[idx_st]
        uniq, inv = np.unique(cl, return_inverse=True)
        # membership matrix: cluster -> units
        draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        counts = np.zeros((n_boot, len(uniq)), dtype=np.int32)
        for b in range(n_boot):
            counts[b] = np.bincount(draws[b], minlength=len(uniq))
        W[:, idx_st] = counts[:, inv]
    return W


def boot_mean_ci(values, W, alpha=0.05) -> tuple[float, list[float]]:
    v = np.asarray(values, float)
    if np.isnan(v).any():
        raise ValueError("NaN in values")
    est = float(v.mean())
    bm = (W @ v) / W.sum(axis=1)
    return est, [float(np.percentile(bm, 100 * alpha / 2)), float(np.percentile(bm, 100 * (1 - alpha / 2)))]


def pct_ci(samples, alpha=0.05):
    s = np.asarray(samples, float)
    return [float(np.percentile(s, 100 * alpha / 2)), float(np.percentile(s, 100 * (1 - alpha / 2)))]


def mde80_paired(d) -> float:
    d = np.asarray(d, float)
    return float(2.80 * d.std(ddof=1) / math.sqrt(len(d)))


def seed_summary(x) -> dict:
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "min": float(x.min()), "max": float(x.max()), "n_seeds": int(len(x))}


def pvalue_distribution(ps) -> dict:
    ps = np.asarray(ps, float)
    return {"median": float(np.median(ps)), "min": float(ps.min()), "max": float(ps.max()),
            "n_seeds_p_lt_0.05": int((ps < 0.05).sum()), "n_seeds": int(len(ps))}
