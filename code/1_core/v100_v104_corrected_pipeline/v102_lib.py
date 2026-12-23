"""Shared pieces for the v102 analyses (B, A, C): rater correctness, propensity features, gene-cluster ids,
inverse-probability (Hajek) estimate. Definitions are those registered in analysis notes, Amendment 6.

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Imported by other steps; not run on its own.
  Former path: scripts/10_corrected/v102_lib.py
End of reproduction notes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

SOURCES = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"]
MIN_LABELLED = 50  # a source enters the pooled estimate / heterogeneity test only with >= 50 single-call loci
WEIGHT_CAP_Q = 0.99


def correctness(rater_sets, called) -> np.ndarray:
    """Expected correctness of a rater picking uniformly among its tied set: 1/|R| if the called gene is in R, else 0.
    Loci where the rater has no pick get NaN."""
    out = np.full(len(called), np.nan)
    for i, (R, c) in enumerate(zip(rater_sets, called)):
        R = list(R) if R is not None else []
        if len(R) == 0 or c is None:
            continue
        out[i] = (1.0 / len(R)) if c in R else 0.0
    return out


def trait_classes(L: pd.DataFrame, min_share=0.01) -> pd.Series:
    """Trait class as used in the propensity model: OT therapeutic area, classes < min_share of loci pooled as 'other'."""
    tc = L.trait_class.fillna("none")
    keep = tc.value_counts(normalize=True)
    keep = set(keep.index[keep >= min_share])
    return tc.where(tc.isin(keep), "other")


def features(L: pd.DataFrame, min_share=0.01) -> np.ndarray:
    tc = trait_classes(L, min_share)
    maf = L.lead_maf.astype(float)
    X = pd.DataFrame({
        "log_d_nearest_tss": np.log10(L.d_nearest_tss.astype(float) + 1),
        "log_n_candidates": np.log(L.n_candidates.astype(float)),
        "gene_density_100kb": L.gene_density_100kb.astype(float),
        "lead_maf": maf.fillna(maf.median()), "lead_maf_missing": maf.isna().astype(float),
        "log_cs_size": np.log(L.cs_size.astype(float).clip(lower=1)),
        "log_cs_width": np.log10(L.cs_width.astype(float) + 1)})
    X = pd.concat([X, pd.get_dummies(tc, prefix="tc", drop_first=True, dtype=float)], axis=1)
    if X.isna().any().any():
        raise ValueError("NaN in propensity features")
    return StandardScaler().fit_transform(X.to_numpy(float))


def propensity(X, lab, sample_weight=None) -> np.ndarray:
    if lab.sum() < 5:
        raise ValueError("fewer than 5 labelled loci")
    m = LogisticRegression(C=1.0, max_iter=2000)
    m.fit(X, lab.astype(int), sample_weight=sample_weight)
    return np.clip(m.predict_proba(X)[:, 1], 1e-6, 1.0)


def hajek(y, p, lab, mult=None, cap_q=WEIGHT_CAP_Q):
    """IPW (Hajek) mean of y over labelled loci with weights 1/p, capped at the cap_q quantile of labelled weights.
    mult = bootstrap multiplicities (None = 1). y may be NaN where the rater has no pick (excluded)."""
    mult = np.ones(len(y)) if mult is None else mult
    use = lab & ~np.isnan(y) & (mult > 0)
    if use.sum() == 0:
        return np.nan, 0.0
    w = 1.0 / p[use]
    if cap_q is not None:
        w = np.minimum(w, np.quantile(w, cap_q))
    w = w * mult[use]
    est = float(np.sum(w * y[use]) / np.sum(w))
    ess = float(np.sum(w) ** 2 / np.sum(w ** 2))
    return est, ess


def gene_clusters(gene_lists) -> np.ndarray:
    """Union-find over loci: two loci are in one cluster if they share any gene in their lists. Returns cluster ids."""
    parent = list(range(len(gene_lists)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    first = {}
    for i, gl in enumerate(gene_lists):
        for g in gl:
            if g in first:
                a, b = find(i), find(first[g])
                if a != b:
                    parent[a] = b
            else:
                first[g] = i
    return np.array([find(i) for i in range(len(gene_lists))])


def boot_multiplicities(clusters, n_boot, seed):
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    for _ in range(n_boot):
        draws = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        yield draws[inv].astype(float)
