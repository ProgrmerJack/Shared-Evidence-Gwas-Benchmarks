"""Independent minimal re-implementation helpers (audit). Written from the manuscript's
method description, not copied from the project's scripts.

Conventions:
  * frame: one row per (locus, candidate gene) with columns locus, gene, y (0/1) and features.
  * top-1 correct at a locus = the highest-scoring candidate is a positive (any positive).
  * ties at the maximum are reported explicitly (never silently broken by row order).
"""
import math
import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------------- statistics
def wilson(k, n, z=1.959963984540054):
    if n <= 0:
        raise ValueError("wilson: n must be > 0")
    if not (0 <= k <= n):
        raise ValueError("wilson: need 0 <= k <= n")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def mcnemar_exact(b, c):
    """Two-sided exact McNemar = two-sided binomial test of min(b,c) ~ Bin(b+c, 1/2)."""
    if b < 0 or c < 0:
        raise ValueError("negative discordant count")
    n = b + c
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * stats.binom.cdf(min(b, c), n, 0.5)))


def paired_counts(a, b, keys):
    """a,b: dict key->0/1. b10 = a right & b wrong ; b01 = a wrong & b right."""
    b10 = sum(1 for k in keys if a[k] == 1 and b[k] == 0)
    b01 = sum(1 for k in keys if a[k] == 0 and b[k] == 1)
    return b10, b01


# ----------------------------------------------------------------------------- metric
def top1(frame, score_col, locus_col="locus", y_col="y"):
    """Return (dict locus->correct, dict locus->n_tied_at_max, dict locus->expected_correct_under_random_tiebreak)."""
    if frame[score_col].isna().any():
        raise ValueError(f"top1: NaN scores in {score_col}")
    corr, ties, expct = {}, {}, {}
    for lid, g in frame.groupby(locus_col, sort=True):
        if g[y_col].sum() == 0:
            raise ValueError(f"top1: locus {lid} has no positive")
        s = g[score_col].to_numpy(); y = g[y_col].to_numpy()
        m = s.max(); at = s == m
        ties[lid] = int(at.sum())
        expct[lid] = float(y[at].mean())   # expected correctness under a uniform random tie-break
        corr[lid] = expct[lid]             # equals 0/1 whenever the max is unique (or all tied share a label)
    return corr, ties, expct


# ----------------------------------------------------------------------------- splits
def kfold_assign(groups_sorted, n_splits, seed):
    """Fold assignment equivalent in definition to sklearn KFold(shuffle=True, random_state=seed)
    over an array of sorted unique group labels (spec: '5-fold CV grouped by X', seed 42).
    Implemented here independently: permute indices with RandomState(seed), then contiguous chunks."""
    n = len(groups_sorted)
    rng = np.random.RandomState(seed)
    idx = np.arange(n); rng.shuffle(idx)
    sizes = np.full(n_splits, n // n_splits, dtype=int); sizes[: n % n_splits] += 1
    fold = np.empty(n, dtype=int); cur = 0
    for k, sz in enumerate(sizes):
        fold[idx[cur:cur + sz]] = k; cur += sz
    return dict(zip(groups_sorted, fold))


def connected_gene_components(frame, locus_col="locus", gene_col="gene", y_col="y"):
    """Union-find over positive genes: two positive genes are linked if they are positive at the
    same locus. Returns dict gene->component id and dict locus->component id."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
    pos = frame[frame[y_col] == 1]
    for _, g in pos.groupby(locus_col):
        gs = list(g[gene_col].unique())
        find(gs[0])
        for x in gs[1:]: union(gs[0], x)
    gene_comp = {g: find(g) for g in pos[gene_col].unique()}
    locus_comp = {}
    for lid, g in pos.groupby(locus_col):
        comps = {gene_comp[x] for x in g[gene_col].unique()}
        assert len(comps) == 1
        locus_comp[lid] = comps.pop()
    return gene_comp, locus_comp
