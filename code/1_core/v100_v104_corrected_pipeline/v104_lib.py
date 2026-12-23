"""Shared pieces for v104 (analysis notes, Amendment 8): Minikel 2024 relative-success (RS) estimator, Katz CI,
misassignment correction, GTEx tau. Kept free of I/O so code/lib/tests/test_v104.py can test it.

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Imported by other steps; not run on its own.
  Former path: scripts/10_corrected/v104_lib.py
End of reproduction notes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

SIM_THRESHOLD = 0.8
MIN_SHARE = 0.5
YEARS = (2005, 2022)
KNOWN = ["succ_1_2", "succ_2_3", "succ_3_a"]  # Phase I->II, II->III, III->launch (Minikel advancement_rr 'I-Launch' row)


def ti_universe(pp: pd.DataFrame, indic: pd.DataFrame) -> pd.DataFrame:
    """T-I pairs entering Minikel's RS (phase 'combined', require_insight): ccat not 'Other', gene and indication present,
    indication with genetic_insight != 'none'. Returns one row per ti_uid with n (has a known transition) and x (launched)."""
    ok_ind = set(indic.loc[indic.genetic_insight.fillna("none") != "none", "indication_mesh_id"])
    t = pp[(pp.ccat.notna()) & (pp.ccat != "Other") & pp.gene.notna() & (pp.gene != "") & pp.indication_mesh_id.isin(ok_ind)].copy()
    # a T-I can appear on several pp rows (e.g. HRH1-D000086382: Phase II and Launched); Minikel keeps the highest phase
    order = {"Preclinical": 1, "Phase I": 2, "Phase II": 3, "Phase III": 4, "Launched": 5}
    t["_cn"] = t.ccat.map(order)
    t = t.sort_values(["ti_uid", "_cn"], ascending=[True, False]).drop_duplicates("ti_uid")
    k = t[KNOWN].apply(lambda c: c.map({True: True, False: False, "TRUE": True, "FALSE": False}))
    t["in_clinic"] = k.notna().any(axis=1).to_numpy()
    t["launched"] = (k["succ_3_a"] == True).to_numpy()  # noqa: E712
    return t[["ti_uid", "gene", "indication_mesh_id", "in_clinic", "launched"]].reset_index(drop=True)


def rs_counts(gensup: np.ndarray, in_clinic: np.ndarray, launched: np.ndarray, mult: np.ndarray | None = None):
    """x_yes, n_yes, x_no, n_no over T-I pairs (mult = bootstrap multiplicities)."""
    gensup = np.asarray(gensup, bool); in_clinic = np.asarray(in_clinic, bool); launched = np.asarray(launched, bool)
    if not (len(gensup) == len(in_clinic) == len(launched)):
        raise ValueError("length mismatch")
    w = np.ones(len(gensup)) if mult is None else np.asarray(mult, float)
    c = in_clinic
    return (float(w[c & gensup & launched].sum()), float(w[c & gensup].sum()),
            float(w[c & ~gensup & launched].sum()), float(w[c & ~gensup].sum()))


def katz_rs(x1, n1, x2, n2, conf=0.95):
    """Ratio of proportions (x1/n1)/(x2/n2) with Katz log CI (DescTools BinomRatioCI default, as Minikel)."""
    if min(n1, n2) <= 0:
        raise ValueError("empty group")
    if x1 <= 0 or x2 <= 0:
        return (float("nan"),) * 3
    est = (x1 / n1) / (x2 / n2)
    se = np.sqrt(1 / x1 - 1 / n1 + 1 / x2 - 1 / n2)
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    return float(est), float(est * np.exp(-z * se)), float(est * np.exp(z * se))


def rs_true(rs_obs, a, c=0.0):
    """Misassignment correction (Amendment 8). Observed-supported pairs: share a truly supported, (1-a) behave as
    unsupported; observed-unsupported pairs: share c truly supported. RS_obs = (a R + 1 - a) / ((1 - c) + c R), solved for R."""
    rs_obs = np.asarray(rs_obs, float); a = np.asarray(a, float); c = np.asarray(c, float)
    if np.any((a <= 0) | (a > 1)) or np.any((c < 0) | (c >= 1)):
        raise ValueError("a must be in (0, 1] and c in [0, 1)")
    den = a - c * rs_obs
    if np.any(den <= 0):
        raise ValueError("a <= c * RS_obs: correction undefined")
    return (rs_obs * (1 - c) - (1 - a)) / den


def tau(tpm_row) -> float:
    """Tissue specificity tau (Yanai 2005) on log2(TPM + 1); NaN if the gene is not expressed (max < 1 TPM)."""
    x = np.asarray(tpm_row, float)
    if np.isnan(x).any() or len(x) < 2:
        raise ValueError("tau needs >= 2 non-missing tissues")
    if x.max() < 1:
        return float("nan")
    y = np.log2(x + 1)
    return float(np.sum(1 - y / y.max()) / (len(y) - 1))


def wald_equal(theta, cov):
    """Wald test that all entries of theta are equal, given covariance cov. Returns (W, df, p)."""
    theta = np.asarray(theta, float); cov = np.asarray(cov, float)
    k = len(theta)
    if k < 2 or cov.shape != (k, k):
        raise ValueError("need >= 2 estimates and a k x k covariance")
    C = np.hstack([-np.ones((k - 1, 1)), np.eye(k - 1)])
    d = C @ theta
    W = float(d @ np.linalg.solve(C @ cov @ C.T, d))
    return W, k - 1, float(stats.chi2.sf(W, k - 1))


def gls_weights(cov):
    cov = np.asarray(cov, float)
    one = np.ones(len(cov))
    w = np.linalg.solve(cov, one)
    return w / w.sum()
