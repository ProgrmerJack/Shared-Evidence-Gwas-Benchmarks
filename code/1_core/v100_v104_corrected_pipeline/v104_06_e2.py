"""v104_06 — E2 (Amendment 8): do source-specific nearest-TSS accuracies converge within mechanism strata? UKB.
(1) Mechanism map: per covariate level, per positivity-ok eligible source, IPW (B propensity on the full universe, weights
capped at the 99th percentile of the source's labelled weights) and raw accuracy; pooled over those sources weighted by
labelled loci in the level (sources with < 20 labelled loci in a level omitted there).
(2) Registered test: stacked binomial GLM over (source, single-call locus) records of the 7 eligible sources; y = nearest
TSS correctness (fractional at ties); weights = capped IPW weights normalised to mean 1 within source; predictors =
source indicators (+ dist_bin, ncand_bin, loeuf_bin, tau_bin, coding_in_cs, trait_class). Joint Wald test of the source
indicators with bootstrap covariance (500 gene-cluster replicates, propensities and GLMs refitted). Decision: conditional
p > 0.05 -> 'heterogeneity explained by composition', else 'source-intrinsic differences remain'. Sensitivities: the 5
positivity-ok sources; unweighted GLM. Writes results/v104/e2.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v104/ (F19, F20); amendments named in its code: Amendment 8, Amendment 5.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v104_06_e2.py  (logged runtime 36 s, logs/A21/v104_06.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v104_06_e2.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v102_lib as V  # noqa: E402
import v102_03_B as B  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v104"
SRC7 = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"]
SRC5 = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri"]
COVS = ["dist_bin", "ncand_bin", "loeuf_bin", "tau_bin", "coding_in_cs", "trait_class"]
MIN_LEVEL = 20
N_BOOT = int(os.environ.get("V104_NBOOT", "500"))
SEED = 20261212
warnings.filterwarnings("ignore")


def load():
    L = B.load("UKB")
    C = pd.read_parquet(OUT / "e2_covariates_UKB.parquet")
    n0 = len(L)
    # join on locus (unique); studyLocusId is not unique (one credible set can be a locus under 2-3 EFO traits)
    L = L.merge(C.drop(columns=["studyLocusId"]), on="locus", how="left", suffixes=("", "_cov"), validate="one_to_one")
    if len(L) != n0:
        raise RuntimeError("join changed the number of loci")
    if L[COVS[:-1]].isna().any().any():
        raise ValueError("missing covariates")
    L["trait_class"] = L["trait_class_cov"]
    return L


def prepare(L):
    X = V.features(L)
    data = {}
    for s in SRC7:
        lab = (L[f"call_{s}"].str.len() == 1).to_numpy()
        called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]
        data[s] = (lab, V.correctness(L.nearest1, called))
    genes = [set(a) | set(b) | set(c) | set().union(*[set(L[f"call_{s}"].iat[i]) for s in V.SOURCES])
             for i, (a, b, c) in enumerate(zip(L.nearest1, L.nearest2, L.l2g_top))]
    clusters = V.gene_clusters([list(g) for g in genes])
    D = pd.get_dummies(L[COVS].astype(str), drop_first=True, dtype=float)
    levels = {c: sorted(L[c].astype(str).unique()) for c in COVS}
    return X, data, clusters, D.to_numpy(float), list(D.columns), L[COVS].astype(str).to_numpy(), levels


def weights(X, lab, mult):
    p = V.propensity(X, lab, sample_weight=mult)
    w = 1.0 / p
    cap = np.quantile(w[lab & (mult > 0)], V.WEIGHT_CAP_Q)  # as v102_lib.hajek: cap over the labelled loci in the sample
    return np.minimum(w, cap)


def glm_source_coefs(rows, srcs, Dm, cond, weighted):
    """rows: list of (source, idx, y, w). Returns coefficients of source indicators (reference = srcs[0])."""
    s_arr = np.array([r[0] for r in rows]); idx = np.array([r[1] for r in rows]); y = np.array([r[2] for r in rows])
    w = np.array([r[3] for r in rows]) if weighted else np.array([r[4] for r in rows])
    S = np.column_stack([(s_arr == s).astype(float) for s in srcs[1:]])
    Xm = np.column_stack([np.ones(len(y)), S] + ([Dm[idx]] if cond else []))
    keep = np.ptp(Xm, axis=0) > 0; keep[0] = True
    keep[1:len(srcs)] = True
    m = sm.GLM(y, Xm[:, keep], family=sm.families.Binomial(), var_weights=w).fit()
    return np.asarray(m.params[1:len(srcs)], float)


def one(X, data, Dm, codes, levels, mult):
    n = X.shape[0]
    mult = np.ones(n) if mult is None else mult
    rows7, est = [], {"map": {}, "glm": {}}
    wsrc = {}
    for s in SRC7:
        lab, y = data[s]
        w = weights(X, lab, mult)
        use = lab & ~np.isnan(y) & (mult > 0)
        wn = w[use] / np.average(w[use], weights=mult[use])
        for i, wi in zip(np.nonzero(use)[0], wn):
            rows7.append((s, i, y[i], wi * mult[i], mult[i]))
        wsrc[s] = (w, use)
    for j, c in enumerate(COVS):
        for lv in levels[c]:
            inlv = codes[:, j] == lv
            per, tot_w, tot_v, tot_r = {}, 0.0, 0.0, 0.0
            for s in SRC5:
                lab, y = data[s]; w, use = wsrc[s]
                u = use & inlv
                nl = float(mult[u].sum())
                if nl < MIN_LEVEL:
                    continue
                ipw = float(np.sum(w[u] * mult[u] * y[u]) / np.sum(w[u] * mult[u]))
                raw = float(np.sum(mult[u] * y[u]) / nl)
                per[s] = (ipw, raw, nl)
                tot_w += nl; tot_v += nl * ipw; tot_r += nl * raw
            est["map"][f"{c}={lv}"] = {"per_source": per, "pooled_ipw": tot_v / tot_w if tot_w else np.nan,
                                       "pooled_raw": tot_r / tot_w if tot_w else np.nan, "n": tot_w}
    rows5 = [r for r in rows7 if r[0] in SRC5]
    for name, rows, srcs, weighted in (("S7_weighted", rows7, SRC7, True), ("S5_weighted", rows5, SRC5, True),
                                       ("S7_unweighted", rows7, SRC7, False)):
        for cond in (True, False):
            est["glm"][f"{name}_{'cond' if cond else 'uncond'}"] = glm_source_coefs(rows, srcs, Dm, cond, weighted)
    return est


_G = {}


def _init(*a):
    _G["a"] = a


def _rep(mult):
    return one(*_G["a"], mult)


def wald(beta, reps):
    cov = np.cov(np.vstack(reps).T, ddof=1)
    W = float(beta @ np.linalg.solve(cov, beta))
    return W, len(beta), float(stats.chi2.sf(W, len(beta)))


def main():
    L = load()
    X, data, clusters, Dm, dcols, codes, levels = prepare(L)
    full = one(X, data, Dm, codes, levels, None)
    args = (X, data, Dm, codes, levels)
    with ProcessPoolExecutor(max_workers=8, initializer=_init, initargs=args) as ex:
        reps = list(ex.map(_rep, V.boot_multiplicities(clusters, N_BOOT, SEED), chunksize=5))
    res = {"n_loci": int(len(L)), "n_boot": N_BOOT, "n_clusters": int(len(np.unique(clusters))), "covariate_dummies": dcols,
           "labelled": {s: int((data[s][0] & ~np.isnan(data[s][1])).sum()) for s in SRC7}, "tests": {}, "map": {}}
    for k, beta in full["glm"].items():
        W, df, p = wald(beta, [r["glm"][k] for r in reps])
        srcs = SRC5 if k.startswith("S5") else SRC7
        res["tests"][k] = {"reference": srcs[0], "coef": {s: round(float(b), 4) for s, b in zip(srcs[1:], beta)}, "wald": round(W, 3), "df": df, "p": p}
    prim = res["tests"]["S7_weighted_cond"]["p"]
    res["decision"] = "heterogeneity explained by composition" if prim > 0.05 else "source-intrinsic differences remain"
    for key, v in full["map"].items():
        bs = np.array([r["map"][key]["pooled_ipw"] for r in reps], float); bs = bs[np.isfinite(bs)]
        res["map"][key] = {"pooled_ipw": round(v["pooled_ipw"], 4) if np.isfinite(v["pooled_ipw"]) else None,
                           "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)] if len(bs) >= 10 else None,
                           "pooled_raw": round(v["pooled_raw"], 4) if np.isfinite(v["pooled_raw"]) else None, "n_labelled": int(v["n"]),
                           "per_source_ipw": {s: round(t[0], 4) for s, t in v["per_source"].items()},
                           "per_source_n": {s: int(t[2]) for s, t in v["per_source"].items()}}
    json.dump(res, open(OUT / "e2.json", "w"), indent=1, default=float)
    print(json.dumps({"decision": res["decision"], "tests": res["tests"]}, indent=1))


if __name__ == "__main__":
    main()
