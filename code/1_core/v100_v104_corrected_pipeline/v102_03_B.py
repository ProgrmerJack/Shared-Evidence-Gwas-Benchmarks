"""v102_03 — B (headline): selection-corrected rate at which the nearest gene is the causal gene (Amendment 6).

Per universe (UKB primary, FinnGen replication), per label source (single-call loci), per rater (nearest TSS gene =
primary; gene-body nearest = sensitivity; 2nd / 3rd nearest = placebo; OT L2G 25.12 top gene = second rater; a uniformly
random candidate = negative control): raw accuracy among labelled loci and the inverse-probability-weighted (Hajek)
estimate for the whole universe, propensity = logistic regression of 'labelled by this source' on locus geometry
(v102_lib.features), weights capped at the 99th percentile of labelled weights. Joint gene-cluster bootstrap (clusters
link loci sharing any nearest/called/L2G gene), propensities refitted in every replicate. Writes results/v102/B_<U>.json

Reproduction (see reproduce/manifest.yaml):
  Result: results/v102/ (F10, F11, F25, F29, F30); amendments named in its code: Amendment 7, Amendment 6, Amendment 17, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_03_B.py  (logged runtime 80 s, logs/A21/v102_03_B.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v102_03_B.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
import v102_lib as V  # noqa: E402

import os
OUT = D.REPO / "results" / "v102"
N_BOOT = 500
TEST = os.environ.get("V102_TEST") == "1"  # code test only: no coloc source, 20 replicates, output to scratch
if TEST:
    N_BOOT = 20
SEED = 20261212
RATERS = ["nearest1", "nearest_body", "nearest2", "nearest3", "l2g_top", "random_candidate"]


def load(u):
    L = pd.read_parquet(OUT / f"loci_{u}.parquet")
    coloc = OUT / f"coloc_calls_{u}.parquet"
    if coloc.exists():
        c = pd.read_parquet(coloc)
        L = L.merge(c, on="studyLocusId", how="left")
        L["call_pqtl_coloc"] = L["call_pqtl_coloc"].apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    elif TEST:
        L["call_pqtl_coloc"] = [[] for _ in range(len(L))]
    else:
        raise FileNotFoundError(f"{coloc} missing (run v102_02)")
    rng = np.random.default_rng(SEED)
    L["random_candidate"] = [[c[rng.integers(len(c))]] for c in L.candidates]
    for col in ["nearest1", "nearest2", "nearest3", "nearest_body", "l2g_top"] + [f"call_{s}" for s in V.SOURCES]:
        L[col] = L[col].apply(lambda x: list(x) if x is not None else [])
    return L


def prepare(L):
    X = V.features(L)
    data = {}
    for s in V.SOURCES:
        lab = (L[f"call_{s}"].str.len() == 1).to_numpy()
        called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]
        ys = {r: V.correctness(L[r], called) for r in RATERS}
        ys["chance"] = np.array([1.0 / n for n in L.n_candidates])  # analytic expectation for the random-candidate control
        anyc = L[f"call_{s}"].str.len() > 0
        ys["nearest1_anycall"] = np.where(anyc, [len(set(a) & set(b)) / len(a) if len(a) else np.nan  # registered tie rule (Amendment 7 D6)
                                                 for a, b in zip(L.nearest1, L[f"call_{s}"])], np.nan)
        data[s] = (lab, ys, anyc.to_numpy())
    genes = [set(a) | set(b) | set(c) | set().union(*[set(L[f"call_{s}"].iat[i]) for s in V.SOURCES])
             for i, (a, b, c) in enumerate(zip(L.nearest1, L.nearest2, L.l2g_top))]
    clusters = V.gene_clusters([list(g) for g in genes])
    return X, data, clusters


def estimates(X, data, mult=None):
    out = {}
    for s, (lab, ys, anyc) in data.items():
        if lab.sum() < 5:
            continue
        p = V.propensity(X, lab, sample_weight=mult)
        pa = V.propensity(X, anyc, sample_weight=mult) if anyc.sum() >= 5 else None
        r = {}
        for k, y in ys.items():
            if k == "nearest1_anycall":
                if pa is not None:
                    r[k] = V.hajek(y, pa, anyc, mult)[0]
                continue
            m = np.ones(len(y)) if mult is None else mult
            use = lab & ~np.isnan(y) & (m > 0)
            r[k + "_raw"] = float(np.sum(m[use] * y[use]) / np.sum(m[use])) if use.sum() else np.nan
            r[k + "_ipw"] = V.hajek(y, p, lab, mult)[0]
            for cap in (0.95, None):
                r[k + f"_ipw_cap{cap}"] = V.hajek(y, p, lab, mult, cap_q=cap)[0]
        out[s] = r
    return out


_G = {}


def _init(X, data):
    _G["X"], _G["data"] = X, data


def _rep(mult):
    return estimates(_G["X"], _G["data"], mult)


def pooled(theta, var):
    """Inverse-variance pooled mean. Sources with zero / non-finite variance or estimate cannot be weighted; they are
    returned in 'excluded' (Amendment 7 D3) instead of being dropped silently."""
    w = {s: 1 / v for s, v in var.items() if np.isfinite(v) and v > 0 and np.isfinite(theta[s])}
    excluded = sorted(set(var) - set(w))
    if not w:
        raise ValueError("no source can be weighted")
    tot = sum(w.values())
    return sum(w[s] * theta[s] for s in w) / tot, w, excluded


def pool_block(full, reps, srcs, rater):
    blk = {}
    for kind in ("raw", "ipw"):
        key = f"{rater}_{kind}"
        th = {s: full[s][key] for s in srcs}
        var = {s: np.nanvar([r[s][key] for r in reps if s in r], ddof=1) for s in srcs}
        if not th:
            continue
        pe, w, excl = pooled(th, var)
        Q = sum(w[s] * (th[s] - pe) ** 2 for s in w); dfree = len(w) - 1
        pb = []
        for r in reps:
            vals = [(w[s], r[s][key]) for s in w if s in r and np.isfinite(r[s][key])]
            if vals:
                pb.append(sum(a * b for a, b in vals) / sum(a for a, _ in vals))
        blk[kind] = {"per_source": {s: round(th[s], 4) for s in w}, "pooled": round(pe, 4),
                     "pooled_ci95": [round(float(np.percentile(pb, 2.5)), 4), round(float(np.percentile(pb, 97.5)), 4)],
                     "Q": round(Q, 3), "df": dfree, "Q_p": float(stats.chi2.sf(Q, dfree)) if dfree > 0 else None,
                     "max_abs_dev_from_pooled": round(max(abs(th[s] - pe) for s in w), 4),
                     "excluded_zero_variance": excl}
        if kind == "ipw" and len(w) > 1:
            loso = {}
            for s in w:
                rest = {k: th[k] for k in w if k != s}
                pe2, _, _ = pooled(rest, {k: var[k] for k in rest})
                loso[s] = round(pe2, 4)
            blk["ipw"]["leave_one_source_out"] = loso
    if "raw" in blk and "ipw" in blk:
        ip, rw = blk["ipw"], blk["raw"]
        blk["convergent"] = bool(ip["Q_p"] is not None and ip["Q_p"] > 0.05 and ip["max_abs_dev_from_pooled"] <= 0.10
                                 and rw["Q_p"] is not None and rw["Q_p"] < 0.05)
    return blk


def analyse_frame(L, u):
    X, data, clusters = prepare(L)
    full = estimates(X, data)
    reps = []
    with ProcessPoolExecutor(max_workers=int(os.environ.get("V102_WORKERS", "8")), initializer=_init, initargs=(X, data)) as ex:
        reps = list(ex.map(_rep, V.boot_multiplicities(clusters, N_BOOT, SEED), chunksize=5))
    res = {"universe": u, "n_loci": int(len(L)), "n_clusters": int(len(np.unique(clusters))), "n_boot": N_BOOT, "sources": {}}
    for s, (lab, ys, anyc) in data.items():
        e = {"n_single_call": int(lab.sum()), "n_any_call": int(anyc.sum())}
        if s not in full:
            res["sources"][s] = e; continue
        for k, v in full[s].items():
            bs = np.array([r[s][k] for r in reps if s in r and k in r[s]], float)
            bs = bs[np.isfinite(bs)]
            e[k] = {"est": round(v, 4) if np.isfinite(v) else None,
                    "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)] if len(bs) >= 10 else None,
                    "se": round(float(bs.std(ddof=1)), 4) if len(bs) >= 10 else None}
        lab_l2g = lab & ~np.isnan(ys["l2g_top"])
        e["n_single_call_with_l2g_pick"] = int(lab_l2g.sum())
        X_ess = V.hajek(ys["nearest1"], V.propensity(X, lab), lab)[1]
        e["ess_nearest1_ipw"] = round(X_ess, 1)
        # distance-tertile stability (raw accuracy within strata)
        tert = pd.qcut(L.d_nearest_tss.rank(method="first"), 3, labels=["T1_near", "T2", "T3_far"]).to_numpy()
        e["raw_nearest1_by_distance_tertile"] = {str(t): (round(float(np.nanmean(ys["nearest1"][lab & (tert == t)])), 4)
                                                          if (lab & (tert == t)).sum() else None, int((lab & (tert == t)).sum())) for t in ["T1_near", "T2", "T3_far"]}
        res["sources"][s] = e
    # pooled / heterogeneity / convergence for each rater, over eligible sources
    elig = [s for s in data if data[s][0].sum() >= V.MIN_LABELLED and s in full]
    res["eligible_sources"] = elig
    for rater in RATERS:
        res[f"pooled_{rater}"] = pool_block(full, reps, elig, rater)
    # placebo decay per source (IPW): nearest1 > nearest2 > nearest3 and sum <= 1
    res["placebo_decay"] = {s: {"theta1": full[s]["nearest1_ipw"], "theta2": full[s]["nearest2_ipw"], "theta3": full[s]["nearest3_ipw"],
                                "decays": bool(full[s]["nearest1_ipw"] > full[s]["nearest2_ipw"] > full[s]["nearest3_ipw"]),
                                "sum_le_1": bool(full[s]["nearest1_ipw"] + full[s]["nearest2_ipw"] + full[s]["nearest3_ipw"] <= 1.0)} for s in elig}
    # negative control: random candidate vs its analytic chance level
    nc = {}
    for s in elig:
        ci = res["sources"][s]["random_candidate_ipw"]["ci95"]; ch = full[s]["chance_ipw"]
        nc[s] = {"random_candidate_ipw": round(full[s]["random_candidate_ipw"], 4), "chance_level_ipw": round(ch, 4),
                 "passes": bool(ci[0] <= ch <= ci[1])}
    res["negative_control"] = nc
    return res, full, reps, data, X


def analyse(u):
    """Registered B plus the Amendment 7 positivity diagnostic and the two POST-HOC analyses."""
    L = load(u)
    res, full, reps, data, X = analyse_frame(L, u)
    tc = V.trait_classes(L).to_numpy()
    classes = sorted(set(tc))
    pos = {}
    for s, (lab, ys, anyc) in data.items():
        if lab.sum() < 5:
            pos[s] = {"n_single_call": int(lab.sum()), "evaluable": False}; continue
        p = V.propensity(X, lab)
        by = {c: {"universe_share": round(float((tc == c).mean()), 4), "n_labelled": int((lab & (tc == c)).sum())} for c in classes}
        unsupported = sum(v["universe_share"] for v in by.values() if v["n_labelled"] < 5)
        pos[s] = {"n_single_call": int(lab.sum()), "sum_inverse_propensity_uncapped": round(float(np.sum(1 / p[lab])), 1),
                  "universe_n": int(len(L)), "by_trait_class": by, "universe_share_in_classes_with_lt5_labelled": round(unsupported, 4),
                  "positivity_violated": bool(unsupported > 0.05)}
    res["positivity"] = pos
    elig = res["eligible_sources"]
    ok_src = [s for s in elig if not pos[s].get("positivity_violated", True)]
    res["POSTHOC_b_convergence_on_sources_without_positivity_violation"] = {
        "note": "POST-HOC (Amendment 7): registered convergence rule on eligible sources without a positivity violation",
        "sources": ok_src, **({"pooled_nearest1": pool_block(full, reps, ok_src, "nearest1")} if len(ok_src) >= 2 else {})}
    keep = [c for c in classes if all((data[s][0] & (tc == c)).sum() >= 5 for s in elig)]
    sub = {"note": "POST-HOC (Amendment 7): B restricted to trait classes where every eligible source has >= 5 single-call loci",
           "trait_classes": keep}
    if keep:
        Ls = L[np.isin(tc, keep)].reset_index(drop=True)
        rs, *_ = analyse_frame(Ls, u)
        sub.update({"n_loci": rs["n_loci"], "eligible_sources": rs["eligible_sources"], "pooled_nearest1": rs["pooled_nearest1"],
                    "per_source": {s: {k: rs["sources"][s].get(k) for k in ("n_single_call", "nearest1_raw", "nearest1_ipw")}
                                   for s in rs["sources"]}})
    res["POSTHOC_a_restricted_trait_classes"] = sub
    dest = Path(os.environ.get("V102_TEST_OUT", "/tmp")) / f"B_{u}_TEST.json" if TEST else OUT / f"B_{u}.json"
    json.dump(res, open(dest, "w"), indent=1, default=float)
    return res


def main():
    for u in (("FinnGen",) if TEST else ("UKB", "FinnGen")):
        r = analyse(u)
        p = r["pooled_nearest1"]
        print(u, "eligible", r["eligible_sources"], "| raw", p.get("raw", {}).get("per_source"), "| ipw", p.get("ipw", {}).get("per_source"),
              "| pooled ipw", p.get("ipw", {}).get("pooled"), p.get("ipw", {}).get("pooled_ci95"), "| convergent", p.get("convergent"), flush=True)


if __name__ == "__main__":
    main()
