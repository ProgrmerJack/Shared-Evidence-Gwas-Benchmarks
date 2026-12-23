"""v100_02 — corrected statistics for claims 1-4 and A3/A4 from the deposited out-of-fold predictions
(results/v100_corrected/oof/*.npz written by v100_01). Definitions: analysis notes, Amendment 1.

For each benchmark x model: seed-mean top-1 per scheme with component-cluster bootstrap CI, seed SD/range,
paired differences between schemes and against untrained baselines (with per-seed McNemar distribution),
pooled AUPRC / mean per-locus AUPRC / pooled AUROC on the same predictions (A4). Claim 3 (LOTO strata)
and A3 (reuse dose-response) are computed here too.

Writes results/v100_corrected/stats_<job>.json, claim3_loto.json, a3_reuse_dose_response.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_corrected/ (F17); amendments named in its code: Amendment 1, Amendment 3, Amendment 18, Amendment 4.
  Result: results/v100_crispri_fix/ (F12, F15, F16, F18, F23, F26, F27); amendments named in its code: Amendment 18.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_02_stats.py  (logged runtime 8 min, logs/A18/v100_02_stats.log)
  Run: V100_CRISPRI_FIX=1 .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_02_stats.py  (logged runtime 8 min, logs/A18/v100_02_stats.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v100_02_stats.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
from lib.evalstats import (boot_mean_ci, cluster_boot_weights, mcnemar_expected, pct_ci, per_locus_ap,  # noqa: E402
                           pvalue_distribution, seed_summary, top1_per_locus, weighted_ap, weighted_auroc)
from lib.splits import gene_components  # noqa: E402

OUT = D.OUT
BOOT_SEED = 20261211
B_TOP1 = 2000
B_RANK = 1000
PAIRS = [("LOLO", "LOGO"), ("LOLO", "LOCO"), ("LOCO", "LOGO"), ("LOTO", "LOGO"), ("LOLO", "LOTO")]


def load_oof(job):
    z = np.load(OUT / "oof" / f"{job}.npz", allow_pickle=False)
    meta = json.load(open(OUT / "oof" / f"{job}.json"))
    rows = pd.DataFrame({"locus": z["locus"], "gene": z["gene"], "y": z["y"], "trait": z["trait"], "chrom": z["chrom"]})
    preds = {s: z[s] for s in meta["schemes"]}
    return rows, preds, meta


def baselines(frame_key):
    """Untrained scores aligned to the job's rows: dict name -> score array."""
    if frame_key == "finngen":
        f, _ = D.load_finngen(with_cs2g=True)
        return f, {"distance": f["distance_score"].to_numpy(), "L2G_raw": f["l2g_2025_score"].to_numpy(),
                   "cS2G_raw": f["cs2g_score"].to_numpy()}
    if frame_key == "e2g":
        f, _, _ = D.load_e2g()
        return f, {"distance": f["negdist"].to_numpy()}
    if frame_key == "flames":
        f, _, _ = D.load_flames()
        return f, {"distance": -f["weighted_distance"].astype(float).to_numpy()}
    raise ValueError(frame_key)


def r4(x):
    return None if x is None else round(float(x), 4)


def pp(est_ci):
    est, ci = est_ci
    return {"est_pp": round(100 * est, 2), "ci95_pp": [round(100 * ci[0], 2), round(100 * ci[1], 2)]}


def top1_matrix(rows, P):
    """(n_seeds, n_loci) expected top-1 per locus; loci sorted."""
    return np.vstack([top1_per_locus(rows, P[s]).to_numpy() for s in range(P.shape[0])])


def analyze(job):
    t0 = time.time()
    rows, preds, meta = load_oof(job)
    fr, base = baselines(meta["frame"])
    if not (np.array_equal(fr["locus"].astype(str).to_numpy(), rows["locus"].to_numpy())
            and np.array_equal(fr["gene"].astype(str).to_numpy(), rows["gene"].to_numpy())):
        raise RuntimeError(f"{job}: OOF rows do not align with the benchmark frame")
    loci = np.array(sorted(rows["locus"].unique()))
    _, lc = gene_components(rows)
    clusters = np.array([lc[l] for l in loci])
    W = cluster_boot_weights(clusters, B_TOP1, BOOT_SEED)
    T = {s: top1_matrix(rows, P) for s, P in preds.items()}
    Tb = {b: top1_per_locus(rows, sc).to_numpy() for b, sc in base.items()}
    res = {"job": job, "n_loci": int(len(loci)), "n_rows": int(len(rows)), "n_components": int(len(set(clusters))),
           "n_seeds": int(len(meta["seeds"])), "seeds": [meta["seeds"][0], meta["seeds"][-1]],
           "features": meta["features"], "model": meta["model"], "leak_report_seed0": meta["leak_report_seed0"],
           "reuse": D.reuse_density(rows), "bootstrap": {"top1_resamples": B_TOP1, "rank_metric_resamples": B_RANK,
                                                         "seed": BOOT_SEED, "cluster": "gene component"}}
    res["top1"] = {}
    for s, M in T.items():
        est, ci = boot_mean_ci(M.mean(0), W)
        res["top1"][s] = {"seed_mean": r4(est), "ci95": [r4(ci[0]), r4(ci[1])], "per_seed": seed_summary(M.mean(1))}
    for b, v in Tb.items():
        est, ci = boot_mean_ci(v, W)
        res["top1"][f"untrained_{b}"] = {"value": r4(est), "ci95": [r4(ci[0]), r4(ci[1])]}
    res["differences"] = {}
    comps = [(a, b_) for a, b_ in PAIRS if a in T and b_ in T] + [(s, f"untrained_{b}") for s in T for b in Tb]
    for a, b_ in comps:
        A = T[a]
        Bm = T[b_] if b_ in T else np.broadcast_to(Tb[b_.replace("untrained_", "")], A.shape)
        dS = A - Bm
        mc = [mcnemar_expected(A[i], Bm[i]) for i in range(A.shape[0])]
        res["differences"][f"{a}_minus_{b_}"] = {**pp(boot_mean_ci(dS.mean(0), W)),
                                                  "per_seed_pp": {k: (round(100 * v, 2) if isinstance(v, float) else v)
                                                                  for k, v in seed_summary(dS.mean(1)).items()},
                                                  "mcnemar_p_per_seed": pvalue_distribution([m["p"] for m in mc]),
                                                  "b10_b01_median": [float(np.median([m["b10"] for m in mc])),
                                                                     float(np.median([m["b01"] for m in mc]))]}
    # ---------------- A4: ranking metrics on the same out-of-fold predictions
    Wr = W[:B_RANK]
    li = pd.Series(np.arange(len(loci)), index=loci)
    row_locus = li[rows["locus"].to_numpy()].to_numpy()
    Wrows = Wr[:, row_locus].astype(float)
    y = rows["y"].to_numpy(float)
    rank = {}
    for s, P in preds.items():
        ap = np.empty((P.shape[0], B_RANK)); au = np.empty((P.shape[0], B_RANK))
        ap0 = np.empty(P.shape[0]); au0 = np.empty(P.shape[0]); pl = []
        for i in range(P.shape[0]):
            ap0[i] = weighted_ap(P[i], y, np.ones((1, len(y))))[0]
            au0[i] = weighted_auroc(P[i], y, np.ones((1, len(y))))[0]
            ap[i] = weighted_ap(P[i], y, Wrows)
            au[i] = weighted_auroc(P[i], y, Wrows)
            pl.append(per_locus_ap(rows, P[i]).reindex(loci).to_numpy())
        rank[s] = {"ap0": ap0, "au0": au0, "ap": ap, "au": au, "pl": np.vstack(pl)}
    pl_mask = ~np.isnan(rank[next(iter(rank))]["pl"][0])
    Wpl = W[:, pl_mask]
    res["rank_metrics"] = {"n_loci_with_negative": int(pl_mask.sum())}
    for s, r in rank.items():
        res["rank_metrics"][s] = {"pooled_AUPRC": {"seed_mean": r4(r["ap0"].mean()), "ci95": [r4(x) for x in pct_ci(r["ap"].mean(0))],
                                                   "per_seed": seed_summary(r["ap0"])},
                                  "pooled_AUROC": {"seed_mean": r4(r["au0"].mean()), "ci95": [r4(x) for x in pct_ci(r["au"].mean(0))]},
                                  "mean_per_locus_AUPRC": {"seed_mean": r4(np.nanmean(r["pl"][:, pl_mask])),
                                                           "ci95": [r4(x) for x in boot_mean_ci(r["pl"][:, pl_mask].mean(0), Wpl)[1]]}}
    for a, b_ in [(a, b_) for a, b_ in PAIRS if a in rank and b_ in rank]:
        A, Bq = rank[a], rank[b_]
        dpl = (A["pl"][:, pl_mask] - Bq["pl"][:, pl_mask]).mean(0)
        top = res["differences"][f"{a}_minus_{b_}"]
        res["rank_metrics"][f"{a}_minus_{b_}"] = {
            "pooled_AUPRC_pp": {"est_pp": round(100 * float((A["ap0"] - Bq["ap0"]).mean()), 2),
                                "ci95_pp": [round(100 * x, 2) for x in pct_ci((A["ap"] - Bq["ap"]).mean(0))],
                                "per_seed_sd_pp": round(100 * float((A["ap0"] - Bq["ap0"]).std(ddof=1)), 2)},
            "pooled_AUROC_pp": {"est_pp": round(100 * float((A["au0"] - Bq["au0"]).mean()), 2),
                                "ci95_pp": [round(100 * x, 2) for x in pct_ci((A["au"] - Bq["au"]).mean(0))]},
            "mean_per_locus_AUPRC_pp": pp(boot_mean_ci(dpl, Wpl)),
            "top1_pp": top["est_pp"],
            # AUPRC inflation minus top-1 inflation, same resamples (paired), to test "as much or more"
            "AUPRC_minus_top1_inflation_pp": {
                "est_pp": round(100 * float((A["ap0"] - Bq["ap0"]).mean() - (T[a] - T[b_]).mean()), 2),
                "ci95_pp": [round(100 * x, 2) for x in pct_ci((A["ap"] - Bq["ap"]).mean(0)
                                                                - (Wr @ (T[a] - T[b_]).mean(0)) / Wr.sum(1))]}}
    res["wall_seconds"] = round(time.time() - t0, 1)
    return res, rows, T, Tb, loci, W, lc


def claim3(rows, T, Tb, loci, W, label):
    """LOTO advantage over distance by cross-trait recurrence of the locus's positive gene(s)."""
    pos = rows[rows.y == 1].drop_duplicates(["locus", "gene", "trait"])
    loc_traits = rows.groupby("locus")["trait"].agg(lambda x: set(x)).to_dict()
    gene_traits = {}
    for l, g in pos[["locus", "gene"]].drop_duplicates().itertuples(index=False):
        gene_traits.setdefault(g, set()).update(loc_traits[l])
    loc_genes = pos.groupby("locus")["gene"].agg(lambda x: set(x)).to_dict()
    cross = np.array([any(gene_traits[g] - loc_traits[l] for g in loc_genes[l]) for l in loci])
    multi = np.array([len(loc_traits[l]) > 1 for l in loci])
    out = {"benchmark": label, "n_loci": int(len(loci)), "n_cross_trait_recurrent": int(cross.sum()),
           "n_not_cross_trait_recurrent": int((~cross).sum()), "n_loci_in_2plus_traits": int(multi.sum())}
    dist = Tb["distance"]
    for scheme in ("LOTO", "LOGO", "LOLO"):
        adv = T[scheme].mean(0) - dist
        for lab, m in (("all", np.ones_like(cross)), ("cross_trait_recurrent", cross), ("not_cross_trait_recurrent", ~cross)):
            Wm = W[:, m]
            out[f"{scheme}_vs_distance_{lab}"] = {"n": int(m.sum()), **pp(boot_mean_ci(adv[m], Wm)),
                                                  "mcnemar_seed0": mcnemar_expected(T[scheme][0][m], dist[m])}
        # stratum difference, paired over the same resamples
        a1 = (W[:, cross] @ adv[cross]) / W[:, cross].sum(1); a0 = (W[:, ~cross] @ adv[~cross]) / W[:, ~cross].sum(1)
        out[f"{scheme}_stratum_difference_pp"] = {"est_pp": round(100 * float(adv[cross].mean() - adv[~cross].mean()), 2),
                                                  "ci95_pp": [round(100 * x, 2) for x in pct_ci(a1 - a0)]}
    d = (T["LOTO"] - T["LOGO"]).mean(0)
    out["LOTO_minus_LOGO"] = pp(boot_mean_ci(d, W))
    keep = ~multi
    out["sensitivity_excluding_loci_in_2plus_traits"] = {
        "n": int(keep.sum()), "LOTO_minus_LOGO": pp(boot_mean_ci(d[keep], W[:, keep])),
        "LOTO_vs_distance": pp(boot_mean_ci((T["LOTO"].mean(0) - dist)[keep], W[:, keep]))}
    out["LOTO_identical_across_seeds"] = bool(np.allclose(T["LOTO"], T["LOTO"][0]))
    return out


def a3(rows, T, loci, W, lc):
    pos = rows[rows.y == 1].drop_duplicates(["locus", "gene"])
    per_gene = pos.groupby("gene")["locus"].nunique()
    reuse = pos.assign(r=pos.gene.map(per_gene)).groupby("locus")["r"].max().reindex(loci).to_numpy()
    d = (T["LOLO"] - T["LOGO"]).mean(0)
    bins = {"1": reuse == 1, "2": reuse == 2, "3-4": (reuse >= 3) & (reuse <= 4), ">=5": reuse >= 5}
    out = {"model": "finngen__L2G_int", "locus_reuse_definition": "max over positive genes of #positive-bearing loci",
           "bins": {}}
    for k, m in bins.items():
        out["bins"][k] = {"n_loci": int(m.sum()), "n_components": int(len({lc[l] for l in loci[m]})),
                          "LOLO": r4(T["LOLO"].mean(0)[m].mean()), "LOGO": r4(T["LOGO"].mean(0)[m].mean()),
                          "inflation": pp(boot_mean_ci(d[m], W[:, m]))}
    rho = stats.spearmanr(reuse, d).statistic
    rb = []
    for b in range(W.shape[0]):
        idx = np.repeat(np.arange(len(loci)), W[b])
        rb.append(stats.spearmanr(reuse[idx], d[idx]).statistic)
    out["spearman_rho"] = {"est": r4(rho), "ci95_cluster_bootstrap": [r4(x) for x in pct_ci(rb)]}
    import statsmodels.api as sm
    X = sm.add_constant(np.log2(reuse.astype(float)))
    ols = sm.OLS(d, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(np.array([lc[l] for l in loci]))[0]})
    out["ols_slope_per_log2_reuse_pp"] = {"est_pp": round(100 * float(ols.params[1]), 2),
                                          "ci95_pp_cluster_robust": [round(100 * float(x), 2) for x in ols.conf_int()[1]],
                                          "p_cluster_robust": float(ols.pvalues[1]), "n_clusters": int(len(set(lc.values())))}
    return out


def main():
    jobs = ["finngen__L2G_int", "finngen__ABC_int", "finngen__cS2G_int", "finngen__logistic_L2G", "e2g__XGB22", "flames__native"]
    c3 = {}
    for job in jobs:
        res, rows, T, Tb, loci, W, lc = analyze(job)
        json.dump(res, open(OUT / f"stats_{job}.json", "w"), indent=1)
        d = res["differences"]
        print(f"[v100_02] {job}: " + ", ".join(f"{s} {res['top1'][s]['seed_mean']}" for s in T) +
              f" | LOLO-LOGO {d['LOLO_minus_LOGO']['est_pp']} {d['LOLO_minus_LOGO']['ci95_pp']} ({res['wall_seconds']}s)", flush=True)
        if job == "e2g__XGB22":
            c3["E2G"] = claim3(rows, T, Tb, loci, W, "ENCODE-rE2G")
        if job == "finngen__L2G_int":
            c3["FinnGen_secondary"] = claim3(rows, T, Tb, loci, W, "FinnGen (4 traits; secondary)")
            json.dump(a3(rows, T, loci, W, lc), open(OUT / "a3_reuse_dose_response.json", "w"), indent=1)
    json.dump(c3, open(OUT / "claim3_loto.json", "w"), indent=1)
    print("[v100_02] wrote stats_*.json, claim3_loto.json, a3_reuse_dose_response.json")


if __name__ == "__main__":
    main()
