"""v100_04 — claim 5 / A5: leakage-clean deployment ceiling. Does a non-L2G supervised integrator beat
nearest gene at unique-gene loci (gene component = a single locus)? Pooled FinnGen + ENCODE-rE2G, seeds 0-49.

Design A (primary): train and evaluate within the unique loci, strict LOGO (OOF jobs *_unique__*).
Design B (sensitivity): train strict LOGO on all loci, evaluate the unique loci (finngen__ABC_int100, e2g__XGB22).
Estimator: mean over loci of the seed-mean per-locus (integrator - distance) top-1 difference; 95% CI by paired
bootstrap over loci stratified by benchmark (10,000 resamples); MDE80 = 2.80 SD(d)/sqrt(n). Amendment 1.
Writes results/v100_corrected/claim5_deployment.json

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_corrected/ (F17); amendments named in its code: Amendment 1, Amendment 3, Amendment 18, Amendment 4.
  Result: results/v100_crispri_fix/ (F12, F15, F16, F18, F23, F26, F27); amendments named in its code: Amendment 18.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_04_deployment.py  (logged runtime 2 s, logs/A18/v100_04_deployment.log)
  Run: V100_CRISPRI_FIX=1 .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_04_deployment.py  (logged runtime 2 s, logs/A18/v100_04_deployment.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v100_04_deployment.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
from v100_02_stats import baselines, load_oof, top1_matrix  # noqa: E402
from lib.evalstats import (boot_mean_ci, cluster_boot_weights, mcnemar_expected, mde80_paired, pct_ci,  # noqa: E402
                           pvalue_distribution, seed_summary, top1_per_locus)

OUT = D.OUT
N_BOOT = 10000
BOOT_SEED = 20261211


def per_bench(job, frame_key, eval_loci=None):
    rows, preds, meta = load_oof(job)
    T = top1_matrix(rows, preds["LOGO"])
    loci = np.array(sorted(rows.locus.unique()))
    fr, base = baselines(frame_key)
    if frame_key in ("finngen", "e2g") and len(fr) != len(rows):  # unique-subset jobs: subset the frame
        fr = fr[fr.locus.isin(set(loci))].reset_index(drop=True)
        dist_scores = fr["distance_score" if frame_key == "finngen" else "negdist"].to_numpy()
    else:
        dist_scores = base["distance"]
    if not np.array_equal(fr["locus"].astype(str).to_numpy(), rows["locus"].to_numpy()):
        raise RuntimeError(f"{job}: row misalignment")
    dist = top1_per_locus(rows, dist_scores).reindex(loci).to_numpy()
    if eval_loci is not None:
        m = np.isin(loci, eval_loci)
        T, dist, loci = T[:, m], dist[m], loci[m]
    return {"loci": loci, "T": T, "dist": dist, "job": job, "features": meta["features"], "model": meta["model"]}


def summarize(parts, label):
    Ds = [p["T"].mean(0) - p["dist"] for p in parts]
    d = np.concatenate(Ds)
    strata = np.concatenate([np.full(len(x), i) for i, x in enumerate(Ds)])
    W = cluster_boot_weights(np.arange(len(d)), N_BOOT, BOOT_SEED, strata=strata)
    est, ci = boot_mean_ci(d, W)
    bm = (W @ d) / W.sum(1)
    out = {"design": label, "per_benchmark": [], "pooled": {}}
    for p, di in zip(parts, Ds):
        Wi = cluster_boot_weights(np.arange(len(di)), N_BOOT, BOOT_SEED)
        e_i, c_i = boot_mean_ci(di, Wi)
        mc = [mcnemar_expected(p["T"][s], p["dist"]) for s in range(p["T"].shape[0])]
        out["per_benchmark"].append({
            "job": p["job"], "n_loci": int(len(di)), "integrator_top1_seed_mean": round(float(p["T"].mean()), 4),
            "distance_top1": round(float(p["dist"].mean()), 4), "adv_pp": round(100 * e_i, 2),
            "ci95_pp": [round(100 * c_i[0], 2), round(100 * c_i[1], 2)], "MDE80_pp": round(100 * mde80_paired(di), 2),
            "per_seed_adv_pp": {k: (round(100 * v, 2) if k != "n_seeds" else v) for k, v in seed_summary((p["T"] - p["dist"]).mean(1)).items()},
            "mcnemar_p_per_seed": pvalue_distribution([m["p"] for m in mc]), "features": p["features"], "model": p["model"]})
    Tall = np.concatenate([p["T"] for p in parts], axis=1); dall = np.concatenate([p["dist"] for p in parts])
    mc = [mcnemar_expected(Tall[s], dall) for s in range(Tall.shape[0])]
    out["pooled"] = {"n_loci": int(len(d)), "adv_pp": round(100 * est, 2), "ci95_pp": [round(100 * ci[0], 2), round(100 * ci[1], 2)],
                     "one_sided_upper95_pp": round(100 * float(np.percentile(bm, 95)), 2),
                     "MDE80_pp": round(100 * mde80_paired(d), 2),
                     "per_seed_adv_pp": {k: (round(100 * v, 2) if k != "n_seeds" else v) for k, v in seed_summary((Tall - dall).mean(1)).items()},
                     "mcnemar_p_per_seed": pvalue_distribution([m["p"] for m in mc]),
                     "bootstrap": {"resamples": N_BOOT, "seed": BOOT_SEED, "stratified_by": "benchmark", "unit": "locus"}}
    return out


def main():
    fgA = per_bench("finngen_unique__ABC_int100", "finngen")
    eA = per_bench("e2g_unique__XGB22", "e2g")
    fgB = per_bench("finngen__ABC_int100", "finngen", eval_loci=fgA["loci"])
    eB = per_bench("e2g__XGB22", "e2g", eval_loci=eA["loci"])
    if not (np.array_equal(fgA["loci"], fgB["loci"]) and np.array_equal(eA["loci"], eB["loci"])):
        raise RuntimeError("design A/B evaluate different loci")
    res = {"unique_locus_definition": "gene component (union-find over positive genes) contains only this locus",
           "design_A_within_unique_subset": summarize([fgA, eA], "A: train+evaluate within unique loci (primary)"),
           "design_B_train_all_eval_unique": summarize([fgB, eB], "B: train strict LOGO on all loci, evaluate unique loci")}
    json.dump(res, open(OUT / "claim5_deployment.json", "w"), indent=1)
    for k in ("design_A_within_unique_subset", "design_B_train_all_eval_unique"):
        p = res[k]["pooled"]
        print(f"[v100_04] {k}: n={p['n_loci']} adv {p['adv_pp']} pp CI {p['ci95_pp']} MDE80 {p['MDE80_pp']} | "
              + "; ".join(f"{b['job']} n={b['n_loci']} {b['adv_pp']} {b['ci95_pp']}" for b in res[k]["per_benchmark"]))


if __name__ == "__main__":
    main()
