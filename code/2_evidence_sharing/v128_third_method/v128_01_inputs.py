"""v128_01 — on the authors' loci only (no label of ours): (a) the released scores are reproduced by their chromosome-held-out models at the early-stopping tree; (b) how often FLAMES's
top gene changes when one input is replaced: CADD set to 0, CADD predicted from VEP and PIP-free columns, MAGMA set to 0; (c) whether a family removed at scoring stays inside states seen in training.
Writes results/v128_third_method/inputs.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v128_third_method/ (F44); amendments named in its code: Amendment 35.
  Raw inputs named in this file or its imports: Data/flames.
  Run: .venv/bin/python code/2_evidence_sharing/v128_third_method/v128_01_inputs.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v128/v128_01_inputs.py
End of reproduction notes.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parent))
import v128_00_gate as G  # noqa: E402

FEATS = [x.strip() for x in open(G.A / "Model/features.txt") if x.strip()]
MODELS = {c: G.booster(G.A / f"LOCO_models/LOCO_chr{c}_model.pkl") for c in range(1, 23)}
pair = lambda *f: [x for y in f for x in (y, "rel_" + y)]  # noqa: E731
FAMILIES = {"EQTL_GTEX": pair("CLPP_GTEX_tissue_weighted_eQTL_sum"), "EQTL_CATALOGUE": pair("mean_CLPP_eQTL_eQTLCatalog_max"), "RQTL_CATALOGUE": pair("max_CLPP_rQTL_eQTLCatalog_max"), "EQTLGEN": pair("CLPP_eQTLgen_sum"), "CODING": pair("VEP_max", "CADD_sum"),
            "REGULATORY": pair("RoadmapEpi_sum", "HACER_PRO-seq_GRO-seq_sum", "HACER_CAGE_max", "Promoter_sum", "F5_ep_sum", "Jung_HiC_sum", "Javierre_HiC_sum", "GeneHancer_sum", "EpiMap_sum", "ABC_CRISPR_sum", "ABC_EP_sum", "cicero_sum"), "MAGMA": pair("MAGMA_Z"), "DISTANCE": ["rel_weighted_distance", "rel_weighted_TSS_distance", "weighted_distance"]}


def score(d):
    """Released LOCO models at their best iteration; d needs FEATS and an integer chromosome column `chrom`."""
    out = np.full(len(d), np.nan)
    for c in np.unique(d.chrom):
        k = (d.chrom == c).to_numpy(); b = MODELS[int(c)]; out[k] = b.predict(xgb.DMatrix(d.loc[k, FEATS].astype(float).to_numpy(), feature_names=FEATS), iteration_range=(0, int(b.attributes()["best_iteration"]) + 1))
    return out


def load(name):
    d = pd.read_csv(G.A / name, sep="\t" if name.endswith("tsv") else ",", low_memory=False)
    if "type" in d:
        d = d[d.type == "protein_coding"]
    d = d.fillna(0).reset_index(drop=True); d["chrom"] = d.chr.astype(str).str.replace("chr", "").astype(float).astype(int); d = d[d.chrom.between(1, 22)].reset_index(drop=True); d["locus_"] = d.filename.astype(str) + "|" + (d.phenotype.astype(str) if "phenotype" in d else ""); return d


def rel(v, locus):
    v = pd.Series(v); hi, lo = v.groupby(locus).transform("max"), v.groupby(locus).transform("min"); return np.where(hi == 0, 0.0, np.where(hi == lo, 1.0, (v - lo) / (hi - lo).where(hi > lo, 1)))


if __name__ == "__main__":
    flat = sorted(x for v in FAMILIES.values() for x in v)
    if flat != sorted(FEATS):
        raise SystemExit(f"families do not partition the features: {set(flat) ^ set(FEATS)}")
    res = {"gate": {}}
    for nm, f in (("calibration loci", "benchmarking_results/calibration/calibration.tsv"), ("three molecular traits", "annotated_loci/3MT_finemap.csv")):
        d = pd.read_csv(G.A / f, sep="\t" if f.endswith("tsv") else ",", low_memory=False); d = d[d.XGB_score.notna()].fillna(0); d["chrom"] = d.chr.astype(str).str.replace("chr", "").astype(float).astype(int); e = np.abs(score(d) - d.XGB_score.to_numpy(float))
        res["gate"][nm] = {"rows": len(d), "identical_to_1e-6": int((e <= 1e-6).sum()), "max_abs_diff": float(e.max())}
    res["gate"]["passes"] = all(v["identical_to_1e-6"] >= .998 * v["rows"] for v in res["gate"].values() if isinstance(v, dict)); print("gate", json.dumps(res["gate"]), flush=True)
    d = pd.concat([load("annotated_loci/all_FLAMES.csv").assign(src="training"), load("annotated_loci/all_L2G.csv").assign(src="expert"), load("benchmarking_results/calibration/calibration.tsv").assign(src="calibration")], ignore_index=True); d["locus_"] = d.src + d.locus_; L = d.locus_
    top = lambda s: pd.Series(s).groupby(L).transform("max") == s  # noqa: E731
    full = score(d); T0 = top(full); res["loci"] = {k: int(v) for k, v in d.groupby("src").locus_.nunique().items()}; res["top_gene_unchanged_pct"] = {}; alt = {}
    x = d.copy(); x[["CADD_sum", "rel_CADD_sum"]] = 0.0; alt["CADD set to 0"] = x
    inside = d.VEP_sum.to_numpy(float) if "VEP_sum" in d else d.VEP_max.to_numpy(float); k = (d.CADD_sum > 0).to_numpy(); fit = np.polyfit(np.log(inside[k & (inside > 0)]), np.log(d.CADD_sum[k & (inside > 0)]), 1); res["cadd_fit"] = [float(v) for v in fit]; x = d.copy(); c = np.where(inside > 0.02, np.exp(np.polyval(fit, np.log(np.maximum(inside, 1e-9)))), 0.0); x["CADD_sum"] = c; x["rel_CADD_sum"] = rel(c, L); alt["CADD predicted from VEP_sum"] = x
    x = d.copy(); x[["MAGMA_Z", "rel_MAGMA_Z"]] = 0.0; alt["MAGMA set to 0"] = x
    for f, cols in FAMILIES.items():
        if f != "MAGMA":
            x = d.copy(); x[cols] = 0.0; alt[f"family removed: {f}"] = x
    for nm, x in alt.items():
        s = score(x); same = (top(s) & T0).groupby(L).any(); sr = d.groupby("locus_").src.first(); res["top_gene_unchanged_pct"][nm] = {"all": 100 * float(same.mean()), **{k: 100 * float(same[sr == k].mean()) for k in ("training", "expert", "calibration")}}; print("top gene unchanged", nm, {k: round(v, 1) for k, v in res["top_gene_unchanged_pct"][nm].items()}, flush=True)
    t = d[d.src == "training"]; r = t.groupby("locus_")[[c for v in FAMILIES.values() for c in v]].sum(); res["loci_in_training_where_family_is_entirely_absent_pct"] = {f: 100 * float((r[v] == 0).all(axis=1).mean()) for f, v in FAMILIES.items()}; print("training loci with the whole family absent %", {k: round(v, 1) for k, v in res["loci_in_training_where_family_is_entirely_absent_pct"].items()})
    g = {f: 0.0 for f in FAMILIES}
    for b in MODELS.values():
        q = b.get_score(importance_type="total_gain"); tot = sum(q.values())
        for f, v in FAMILIES.items():
            g[f] += 100 * sum(q.get(c, 0) for c in v) / tot / 22
    res["gain_share_pct"] = g; print("gain share %", {k: round(v, 1) for k, v in g.items()}); json.dump(res, open(G.OUT / "inputs.json", "w"), indent=1)
