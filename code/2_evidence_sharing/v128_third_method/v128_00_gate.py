"""v128_00 — FLAMES model gate (Amendment 35, feasibility). The released XGBoost booster is lifted out of its pickle container with pickletools (opcodes are
listed, nothing is executed or unpickled) and scored on the authors' annotated benchmark loci; its scores must equal the XGB scores the authors released for the
same loci. Also asks, on the authors' loci only, what a missing input means. No label of ours is read. Writes results/v128_third_method/gate.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v128_third_method/ (F44); amendments named in its code: Amendment 35.
  Raw inputs named in this file or its imports: Data/flames.
  Run: .venv/bin/python code/2_evidence_sharing/v128_third_method/v128_00_gate.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v128/v128_00_gate.py
End of reproduction notes.
"""
import json
import pickletools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

warnings.filterwarnings("ignore"); REPO = Path(__file__).resolve().parents[3]; F = REPO / "Data/flames"; A = F / "FLAMES_paper_analyses-main"; OUT = REPO / "results/v128_third_method"


def booster(path):
    big = [a for o, a, _ in pickletools.genops(open(path, "rb").read()) if o.name in ("BINBYTES", "BINBYTES8", "BYTEARRAY8") and len(a) > 10_000]
    if len(big) != 1:
        raise RuntimeError("expected one booster buffer")
    b = xgb.Booster(); b.__setstate__({"handle": bytearray(big[0])}); return b


def relative(g):
    """Authors' create_relative_annotation for the columns the model uses."""
    for f in [c for c in g.columns if not c.startswith("rel_")]:
        v = g[f].astype(float); hi, lo = v.max(), v.min()
        if "distance" in f:
            g["rel_" + f] = 1.0 if hi == lo else (hi - v) / (hi - lo)
        else:
            g["rel_" + f] = (1.0 if hi == lo and abs(hi) > 0 else 0.0 if hi == 0 else (v - lo) / (hi - lo))
    return g


if __name__ == "__main__":
    res = {}
    for nm, mp in (("paper model", A / "Model"), ("version 1.1.2 model", F / "model")):
        feats = [x.strip() for x in open(mp / "features.txt") if x.strip()]; b = booster(mp / "FLAMES_XGB_model.sav"); res[nm] = {"features": len(feats), "booster_features": b.num_features(), "trees": b.num_boosted_rounds()}
        for s, ann, sep in (("calibration loci", "benchmarking_results/calibration/calibration.tsv", "\t"), ("three molecular traits", "annotated_loci/3MT_finemap.csv", ",")):  # features and released raw score in the same row
            d = pd.read_csv(A / ann, sep=sep, low_memory=False); miss = [f for f in feats if f not in d]; d = d[d.XGB_score.notna()].fillna(0)
            if miss:
                res[nm][s] = {"rows": len(d), "missing_features": miss}; print(nm, "|", s, res[nm][s], flush=True); continue
            p_ = b.predict(xgb.DMatrix(d[feats].astype(float).to_numpy(), feature_names=b.feature_names)); x = np.abs(p_ - d.XGB_score.to_numpy(float)); key = d.filename.astype(str) + "|" + (d.phenotype.astype(str) if "phenotype" in d else ""); t = lambda v: pd.Series(v, index=d.index).groupby(key).transform("max") == v  # noqa: E731
            r = {"rows": len(d), "loci": int(key.nunique()), "max_abs_diff": float(x.max()), "rows_off_by_more_than_1e-5": int((x > 1e-5).sum()), "corr": float(np.corrcoef(p_, d.XGB_score.astype(float))[0, 1]), "same_top_gene_rows": float((t(p_) == t(d.XGB_score.to_numpy(float))).mean())}
            res[nm][s] = r; print(nm, "|", s, json.dumps(r), flush=True)
    d = pd.read_csv(A / "annotated_loci/all_FLAMES.csv", low_memory=False); d = d[d.type == "protein_coding"].fillna(0); n = d.groupby("filename").size()
    near = d.weighted_distance == d.groupby("filename").weighted_distance.transform("min"); zero = {}
    for nm, cols in {"GTEx eQTL": ["CLPP_GTEX_tissue_weighted_eQTL_sum"], "eQTL Catalogue eQTL": ["mean_CLPP_eQTL_eQTLCatalog_max"], "eQTL Catalogue rQTL": ["max_CLPP_rQTL_eQTLCatalog_max"], "eQTLGen": ["CLPP_eQTLgen_sum"], "VEP": ["VEP_max"], "CADD": ["CADD_sum"], "VEP and CADD": ["VEP_max", "CADD_sum"], "MAGMA": ["MAGMA_Z"]}.items():
        z = (d[cols] == 0).all(axis=1); zero[nm] = {"pct_genes_zero": 100 * float(z.mean()), "pct_nearest_genes_zero": 100 * float(z[near].mean()), "pct_true_genes_zero": 100 * float(z[d.TP == 1].mean()), "pct_loci_all_genes_zero": 100 * float(z.groupby(d.filename).all().mean())}; print("absent in training", nm, {k: round(v, 1) for k, v in zero[nm].items()}, flush=True)
    res["training"] = {"loci": int(d.filename.nunique()), "rows": len(d), "median_genes": float(n.median()), "absence": zero}; json.dump(res, open(OUT / "gate.json", "w"), indent=1)
