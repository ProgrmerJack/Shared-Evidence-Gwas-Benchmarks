"""v140_03 — the authors' own numbers first (Amendment 48). caldera: AUPRC with whole traits held out, basic features, before and after normalising each locus to 1 (paper: 60.0% and 64.1%), and the released coefficients from the training table. l2g26: published model refitted on train.parquet, scores against the released booster and top-1 on the official held-out set
(model card: 0.721). flames: the fixed-setting refit used here against the authors' released chromosome-held-out scores on their own training loci. Writes results/v140_coding_sharing/gates.json. Run with .venv_xgb341.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v140_coding_sharing/ (F64); amendments named in its code: Amendment 48, Amendment 39, Amendment 35.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v119_external, v127_selection_cost, v131_false_evidence, v132_training_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12, Data/ot_l2g_model_26_12/metrics.json.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v140_coding_sharing/v140_03_gates.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/33_v140/v140_03_gates.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v140_02_train as A  # noqa: E402

o = {}


def auprc(y, p):
    """Area under the precision-recall curve with the Davis-Goadrich interpolation integrated (PRROC auc.integral), one point per distinct score."""
    i = np.argsort(-p, kind="stable"); y, p = y[i], p[i]; e = np.r_[np.nonzero(np.diff(p))[0], len(p) - 1]; tp = np.cumsum(y)[e]; fp = np.cumsum(1 - y)[e]; T = y.sum(); a, t0, f0 = 0.0, 0.0, 0.0
    for t, f in zip(tp, fp):
        if t > t0:
            h = (f - f0) / (t - t0); b = f0 - h * t0; g = 1 + h; a += ((t - t0) / g - (b / g ** 2 * (np.log(g * t + b) - np.log(g * t0 + b)) if abs(b) > 1e-12 else 0)) / T
        t0, f0 = t, f
    return float(a)


T = pd.read_parquet(A.OUT / "caldera_train.parquet"); X = T[["pops_glo", "dist_gene_glo", "coding_glo", "prior_n_genes_locus"]].to_numpy(float); y = T.causal.to_numpy(float); b = A.logit(X, y, np.ones(len(y))); rel = json.load(open(A.OUT / "caldera_counts.json"))["released_coefficients"]; s = np.zeros(len(y))
for t in T.trait.unique():
    k = (T.trait == t).to_numpy(); c = A.logit(X[~k], y[~k], np.ones((~k).sum())); s[k] = 1 / (1 + np.exp(-(c[0] + X[k] @ c[1:])))
l = T.trait + "|" + T.region + "|" + T.cs_id.astype(str); n = s / pd.Series(s).groupby(l.to_numpy()).transform("sum").to_numpy(); no = [0, 1, 3]; s2 = np.zeros(len(y))
for t in T.trait.unique():
    k = (T.trait == t).to_numpy(); c = A.logit(X[~k][:, no], y[~k], np.ones((~k).sum())); s2[k] = 1 / (1 + np.exp(-(c[0] + X[k][:, no] @ c[1:])))
n2 = s2 / pd.Series(s2).groupby(l.to_numpy()).transform("sum").to_numpy(); top = lambda v: float(np.mean([y[i][np.argmax(v[i])] for i in pd.Series(np.arange(len(y))).groupby(l.to_numpy()).agg(list)]))  # noqa: E731
o["caldera"] = {"coefficients_max_abs_diff_from_release": float(np.abs(b - np.array(list(rel.values()))).max()), "AUPRC_traits_held_out": auprc(y, s), "paper": 0.600, "AUPRC_normalised": auprc(y, n), "paper_normalised": 0.641, "without_the_coding_feature": {"AUPRC": auprc(y, s2), "AUPRC_normalised": auprc(y, n2)}, "top1_on_its_own_truth_set": {"with": top(n), "without_coding_feature": top(n2)}}
sys.path[:0] = [str(A.REPO / "code/2_evidence_sharing/v108_v119_l2g_refits")]
import v119_lib as B  # noqa: E402
import xgboost as xgb  # noqa: E402
tr, te = B.splits(); m = B.fit(tr, B.FEATS, 777); p = m.predict_proba(te[B.FEATS].to_numpy(np.float32))[:, 1]; both = pd.concat([tr, te]); r = B.booster().predict(xgb.DMatrix(te[B.FEATS].to_numpy(np.float32))); pos = te.goldStandardSet.to_numpy() == 1; mx = pd.Series(p).groupby(te.credibleSetId.to_numpy()).transform("max").to_numpy(); i = np.argsort(-p, kind="stable"); yy = te.goldStandardSet.to_numpy()[i]; ap = float((np.cumsum(yy) / np.arange(1, len(yy) + 1))[yy == 1].mean()); al = pd.concat([tr, te], ignore_index=True); pa = B.fit(al, B.FEATS, 777).predict_proba(te[B.FEATS].to_numpy(np.float32))[:, 1]
o["l2g26"] = {"refit_on_train_plus_heldout_minus_released_booster_max_abs": float(np.abs(pa - r).max()), "refit_on_train_top1_over_positive_rows": float((p == mx)[pos].mean()), "model_card_top1": B.json.load(open(B.MD / "metrics.json"))["heldOut"]["topOneAccuracy"], "refit_on_train_average_precision": ap, "model_card_average_precision": B.json.load(open(B.MD / "metrics.json"))["heldOut"]["averagePrecision"]}
D = A.load_flames(); t = D["pub"]; F = pd.read_csv(A.REPO / "Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv", low_memory=False); F = F[F.type == "protein_coding"].fillna(0).sort_values(["filename", "ensg"]).reset_index(drop=True); q = np.zeros(len(F))
for c in F.chr.unique():
    k = (F.chr == c).to_numpy(); q[k] = np.mean([A.fit_score("flames", D, t["X"][~k], t["y"][~k], np.ones((~k).sum()), t["X"][k], z, False)[0] for z in range(5)], 0)
h = lambda v: float(np.mean([F.TP.to_numpy()[i][np.argmax(np.asarray(v)[i])] for i in pd.Series(np.arange(len(F))).groupby(F.filename).agg(list)]))  # noqa: E731
o["flames"] = {"refit_without_MAGMA_and_CADD_top1_on_training_loci_chromosome_held_out": h(q), "nearest_gene_body": h(-F.weighted_distance.to_numpy(float)), "note": "the released FLAMES models reproduce exactly (v128); this refit is not the published model"}
json.dump(o, open(A.OUT / "gates.json", "w"), indent=1); print(json.dumps(o, indent=1))
