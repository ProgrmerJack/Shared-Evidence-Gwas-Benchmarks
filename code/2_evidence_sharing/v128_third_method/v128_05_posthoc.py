"""v128_05 — POST HOC (after the Amendment 35 outcome; no decision): is the null GTEx result a property of FLAMES or of the rebuild? (a) accuracy on the authors' loci, held-out
models, against their nearest gene; (b) inputs at our loci beside the training loci; (c) direction and size of the push each family gives the score (SHAP), at the authors' and at our loci;
(d) loss without GTEx evidence at rows where the labelled gene has FLAMES GTEx evidence. Writes results/v128_third_method/posthoc.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v128_third_method/ (F44); amendments named in its code: Amendment 35.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v122_second_method, v123_swap_2612, v124_crispr_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v128_third_method/v128_05_posthoc.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v128/v128_05_posthoc.py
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
import v128_03_matrix as M  # noqa: E402
I, C, T = M.I, M.C, M.T; out = {}


def shap(d):
    r = np.zeros((len(d), len(I.FAMILIES)))
    for c in np.unique(d.chrom):
        k = (d.chrom == c).to_numpy(); b = I.MODELS[int(c)]; v = b.predict(xgb.DMatrix(d.loc[k, I.FEATS].astype(float).to_numpy(), feature_names=I.FEATS), pred_contribs=True, iteration_range=(0, int(b.attributes()["best_iteration"]) + 1))
        for j, cols in enumerate(I.FAMILIES.values()):
            r[k, j] = v[:, [I.FEATS.index(x) for x in cols]].sum(1)
    return pd.DataFrame(r, columns=list(I.FAMILIES), index=d.index)


tr = I.load("annotated_loci/all_FLAMES.csv"); tr["locus_"] = tr.filename.astype(str); s = I.score(tr); near = tr.groupby("locus_").weighted_distance.transform("min") == tr.weighted_distance; top = pd.Series(s).groupby(tr.locus_).transform("max") == s
acc = lambda h: float((pd.Series((h & (tr.TP == 1)).to_numpy(float)).groupby(tr.locus_.to_numpy()).sum() / pd.Series(h.to_numpy(float)).groupby(tr.locus_.to_numpy()).sum()).mean() * 100)  # noqa: E731
fl = acc(pd.Series(top)); nb = acc(near); out["authors_training_loci_heldout"] = {"loci": int(tr.locus_.nunique()), "FLAMES_XGB_top1_pct": fl, "nearest_gene_top1_pct": nb}; print(out["authors_training_loci_heldout"])
A = M.flames_table(); R = pd.read_parquet(M.OUT / "rows.parquet"); A = A[A.locus_.isin(set(R.locus_))].reset_index(drop=True); cmp = {}
for f in [x for x in I.FEATS if not x.startswith("rel_")]:
    a, b = tr[f].astype(float), A[f].astype(float); cmp[f] = {"authors_pct_nonzero": 100 * float((a != 0).mean()), "ours_pct_nonzero": 100 * float((b != 0).mean()), "authors_median_nonzero": float(a[a != 0].median()), "ours_median_nonzero": float(b[b != 0].median())}; print(f.ljust(40), {k: round(v, 3) for k, v in cmp[f].items()})
out["inputs"] = cmp; G = "CLPP_GTEX_tissue_weighted_eQTL_sum"; SH = {"authors": (tr, shap(tr)), "ours": (A, shap(A))}; out["shap"] = {}
for w, (d, v) in SH.items():
    q = {"GTEx evidence = top of its locus": (d["rel_" + G] >= .999) & (d[G] > 0), "GTEx evidence > 0.05": d[G] > .05, "coding: VEP_max >= 0.3": d.VEP_max >= .3}
    out["shap"][w] = {"mean_abs_by_family": {f: float(v[f].abs().mean()) for f in v}, **{k: {"genes": int(m.sum()), "mean_push_of_family": float(v.loc[m, "CODING" if k.startswith("coding") else "EQTL_GTEX"].mean()), "pct_pushed_up": 100 * float((v.loc[m, "CODING" if k.startswith("coding") else "EQTL_GTEX"] > 0).mean())} for k, m in q.items()}}; print(w, json.dumps(out["shap"][w]))
ev = A.set_index(["locus_", "ensg"])[G]; Q = R[(R.u == "UKB") & (R.source == "eqtl_gtex")].reset_index(drop=True); e = ev.reindex(pd.MultiIndex.from_arrays([Q.locus_, Q.called])).fillna(0).to_numpy(); d = C.credit(Q.pick_FULL, Q.called) - C.credit(Q.pick_EQTL_GTEX, Q.called)
for nm, k in (("labelled gene has FLAMES GTEx evidence", e > 0), ("labelled gene has none", e == 0)):
    x = Q[k].reset_index(drop=True); b = T.boot_means(d[k][:, None], np.zeros(int(k.sum()), int), 1, T.clusters(x, ["TSS", "body", "FULL"]), 4000, 20261310)[:, 0, 0]; out[f"loss_{nm}"] = {"rows": int(k.sum()), "est": 100 * float(d[k].mean()), "ci95": T.ci(100 * b)}; print(nm, out[f"loss_{nm}"])
json.dump(out, open(M.OUT / "posthoc.json", "w"), indent=1)

# (e) cS2G on exactly the FLAMES rows: is the null a matter of these loci?
K = pd.read_parquet(M.REPO / "results/v122_second_method/rows.parquet", columns=["u", "i", "source", "called", "pick_FULL", "pick_EQTL_GTEX", "answered"]).rename(columns={"pick_FULL": "c_full", "pick_EQTL_GTEX": "c_gtex"}); Z = R[(R.u == "UKB") & (R.i >= 0)].merge(K, on=["u", "i", "source", "called"], validate="one_to_one"); Z = Z[Z.answered & Z.source.isin(["eqtl_gtex", "coding_own", "coding_ind", "burden", "crispri"])].reset_index(drop=True)
ls = ["eqtl_gtex", "coding_own", "coding_ind", "burden", "crispri"]; D = np.column_stack([C.credit(Z.c_full, Z.called) - C.credit(Z.c_gtex, Z.called), C.credit(Z.pick_FULL, Z.called) - C.credit(Z.pick_EQTL_GTEX, Z.called)]); cell = Z.source.map({l: i for i, l in enumerate(ls)}).to_numpy(); B = T.boot_means(D, cell, 5, T.clusters(Z, ["TSS", "body", "FULL"]), 4000, 20261311); pt = np.array([D[cell == i].mean(0) for i in range(5)]); ex = lambda a: a[..., 0, :] - a[..., 1:, :].mean(-2)  # noqa: E731
out["same_rows"] = {"rows": Z.source.value_counts().to_dict(), **{nm: {"loss_on_gtex_labels": {"est": 100 * float(pt[0, j]), "ci95": T.ci(100 * B[:, 0, j])}, "excess": {"est": 100 * float(ex(pt)[j]), "ci95": T.ci(100 * ex(B)[:, j])}} for j, nm in enumerate(("cS2G", "FLAMES"))}, "excess_cS2G_minus_FLAMES": {"est": 100 * float(ex(pt)[0] - ex(pt)[1]), "ci95": T.ci(100 * (ex(B)[:, 0] - ex(B)[:, 1]))}}; print("same rows", json.dumps(out["same_rows"]))
json.dump(out, open(M.OUT / "posthoc.json", "w"), indent=1)
