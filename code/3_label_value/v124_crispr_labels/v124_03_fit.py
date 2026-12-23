"""v124_03 - fits the models of Amendment 31 and writes their picks; reads no label column. Also the label-free forecast: how often a pick changes when a QTL family is removed.
Writes results/v124_crispr_labels/{picks.parquet, forecast.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v124_crispr_labels/ (F40); amendments named in its code: Amendment 31, Amendment 32.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v124_crispr_labels/v124_03_fit.py  (log logs/v124_fit.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/21_v124/v124_03_fit.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v124_lib as X  # noqa: E402

if __name__ == "__main__":
    K = X.loci(); L = pd.read_parquet(X.OUT / "links.parquet"); L = L[L.coding]; P = pd.read_parquet(X.OUT / "labels.parquet")
    ids = set(P.studyLocusId) | set(X.new_rows(K, L).studyLocusId) | set(X.new_rows(K, L[~L.promoter]).studyLocusId) | set(X.new_rows(K, L[~L.dataset.isin(X.OUT_OF_PRIMARY)]).studyLocusId) | set(K.studyLocusId[K.call_crispri.str.len() == 1])
    U = K[K.studyLocusId.isin(ids) & (K.l2g_top.str.len() > 0)].drop_duplicates("studyLocusId").reset_index(drop=True); U["candidates"] = U.studyLocusId.map(K[K.studyLocusId.isin(ids)].groupby("studyLocusId").candidates.agg(lambda v: sorted(set().union(*v))))
    T = X.model_picks(U); T.to_parquet(X.OUT / "picks.parquet", index=False); q = T.groupby(["model", "seed", "studyLocusId"]).gene.agg(frozenset).to_dict(); f = {"credible_sets_scored": int(len(U))}
    cl = P.cluster.to_numpy(); n = len(set(cl))
    for m in X.FAM:  # share of clusters whose pick changes (mean over rows of the cluster and seeds), and the widest standard error it allows: every change moves the credit by one
        c = np.array([[q[("FULL", s, x)] != q[(m, s, x)] for s in X.SEEDS] for x in P.studyLocusId]).mean(1); g = pd.Series(c).groupby(cl).mean().to_numpy(); f[m] = {"share_of_rows_changed_pct": round(100 * float(c.mean()), 2), "share_per_cluster_pct": round(100 * float(g.mean()), 2), "half_width_worst_case_pp": round(196 * float(np.sqrt((g ** 2).mean() / n)), 2)}
    b = np.array([q[("FULL", X.SEEDS[0], x)] != frozenset(y) for x, y in zip(P.studyLocusId, P.nearest_body)]); f["L2G_refit_differs_from_body_pct"] = round(100 * float(pd.Series(b.astype(float)).groupby(cl).mean().mean()), 1)
    e = P[~P.excluded_gene]; e = e.merge(K[["studyLocusId", "efo", "l2g_top"]], on=["studyLocusId", "efo"]); d = np.array([set(a) != set(b) for a, b in zip(e.l2g_top, e.nearest_body)], float); g = pd.Series(d).groupby(e.cluster.to_numpy()).mean().to_numpy()
    f["released_L2G_differs_from_body"] = {"share_per_cluster_pct": round(100 * float(g.mean()), 1), "clusters": int(len(g)), "half_width_worst_case_pp": round(196 * float(np.sqrt((g ** 2).mean() / len(g))), 2)}
    json.dump(f, open(X.OUT / "forecast.json", "w"), indent=1); print(json.dumps(f, indent=1))
