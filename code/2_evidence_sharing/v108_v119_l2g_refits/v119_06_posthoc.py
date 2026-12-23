"""v119_06 — POST HOC (after the Amendment 26 outcome; no decision): which genes carry the loss on the official held-out set when the six pQTL
features are removed, S from eQTL and sQTL alone, and
the eQTL / sQTL loss on rows whose called gene keeps or lacks that colocalisation in 26.12. Writes results/v119_external/posthoc.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v119_external/ (F31, F32); amendments named in its code: Amendment 26.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v119_06_posthoc.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v119_06_posthoc.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v119_01_matrix as M  # noqa: E402
B, T, X = M.B, M.T, M.X
M.use("26"); tr, te = B.splits()


def top(a):
    f = B.arm_feats(a); s = np.mean([B.fit(tr, f, k).predict_proba(te[f].to_numpy(np.float32))[:, 1] for k in M.SEEDS], 0)
    return (pd.Series(s).groupby(te.credibleSetId.to_numpy()).rank(method="first", ascending=False) == 1).to_numpy(float)


te["d"] = top("FULL") - top("no_PQTLALL"); n = te.associationUnitId.map(te.groupby("associationUnitId").credibleSetId.nunique()); te["w"] = 1 / n
p = te[te.goldStandardSet == 1]; g = p.groupby("geneId").agg(n=("d", "size"), net=("d", "sum"), w=("w", "sum"), wd=("d", lambda x: float((x * p.loc[x.index, "w"]).sum())), cis=("pQtlColocH4Maximum", lambda x: int((x >= .8).sum())), trans=("transPQtlColocH4Maximum", lambda x: int((x >= .8).sum())))
g = g.sort_values("net", ascending=False); t = pd.read_parquet(B.D26 / "target/00000000.parquet", columns=["id", "approvedSymbol"]).set_index("id").approvedSymbol; g.insert(0, "symbol", g.index.map(t))
lo = lambda k: {"unweighted": 100 * float(k.net.sum() / k.n.sum()), "per_association": 100 * float(k.wd.sum() / k.w.sum())}  # noqa: E731
any_ = (p.pQtlColocH4Maximum >= .8) | (p.transPQtlColocH4Maximum >= .8)
out = {"genes": len(g), "genes_with_net_loss": int((g.net > 0).sum()), "genes_with_net_gain": int((g.net < 0).sum()), "genes_unchanged": int((g.net == 0).sum()), "top_genes": g.head(6).reset_index().to_dict("records"), "bottom_genes": g.tail(3).reset_index().to_dict("records"),
       "drop_all": lo(g), "drop_without_top1": lo(g.iloc[1:]), "drop_without_top3": lo(g.iloc[3:]), "equal_weight_per_gene": 100 * float((g.net / g.n).mean()),
       "positives_with_any_pqtl": int(any_.sum()), "drop_with_any_pqtl": 100 * float(p.d[any_].mean()), "drop_without_any_pqtl": 100 * float(p.d[~any_].mean())}
r = np.random.default_rng(20261253).integers(0, len(g), (2000, len(g))); e = (g.net / g.n).to_numpy(); out["equal_weight_per_gene_ci95"] = T.ci(100 * e[r].mean(1))
for u in ("UKB", "FinnGen"):
    q = pd.read_parquet(B.OUT / f"picks_{u}.parquet"); q = q[~q.new_positive]; l = [x for x in B.LABELS if (q.source == x).sum() >= 10]; q = q[q.source.isin(l)].reset_index(drop=True); d = M.drop_tables(q, l)
    out[f"S_eqtl_sqtl_only_{u}"] = M.sub_s(d, ["EQTL", "SQTL"], l); out[f"S_without_pQTL_and_VEP_{u}"] = M.sub_s(d, [f for f in B.FAM if f not in ("PQTL", "TRANSPQTL", "VEP")], l)
    fm = pd.read_parquet(B.OUT / f"fm_{u}.parquet", columns=["studyLocusId", "geneId", "eQtlColocH4Maximum", "sQtlColocH4Maximum"]).set_index(["studyLocusId", "geneId"])
    for s_, c_, a_ in (("eqtl_coloc", "eQtlColocH4Maximum", "no_EQTL"), ("sqtl_coloc", "sQtlColocH4Maximum", "no_SQTL")):  # loss and lead on rows whose called gene keeps / lacks the colocalisation in 26.12
        z = q[q.source == s_].reset_index(drop=True); h = fm[c_].reindex(pd.MultiIndex.from_arrays([z.cs26, z.called])).fillna(0).to_numpy() >= .8
        for nm, k in (("kept", h), ("lost", ~h)):
            y = z[k].reset_index(drop=True); Y = np.column_stack([T.V.correctness(y[f"pick_{v}"], y.called.tolist()) for v in ("FULL", a_, "body")]); r_ = T.boot_means(Y, np.zeros(len(y), int), 1, T.clusters(y, ["FULL", a_, "body"]), 2000, 20261254)[:, 0]
            out[f"{u}_{s_}_{nm}_in_26_12"] = {"n": len(y), "drop": {"est": 100 * float(Y[:, 0].mean() - Y[:, 1].mean()), "ci95": T.ci(100 * (r_[:, 0] - r_[:, 1]))}, "FULL-body": {"est": 100 * float(Y[:, 0].mean() - Y[:, 2].mean()), "ci95": T.ci(100 * (r_[:, 0] - r_[:, 2]))}}
json.dump(out, open(B.OUT / "posthoc.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
