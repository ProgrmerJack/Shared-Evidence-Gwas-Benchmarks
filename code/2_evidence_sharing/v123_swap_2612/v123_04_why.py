"""v123_04 — POST HOC (after the Amendment 30 outcome; no decision): does the training set itself reward or penalise a gene for each source's evidence, once
every other feature is taken into account? Training rows only; no benchmark label is read. For each release and source: the model WITHOUT the four features
of that type is fitted leave-one-chromosome-out (5 seeds) and scores the training rows; among rows with H4 >= 0.8 in the source, observed minus predicted
rate of positives (training weights; 95% CI by resampling positive-gene clusters). Above 0 = the evidence carries extra information that the label rewards.
Writes results/v123_swap_2612/why.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v123_swap_2612/ (F42); amendments named in its code: Amendment 30.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v119_external.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv_xgb341/bin/python code/2_evidence_sharing/v123_swap_2612/v123_04_why.py  (logged runtime 3 min, logs/v123/why.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v123/v123_04_why.py
End of reproduction notes.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v123_01_swap as M  # noqa: E402
from v117_01_features import features  # noqa: E402
K, B, T = M.K, M.B, M.T; SEEDS = range(301, 306); out = {}


def run(tr, chrom, w0, feats, hp, rounds, trf, C, srcs):
    y = tr.goldStandardSet.to_numpy(); ti = tr[["studyLocusId", "geneId"]].merge(trf.assign(r=np.arange(len(trf))), on=["studyLocusId", "geneId"], how="left", validate="one_to_one").r.to_numpy(int); res = {}
    g = tr[y == 1].groupby("studyLocusId").geneId.agg(sorted); cl = tr.studyLocusId.map(dict(zip(g.index, T.V.gene_clusters(g.tolist())))).to_numpy()
    for mod, pre in M.PRE.items():
        X = tr[[f for f in feats if not f.startswith(pre)]].to_numpy(np.float32); p = np.zeros(len(tr))
        for c in np.unique(chrom):
            k = chrom != c; w = w0[k] / w0[k].mean(); d = xgb.QuantileDMatrix(X[k], label=y[k], weight=w); e = xgb.DMatrix(X[~k])
            for s in SEEDS:
                p[~k] += xgb.train({**hp, "seed": s, "nthread": 8}, d, rounds).predict(e) / len(SEEDS)
        for nm, sel in srcs(C, mod).items():
            h = features(trf, C, sel, pre)[pre + "ColocH4Maximum"].to_numpy()[ti] >= .8; q = pd.DataFrame({"c": cl[h], "w": w0[h], "o": (w0 * y)[h], "e": (w0 * p)[h]}).groupby("c").sum(); r = np.random.default_rng(20261302).multinomial(len(q), np.full(len(q), 1 / len(q)), 4000); z = q.to_numpy(); b = r @ z
            res[f"{mod}|{nm}"] = {"rows": int(h.sum()), "positives": int(y[h].sum()), "positive_gene_clusters": len(q), "share_of_training_rows_pct": 100 * float(h.mean()), "observed_pct": 100 * float(z[:, 1].sum() / z[:, 0].sum()), "predicted_pct": 100 * float(z[:, 2].sum() / z[:, 0].sum()), "excess_pp": {"est": 100 * float((z[:, 1].sum() - z[:, 2].sum()) / z[:, 0].sum()), "ci95": T.ci(100 * (b[:, 1] - b[:, 2]) / b[:, 0])}}
            print(nm, mod, json.dumps(res[f"{mod}|{nm}"]), flush=True)
    return res


B.configure(); tr, _ = B.splits(); tr = tr.rename(columns={"credibleSetId": "studyLocusId"}); ids = sorted(set(tr.studyLocusId))
ch = tr.studyLocusId.map(B.credible26(["id", "chromosome"], pc.field("id").isin(ids)).set_index("id").chromosome.astype(str)).to_numpy(str); n = tr.groupby("associationUnitId").studyLocusId.nunique()
trf = B.feature_matrix(set(ids)).rename(columns={"credibleSetId": "studyLocusId"})[["studyLocusId", "geneId"]]; C = K.coloc(); old = set(M.SOURCES["A"] + M.SOURCES["B"]) | {"GTEx_v10"}
s26 = lambda C, m: {"A INTERVAL": (C.kind == m) & C.cohort.isin(M.SOURCES["A"]), "B other new bulk": (C.kind == m) & C.cohort.isin(M.SOURCES["B"]), "GTEx v10": (C.kind == m) & (C.cohort == "GTEx_v10"), "other bulk cohorts already in 25.12": (C.kind == m) & ~C.cohort.isin(old)}  # noqa: E731
hp = {k: v for k, v in B.HP.items() if k not in ("n_estimators", "random_state")}
out["26.12"] = run(tr, ch, np.minimum(1, np.sqrt(5 / tr.associationUnitId.map(n).to_numpy(float))), B.FEATS, hp, B.HP["n_estimators"], trf, C, s26)
t5 = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); pr, f5, _ = T.M.published_model(); c5 = t5.studyLocusId.map(T.credible_meta(set(t5.studyLocusId)).chromosome.astype(str)).to_numpy(str); hp5 = {k: v for k, v in pr.items() if k not in ("n_estimators", "random_state")}
C5 = pd.read_parquet(T.REPO / "results/v117_swap/coloc_max.parquet").astype({"kind": "category", "source": "category"}); tf5 = T.M.load_fm(set(t5.studyLocusId), [f5[0]])[["studyLocusId", "geneId"]]
out["25.12"] = run(t5, c5, np.ones(len(t5)), f5, hp5, pr.get("n_estimators", 100), tf5, C5, lambda C, m: {"A GTEx": (C.kind == m) & (C.source == "A"), "B other cohorts": (C.kind == m) & (C.source == "B")})
json.dump(out, open(K.OUT / "why.json", "w"), indent=1, default=float)
