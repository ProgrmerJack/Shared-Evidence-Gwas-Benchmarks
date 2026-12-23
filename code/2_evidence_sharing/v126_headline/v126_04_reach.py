"""v126_04 — Amendment 33 (b), counts only: at how many of the 155,713 Open Targets GWAS loci (v112, every cohort) does the released L2G 25.12 name another gene than the same
model refitted without its 12 QTL features? Released = published booster (in-sample fit, seed 777); comparison = same fit, same seed, 15 features. Retraining noise =
released against refits of the full model with other seeds. No label is used. Writes results/v126_headline/reach.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_04_reach.py  (logged runtime 101 s, logs/v126/v126_04_reach.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_04_reach.py
End of reproduction notes.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v126_headline"
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
import v113_lib as T  # noqa: E402
from v102_01_build import therapeutic_area  # noqa: E402


def main():
    T.M.N_JOBS = 4; L = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "efo", "universe", "candidates", "l2g_top"]); params, feats, boost = T.M.published_model(); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); D = L.drop_duplicates("studyLocusId"); cand = dict(zip(D.studyLocusId, map(set, D.candidates)))
    X, K, ids = [], [], sorted(cand)
    for k in range(0, len(ids), 25_000):
        f = T.M.load_fm(set(ids[k:k + 25_000]), feats); f = f[[g in cand[s] for s, g in zip(f.studyLocusId, f.geneId)]]; X.append(f[feats].to_numpy(np.float32)); K.append(f[["studyLocusId", "geneId"]]); del f; gc.collect()
    X = np.concatenate(X); K = pd.concat(K, ignore_index=True); code, sl = pd.factorize(K.studyLocusId); g = K.geneId.to_numpy(); del K; Xt, y = tr[feats].to_numpy(np.float32), tr.goldStandardSet.to_numpy(); al = np.arange(len(feats)); nq = np.array([i for i, f in enumerate(feats) if "QtlColoc" not in f])

    def top(s):
        mx = np.full(len(sl), -np.inf); np.maximum.at(mx, code, s); h = np.nonzero(s == mx[code])[0]; t = {}
        for c, x in zip(code[h], g[h]):
            t.setdefault(sl[c], []).append(x)
        return t, dict(zip(sl, mx))
    rel, conf = top(T.M.xgb.Booster.predict(boost, T.M.xgb.DMatrix(X))); no, _ = top(T.M.fit(Xt, y, params, 777, nq).predict_proba(X[:, nq])[:, 1]); oth = [top(T.M.fit(Xt, y, params, s, al).predict_proba(X)[:, 1])[0] for s in (401, 402, 403, 404, 405)]; non = [top(T.M.fit(Xt, y, params, s, nq).predict_proba(X[:, nq])[:, 1])[0] for s in (401, 402, 403, 404, 405)]
    qx = np.zeros(len(sl)); np.maximum.at(qx, code, X[:, [feats.index(f) for f in ("pQtlColocH4Maximum", "eQtlColocH4Maximum", "sQtlColocH4Maximum")]].max(1)); q = dict(zip(sl, qx)); L = L[L.studyLocusId.isin(set(sl))].reset_index(drop=True); s = L.studyLocusId; f = lambda a, b: np.array([a[x] != b[x] for x in s])  # noqa: E731
    pub = L.l2g_top.str.len() > 0; rep = np.mean([sorted(rel[x]) == list(p) for x, p in zip(s[pub], L.l2g_top[pub])]); L["chg"] = f(rel, no); L["noise"] = np.mean([f(rel, o) for o in oth], 0); L["noise_nq"] = np.mean([f(no, o) for o in non], 0); L["chg_all5"] = np.all([f(rel, n) for n in [no, *non]], 0); L["conf"] = s.map(conf) >= 0.5; L["qtl"] = s.map(q) >= 0.8; ta = therapeutic_area(); L["area"] = L.efo.map(ta).fillna("none")
    d = lambda m: {"loci": int(m.sum()), "changed": int(L.chg[m].sum()), "changed_pct": float(100 * L.chg[m].mean()), "changed_in_every_refit": int(L.chg_all5[m].sum()), "changed_in_every_refit_pct": float(100 * L.chg_all5[m].mean()), "seed_noise_pct_full_model": float(100 * L.noise[m].mean()), "seed_noise_pct_without_QTL": float(100 * L.noise_nq[m].mean())}  # noqa: E731
    al_ = np.ones(len(L), bool); R = {"released_tops_equal_published": float(rep), "loci_without_feature_rows": int(155713 - len(L)), "all_loci": d(al_), "score_at_least_0.5": d(L.conf.to_numpy()), "a_candidate_has_a_QTL_colocalisation": d(L.qtl.to_numpy()), "by_lead_study_cohort": {u: d((L.universe == u).to_numpy()) for u in ("UKB", "FinnGen", "other")}, "by_therapeutic_area": {a: d((L.area == a).to_numpy()) for a in L.area.value_counts().index[:15]}, "share_with_QTL": float(100 * L.qtl.mean())}
    json.dump(R, open(OUT / "reach.json", "w"), indent=1); print(json.dumps({k: R[k] for k in ("released_tops_equal_published", "all_loci", "score_at_least_0.5")}))


if __name__ == "__main__":
    main()
