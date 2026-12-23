"""v166_02 — the nine DOCK7 training labels of L2G 26.12 at the ANGPTL3 protein signal (v166_01): does the label, or the QTL evidence, make L2G name DOCK7 there?
Fixed before any score was read. Models: L2G 26.12 refitted with v119_lib (released training rows, weights and hyperparameters), 20 seeds (101-120), with four versions of the labels at the credible
sets where DOCK7 is positive and ANGPTL3 negative: as released; swapped; these sets left out; and every set of the region 1:62-63.3 Mb left out (no label from the locus at all); each with all
features, without the eQTL features, and without all QTL features. Scored: the 26.12 counterparts (same study and lead variant) of the 25.12 GWAS credible sets that hold a variant of the ANGPTL3
protein signal (v158 gwas_overlap). Read-out: share of sets and seeds in which DOCK7, ANGPTL3 or another gene has the highest score, and the pick at the named hypertriglyceridaemia locus (GCST90475724).
Sets of the training table are among the scored sets; they are also reported apart. Writes results/v166_cases/flip.json. Needs .venv_xgb341 (xgboost 3.4.1). Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v166_cases/flip.json.
  Inputs: Data/ot_l2g_model_26_12; Data/ot_26_12/{credible_set,l2g_feature_matrix}; results/v158_error_map/gwas_overlap.tsv; credible sets of 25.12 (external root).
  Run: systemd-run --user --scope -p MemoryMax=5G .venv_xgb341/bin/python -P code/4_consequences/v166_cases/v166_02_flip.py
End of reproduction notes.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v166_cases"; sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
import v119_lib as V  # noqa: E402
from v101_01_coverage import OT  # noqa: E402

D, A, SEEDS = "ENSG00000116641", "ENSG00000132855", range(101, 121)
tr, te = V.splits(); X = pd.concat([tr.assign(part="train"), te.assign(part="test")], ignore_index=True); g = X[X.geneId.isin([D, A])].pivot_table(index=["credibleSetId", "part"], columns="geneId", values="goldStandardSet", aggfunc="first").reset_index(); bad = g[(g[D] == 1) & (g[A] == 0)]
cs = V.credible26(["id", "studyId", "leadVariantId", "chromosome", "studyType"], pc.field("studyType") == "gwas").drop_duplicates("id"); region = set(cs.id[(cs.chromosome.astype(str) == "1") & cs.leadVariantId.str.split("_").str[1].astype(float).between(62_000_000, 63_300_000)])
G = pd.read_csv(REPO / "results/v158_error_map/gwas_overlap.tsv", sep="\t", low_memory=False); G = G[(G["called symbol"] == "DOCK7") & (G["encoding symbol"] == "ANGPTL3")]
o = ds.dataset(sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet")))).to_table(columns=["studyLocusId", "studyId", "variantId"], filter=pc.field("studyLocusId").isin(pa.array(sorted(G.gwas_set.unique())))).to_pandas()
s = o.merge(cs, left_on=["studyId", "variantId"], right_on=["studyId", "leadVariantId"]).merge(G[["gwas_set", "trait"]].drop_duplicates(), left_on="studyLocusId", right_on="gwas_set"); F = V.feature_matrix(set(s.id)); F = F.sort_values(["credibleSetId", "geneId"]).reset_index(drop=True)
R = {"training sets with DOCK7 positive and ANGPTL3 negative": {"train part": int((bad.part == "train").sum()), "test part": int((bad.part == "test").sum())}, "scored sets": int(F.credibleSetId.nunique()), "scored sets in the training table": int(pd.Series(F.credibleSetId.unique()).isin(set(X.credibleSetId)).sum()),
     "GWAS sets of 25.12 holding a variant of the signal": int(G.gwas_set.nunique()), "models": {}}
b = set(bad.credibleSetId); k = tr.credibleSetId.isin(b); sw = tr.copy(); sw.loc[k & (sw.geneId == D), "goldStandardSet"] = 0; sw.loc[k & (sw.geneId == A), "goldStandardSet"] = 1
VERS = {"labels as released": tr, "nine labels swapped": sw, "nine sets left out": tr[~k], "no label from the locus": tr[~tr.credibleSetId.isin(region)]}; R["training rows"] = {n: len(d) for n, d in VERS.items()}; named = set(s.id[s.studyId == "GCST90475724"]); intab = F.credibleSetId.isin(set(X.credibleSetId)).to_numpy()
rel = V.booster()
def top(score):  # noqa: E302
    q = F[["credibleSetId", "geneId"]].assign(s=score).sort_values(["credibleSetId", "s"], ascending=[True, False]).drop_duplicates("credibleSetId"); return q.set_index("credibleSetId")
def tally(P, ids=None):  # noqa: E302
    p = pd.concat(P); p = p[p.index.isin(ids)] if ids is not None else p; n = len(p); return {"DOCK7": round(100 * float((p.geneId == D).sum()) / n, 1), "ANGPTL3": round(100 * float((p.geneId == A).sum()) / n, 1), "other": round(100 * float((~p.geneId.isin([D, A])).sum()) / n, 1)} if n else None
import xgboost as xgb  # noqa: E402
r = top(rel.predict(xgb.DMatrix(F[V.FEATS].to_numpy(np.float32)))); out = set(F.credibleSetId[~intab]); R["released model"] = {"all scored sets": tally([r]), "sets outside the training table": tally([r], out), "hypertriglyceridaemia locus": {D: "DOCK7", A: "ANGPTL3"}.get(r[r.index.isin(named)].geneId.iloc[0], "other") if named & set(r.index) else None}
for arm in ("FULL", "no_EQTL", "no_QTL"):
    f = V.arm_feats(arm)
    for nm, d in VERS.items():
        P = []
        Z = []
        for sd in SEEDS:
            m = V.fit(d, f, sd, n_jobs=4); p = m.predict_proba(F[f].to_numpy(np.float32))[:, 1]; P.append(top(p)); Z.append(p)
        z = np.mean(Z, axis=0); u = F[["credibleSetId", "geneId"]].assign(p=z); w = lambda q: round(float(u[(u.geneId == q) & u.credibleSetId.isin(named)].p.mean()), 3) if named else None  # noqa: E731
        R["models"][f"{arm} | {nm}"] = {"all scored sets": tally(P), "sets outside the training table": tally(P, out), "hypertriglyceridaemia locus": tally(P, named), "mean score there": {"DOCK7": w(D), "ANGPTL3": w(A)}}; print(arm, nm, R["models"][f"{arm} | {nm}"], flush=True)
json.dump(R, open(OUT / "flip.json", "w"), indent=1); print(json.dumps({a: b_ for a, b_ in R.items() if a != "models"}, indent=1))
