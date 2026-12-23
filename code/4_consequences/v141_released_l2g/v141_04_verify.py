"""v141_04 — Amendment 49, separate recomputation (run with .venv_xgb341). Nothing is imported from v141_*.
1. Own refit of the 26.12 model without QTL features (own unit weights, own feature list from config.json, hyperparameters from metrics.json), scored at
   the panel credible sets only, own top gene (ties: distanceSentinelFootprint, then gene id): compared with gene_noQ of tops_2612.parquet.
2. Own join of panels and tops, own groups, own gene-weighted precision and bootstrap (genes resampled with a different generator), own words:
   PRIMARY (A + B pooled), A alone; precision and stated score of both groups and the difference must equal analysis.json to its rounding (0.01) and the words
   must agree. NOT independent: it reuses tops_2612 (released, full and no-pQTL tops) and panels_2612; only the no-QTL refit is recomputed. Not compared: intervals, O,
   25.12, sub-panels, the Minikel count.
3. Own count of Part 2 (breaks, fixes) and of the 26.12 target-disease pairs resting only on QTL-dependent picks.
Writes verify.json; exit 1 on any mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v141_released_l2g/ (F69); amendments named in its code: Amendment 49, Amendment 36.
  Raw inputs named in this file or its imports: Data/ot_26_12/credible_set, Data/ot_26_12/l2g_feature_matrix, Data/ot_26_12/study, Data/ot_l2g_model_26_12.
  Run: .venv_xgb341/bin/python code/4_consequences/v141_released_l2g/v141_04_verify.py  (logged runtime 44 s, logs/v141/v141_04_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v141/v141_04_verify.py
End of reproduction notes.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb

R = Path(__file__).resolve().parents[3]; O = R / "results/v141_released_l2g"; MD = R / "Data/ot_l2g_model_26_12"


def refit_check(panel_ids):
    cfg = json.load(open(MD / "config.json")); feats = cfg["features"]; hp = json.load(open(MD / "metrics.json"))["hyperparameters"]
    q = [f for f in feats if "QtlColoc" in f]; keep = [f for f in feats if f not in q]
    d = pd.concat([pd.read_parquet(MD / "train.parquet"), pd.read_parquet(MD / "test.parquet")], ignore_index=True)
    n = d.groupby("associationUnitId").credibleSetId.transform("nunique").to_numpy(float); w = np.minimum(1, np.sqrt(5 / n)); w = w / w.mean()
    m = xgb.XGBClassifier(**hp, n_jobs=8).fit(d[keep].to_numpy(np.float32), d.goldStandardSet.to_numpy(int), sample_weight=w)
    t = pd.concat([ds.dataset(f, format="parquet").to_table(columns=["credibleSetId", "geneId", "isProteinCoding", *keep], filter=pc.field("credibleSetId").isin(sorted(panel_ids))).to_pandas() for f in sorted(glob.glob(str(R / "Data/ot_26_12/l2g_feature_matrix/*.parquet")))])
    t = t[t.isProteinCoding == 1].copy(); t["s"] = m.predict_proba(t[keep].to_numpy(np.float32))[:, 1]
    top = t.sort_values(["credibleSetId", "s", "distanceSentinelFootprint", "geneId"], ascending=[True, False, False, True]).groupby("credibleSetId").geneId.first()
    T = pd.read_parquet(O / "tops_2612.parquet", columns=["credibleSetId", "gene_noQ"]).set_index("credibleSetId").gene_noQ; absent = top.index.difference(T.index); top = top.drop(absent); T = T.reindex(top.index)
    return {"QTL features removed": q, "panel credible sets without released predictions (left out of every analysis)": len(absent), "panel credible sets": len(top), "own noQ top = tops_2612 gene_noQ": int((T == top).sum()), "differ": int((T != top).sum())}


def groups(df):
    dq = df.gene_noQ != df.gene_FULL; dp = dq & (df.gene_noP != df.gene_FULL)
    return np.where(dp & (df["sub"] == "protein"), "DP", np.where(dq, "D", "I"))


def prec(df, rng, nb=2000):
    """Each gene once within a group: mean over genes of the gene's mean correctness. Bootstrap: genes drawn with replacement (joint over groups)."""
    genes = df.gene.unique(); gi = {g: i for i, g in enumerate(genes)}; res = {}; draws = rng.choice(len(genes), size=(nb, len(genes)))
    cnt = np.zeros((nb, len(genes)))
    for b in range(nb):
        cnt[b] = np.bincount(draws[b], minlength=len(genes))
    for g in ("D", "I"):
        x = df[df.grp == g]; per = x.groupby("gene").agg(c=("ok", "mean"), s=("score_rel", "mean")); idx = np.array([gi[k] for k in per.index])
        e = per.c.mean() * 100; es = per.s.mean() * 100; c = cnt[:, idx]; bp = 100 * (c * per.c.to_numpy()).sum(1) / c.sum(1); bs = 100 * (c * per.s.to_numpy()).sum(1) / c.sum(1); res[g] = (e, es, bp, bs, len(per))
    d = res["D"][0] - res["I"][0]; bd = res["D"][2] - res["I"][2]; lo, hi = np.nanpercentile(bd, [2.5, 97.5])
    wd = ("QTL-dependent picks are less often right" if d <= -10 else "less often right, by less than 10 points") if hi < 0 else "QTL-dependent picks are more often right" if lo > 0 else "as often right (within 10 points)" if (lo > -10 and hi < 10) else "undecided"
    return {"precision D": res["D"][0], "precision I": res["I"][0], "stated D": res["D"][1], "stated I": res["I"][1], "Delta": d, "ci95": [float(lo), float(hi)], "word": wd, "genes D, I": [res["D"][4], res["I"][4]]}


def main():
    A = json.load(open(O / "analysis.json"))["2612"]; P = pd.read_parquet(O / "panels_2612.parquet"); T = pd.read_parquet(O / "tops_2612.parquet")
    out = {"refit": refit_check(set(P.credibleSetId))}; df = P.merge(T, on="credibleSetId"); df = df[~df.in_training].drop_duplicates(["credibleSetId", "gene", "panel"]).copy(); df["grp"] = groups(df); df["ok"] = (df.gene_FULL == df.gene).astype(float)
    s = df[df.score_rel >= .5]; ok = out["refit"]["differ"] == 0; rng = np.random.default_rng(2049)
    for name, q in (("PRIMARY (26.12): A + B pooled", s.sort_values("panel").drop_duplicates(["credibleSetId", "gene"])), ("A: protein + metabolite (known truth)", s[s.panel == "A"])):
        v = prec(q, rng); m = A[name]; gD, gI = m["groups"]["D"], m["groups"]["I"]; mm = m["Delta precision D - I"]
        good = abs(v["precision D"] - gD["precision"]["est"]) < .01 and abs(v["precision I"] - gI["precision"]["est"]) < .01 and abs(v["stated D"] - gD["stated"]["est"]) < .01 and abs(v["stated I"] - gI["stated"]["est"]) < .01 and abs(v["Delta"] - mm["est"]) < .01 and v["word"] == m["word"]
        out[name] = {"own": v, "main": {"precision D": gD["precision"]["est"], "precision I": gI["precision"]["est"], "Delta": mm, "word": m["word"]}, "match": bool(good)}; ok &= good
    pb = {}
    for pn in ("A", "B"):
        q = df[df.panel == pn]; brk = int(((q.gene_FULL != q.gene) & (q.gene_noQ == q.gene)).sum()); fix = int(((q.gene_FULL == q.gene) & (q.gene_noQ != q.gene)).sum()); m = A["PART 2"][pn]["all loci"]
        pb[pn] = {"breaks, fixes (own)": [brk, fix], "main": [m["QTL features make the pick wrong (breaks)"], m["QTL features fix the pick (fixes)"]]}; ok &= pb[pn]["breaks, fixes (own)"] == pb[pn]["main"]
    out["PART 2"] = pb
    t = T[T.score_rel >= .5][["credibleSetId", "gene_FULL", "gene_noQ"]]; cs = ds.dataset(sorted(glob.glob(str(R / "Data/ot_26_12/credible_set/*.parquet"))), format="parquet").to_table(columns=["id", "studyId"]).to_pandas()
    st = ds.dataset(sorted(glob.glob(str(R / "Data/ot_26_12/study/*.parquet"))), format="parquet").to_table(columns=["studyId", "studyType", "diseaseIds"]).to_pandas(); st = st[st.studyType == "gwas"]
    t = t.merge(cs, left_on="credibleSetId", right_on="id").merge(st, on="studyId").explode("diseaseIds").dropna(subset=["diseaseIds"]); t["dep"] = t.gene_noQ != t.gene_FULL
    g = t.groupby(["gene_FULL", "diseaseIds"]).dep.agg(["all", "size"]); n_only = int(g["all"].sum()); main_n = json.load(open(O / "supported.json"))["ot_2612"]["pairs resting ONLY on QTL-dependent picks"]
    out["ot_2612 pairs resting only on QTL-dependent picks"] = {"own": n_only, "main": main_n, "pairs own": len(g)}; ok &= n_only == main_n
    out["all_match"] = bool(ok); json.dump(out, open(O / "verify.json", "w"), indent=1, default=float); print("VERIFIED" if ok else "VERIFICATION FAILED"); raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
