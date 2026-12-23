"""v147_02 — Amendment 55, separate recomputation of both primaries (run with .venv, xgboost 3.1.2). Nothing imported from v141_* or v147_*.
Own: released 25.12 booster read from the skops zip; refits without QTL and without pQTL features (published hyperparameters, train.parquet); scores on
the rebuilt feature tables of v136 and v138; top genes (score, distanceSentinelFootprint, gene id); groups; PART 1 primary (precision DES - I, each gene
once; own bootstrap) and its word; PART 2 primary (logistic map fitted with scikit-learn on UKB-PPP, |O| before and after on held-out cohorts, success).
Compares with analysis.json (estimates to its rounding, 0.01; words and the success flag exactly). Writes verify.json; exit 1 on mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v147_calibration/ (F71); amendments named in its code: Amendment 55, Amendment 49.
  Inputs from earlier results (paths written in this file or its imports): v136_real_errors, v138_replication.
  Raw inputs named in this file or its imports: Data/ot_l2g_model_25_12.
  Run: .venv/bin/python code/6_remedies/v147_calibration/v147_02_verify.py  (logged runtime 11 s, logs/v147/v147_02_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/35_v147/v147_02_verify.py
End of reproduction notes.
"""
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

R = Path(__file__).resolve().parents[3]; O = R / "results/v147_calibration"; MD = R / "Data/ot_l2g_model_25_12"


def main():
    cols = json.load(open(MD / "config.json"))["sklearn"]["columns"]; feats = cols[3:]; z = zipfile.ZipFile(MD / "classifier.skops"); sc = json.loads(z.read("schema.json"))["content"]["content"]
    hp = {k: json.loads(v["content"]) for k, v in sc.items() if isinstance(v, dict) and v.get("is_json") and k in ("objective", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda", "scale_pos_weight", "random_state", "eval_metric", "n_estimators", "learning_rate", "tree_method")}
    hp.update({k: json.loads(v["content"]) for k, v in sc["kwargs"]["content"].items() if isinstance(v, dict) and v.get("is_json")}); hp = {k: v for k, v in hp.items() if v is not None}
    b = xgb.Booster(); b.__setstate__({"handle": bytearray(z.read([n for n in z.namelist() if n.endswith(".bin")][0]))})
    tr = pd.read_parquet(MD / "train.parquet"); noq = [f for f in feats if "QtlColoc" not in f]; nop = [f for f in feats if not f.startswith("pQtlColoc")]
    fm = pd.concat([pd.read_parquet(R / "results/v136_real_errors/fm.parquet"), pd.read_parquet(R / "results/v138_replication/in_l2g/fm.parquet")], ignore_index=True)
    fm["rel"] = b.predict(xgb.DMatrix(fm[feats].to_numpy(np.float32)))
    for nm, fs in (("q", noq), ("p", nop)):
        m = xgb.XGBClassifier(**hp, n_jobs=8).fit(tr[fs].to_numpy(np.float32), tr.goldStandardSet.to_numpy(int)); fm[nm] = m.predict_proba(fm[fs].to_numpy(np.float32))[:, 1]
    top = {k: fm.sort_values(["studyLocusId", k, "distanceSentinelFootprint", "geneId"], ascending=[True, False, False, True]).groupby("studyLocusId").agg(g=("geneId", "first"), s=(k, "first")) for k in ("rel", "q", "p")}
    L = pd.concat([pd.read_parquet(R / "results/v136_real_errors/loci.parquet", columns=["studyLocusId", "gene", "source"]).rename(columns={"source": "cohort"}),
                   pd.read_parquet(R / "results/v138_replication/loci.parquet", columns=["studyLocusId", "gene", "study"]).rename(columns={"study": "cohort"})]).set_index("studyLocusId")
    T = top["rel"].rename(columns={"g": "rel", "s": "score"}).join(top["q"].g.rename("q")).join(top["p"].g.rename("p")).join(L, how="inner")
    T["grp"] = np.where(T.q == T.rel, "I", np.where(T.p != T.rel, "DP", "DES")); T["ok"] = (T.rel == T.gene).astype(float)
    A = json.load(open(O / "analysis.json")); out = {}; okall = True
    H = T[T.score >= .5]; per = H[H.grp.isin(["DES", "I"])].groupby(["grp", "gene"]).ok.mean(); pD, pI = 100 * per["DES"].mean(), 100 * per["I"].mean()
    rng = np.random.default_rng(91); genes = per.index.get_level_values(1).unique().to_numpy(); bd = []
    dD, dI = per["DES"], per["I"]
    for _ in range(2000):
        s = pd.Series(rng.choice(genes, len(genes))).value_counts(); a = dD.reindex(s.index).dropna(); c = dI.reindex(s.index).dropna()
        bd.append(100 * ((a * s[a.index]).sum() / s[a.index].sum() - (c * s[c.index]).sum() / s[c.index].sum()))
    lo, hi = np.percentile(bd, [2.5, 97.5]); d = pD - pI
    wd = ("QTL-dependent picks are less often right" if d <= -10 else "less often right, by less than 10 points") if hi < 0 else "QTL-dependent picks are more often right" if lo > 0 else "as often right (within 10 points)" if (lo > -10 and hi < 10) else "undecided"
    m = A["PART 1"]["PRIMARY: released 25.12 model, all cohorts, DES vs I"]; good = abs(pD - m["DES"]["precision"]["est"]) < .01 and abs(pI - m["I"]["precision"]["est"]) < .01 and abs(d - m["Delta DES - I"]["est"]) < .01 and wd == m["word"]
    out["PART 1 primary"] = {"own": {"precision DES": pD, "precision I": pI, "Delta": d, "ci95": [lo, hi], "word": wd, "loci DES, I": [int((H.grp == "DES").sum()), int((H.grp == "I").sum())]}, "main word": m["word"], "match": bool(good)}; okall &= good
    X = T[T.grp != "DP"].copy(); f = X[X.cohort == "UKB_PPP_EUR"].copy(); h = X[X.cohort != "UKB_PPP_EUR"].copy(); res = {}
    for q in (f, h):  # each gene once within group, within the fit set and within the held-out set
        q["w"] = 1 / q.groupby(["grp", "gene"]).gene.transform("size")
    lg = lambda s: np.log(np.clip(s, 1e-4, 1 - 1e-4) / (1 - np.clip(s, 1e-4, 1 - 1e-4)))  # noqa: E731
    for g in ("DES", "I"):
        a = f[f.grp == g]; mdl = LogisticRegression(C=1e12, max_iter=100000, tol=1e-12).fit(lg(a.score.to_numpy())[:, None], a.ok.to_numpy(int), sample_weight=a.w.to_numpy()); t = h[h.grp == g]
        cal = mdl.predict_proba(lg(t.score.to_numpy())[:, None])[:, 1]; w = t.w.to_numpy(); res[g] = [100 * abs((w * t.score).sum() - (w * t.ok).sum()) / w.sum(), 100 * abs((w * cal).sum() - (w * t.ok).sum()) / w.sum()]
    succ = res["DES"][1] <= .5 * res["DES"][0] and res["I"][1] <= res["I"][0] + 1; mm = A["PART 2"]["25.12, map fitted on UKB-PPP signals (rebuilt features)"]["PRIMARY: held-out cohorts (Sun 2018, EPIC, MESA)"]
    good = all(abs(res[g][i] - mm["D" if g == "DES" else "I"][k]["est"]) < .01 for g in res for i, k in ((0, "|O| before"), (1, "|O| after"))) and succ == mm["registered success (|O| of D at least halved, I not worse by > 1 point)"]
    out["PART 2 primary"] = {"own |O| before, after": res, "own success": bool(succ), "match": bool(good)}; okall &= good
    out["all_match"] = bool(okall); json.dump(out, open(O / "verify.json", "w"), indent=1, default=float); print("VERIFIED" if okall else "VERIFICATION FAILED"); raise SystemExit(0 if okall else 1)


if __name__ == "__main__":
    main()
