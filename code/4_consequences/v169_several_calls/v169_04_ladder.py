"""v169_04 — which change between L2G 25.12 and 26.12 lowers the overstatement at GWAS loci? One change at a time, every model reading the same 26.12 features at the same loci. Diagnosis, post hoc.
  M0  25.12 as released: its training table, 25 features, its settings (100 trees, no weights)
  M0s the same model fitted with the xgboost version of 26.12 (3.4.1; 25.12 was released with 3.1.2)   -> M0s - M0: the software. M1 to M4 all use 3.4.1.
  M1  the 26.12 training table with the 25 features and settings of 25.12              -> M1 - M0s: the training table
      V25, V26: the 25.12 training sets found in 26.12 credible sets, with their 25.12 labels and the feature values of 25.12 or of 26.12 -> V26 - V25: the feature values; M1 - V26: the rows and labels
  M2  the 25.12 table and features with the 26.12 settings that apply to it (300 trees, max_delta_step 1; its association weights need a column the 25.12 table does not have, so M2 is not the full settings of 26.12)
  M3  M1 with all settings of 26.12 (300 trees, max_delta_step 1, association-unit weights) -> M3 - M1: the settings
  M4  26.12 as released: M3 with its four new features (trans-pQTL colocalisation, enhancer-to-gene)  -> M4 - M3: the new features
M0 and M4 are the stored fits of v168 and v169. Loci: every GWAS locus with a call (v168: one called gene, earlier and newer loci; v169: several). Read-out: overstatement O and the gain A on call-built
labels, by accuracy and by rank, with all QTL features against none; steps as paired differences. Writes results/v169_several_calls/ladder.json and scores_ladder_*.npz.
Steps: fit (.venv_xgb341) | analysis (.venv). Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v169_several_calls/ladder.json. Inputs: those of v168 and v169; Data/ot_l2g_model_25_12; Data/ot_l2g_model_26_12.
  Run: code/4_consequences/v169_several_calls/run_ladder.sh (4 threads, below 5 GB)
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v169_several_calls"; R168 = REPO / "results/v168_why_differ"; sys.path[:0] = [str(REPO / "code/4_consequences/v168_why_differ"), str(REPO / "code/4_consequences/v169_several_calls")]
F25 = ("PQTL", "EQTL", "SQTL")


def matched(a, f25):
    """The 25.12 training rows whose credible set (same study, lead variant and method) is in 26.12, with both sets of feature values; and how their labels compare with the 26.12 table."""
    import glob
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    import v119_lib as B
    from v101_01_coverage import OT, pds
    key = lambda x: x.astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True)  # noqa: E731
    m = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "variantId", "finemappingMethod", "chromosome"], pc.field("studyLocusId").isin(sorted(set(a.studyLocusId)))).drop_duplicates("studyLocusId"); m["mk"] = key(m.finemappingMethod)
    n = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_26_12/credible_set/*.parquet")))).to_table(columns=["id", "studyId", "leadVariantId", "fineMappingMethod"], filter=pc.field("studyId").isin(pa.array(sorted(set(m.studyId)), pa.large_string()))).to_pandas().rename(columns={"id": "id26", "leadVariantId": "variantId"}); n["mk"] = key(n.fineMappingMethod); n = n[~n.duplicated(["studyId", "variantId", "mk"], keep=False)]
    x = m.merge(n, on=["studyId", "variantId", "mk"])[["studyLocusId", "id26", "chromosome"]]; t = a.merge(x, on="studyLocusId"); G = B.feature_matrix(set(x.id26)).rename(columns={"credibleSetId": "id26"}); u = t[["id26", "geneId"]].merge(G, on=["id26", "geneId"], how="left"); ok = u[f25[0]].notna().to_numpy(); t, u = t[ok].reset_index(drop=True), u[ok].reset_index(drop=True); y = t.goldStandardSet.isin([1, "positive"]).to_numpy(int)
    b = pd.read_parquet(REPO / "Data/ot_l2g_model_26_12/train.parquet", columns=["credibleSetId", "geneId", "goldStandardSet"]).rename(columns={"credibleSetId": "id26", "goldStandardSet": "y26"}); j = t[["id26", "geneId"]].assign(y=y).merge(b, on=["id26", "geneId"]); sh = lambda d: {q: [round(100 * float((d[f"{q}ColocH4Maximum"][k] >= .8).mean()), 1) for k in (y == 1, y == 0)] for q in ("eQtl", "sQtl", "pQtl")}  # noqa: E731
    info = {"25.12 training sets": int(a.studyLocusId.nunique()), "found in 26.12 credible sets": int(t.id26.nunique()), "of these in the 26.12 table": int(j.id26.nunique()), "sets of the 26.12 table": int(b.id26.nunique()), "positives of the 26.12 table": int(b.y26.sum()), "of these in sets not in the 25.12 table": int(b.y26[~b.id26.isin(j.id26)].sum()), "rows in both tables": len(j), "of these with another label": int((j.y != j.y26).sum()), "colocalisation (h4 >= 0.8) on the matched rows, % of positives and of negatives, 25.12 values": sh(t), "the same, 26.12 values": sh(u)}
    json.dump(info, open(OUT / "ladder_tables.json", "w"), indent=1); print(info, flush=True); return t[f25].to_numpy(np.float32), u[f25].to_numpy(np.float32), y, t.chromosome.astype(str).to_numpy()


def fit():
    import pyarrow.compute as pc
    import v168_01_grid as G
    import v119_lib as B
    import xgboost as xgb
    from v101_01_coverage import OT, pds
    B.configure(); F = pd.concat([pd.read_parquet(R168 / "features26.parquet").assign(part="one"), pd.read_parquet(OUT / "features26.parquet").assign(part="several")], ignore_index=True)
    a = pd.read_parquet(REPO / "Data/ot_l2g_model_25_12/train.parquet"); f25 = json.load(open(R168 / "feats25.json"))["features"]; ya = (a.goldStandardSet.isin([1, "positive"])).astype(int).to_numpy(); ca = a.studyLocusId.map(pds(OT / "credible_set_25.12", ["studyLocusId", "chromosome"], pc.field("studyLocusId").isin(sorted(set(a.studyLocusId)))).drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome.astype(str)).to_numpy()
    b, _ = B.splits(); cb = b.credibleSetId.map(B.credible26(["id", "chromosome"], pc.field("id").isin(sorted(set(b.credibleSetId)))).set_index("id").chromosome.astype(str)).to_numpy(); yb = b.goldStandardSet.to_numpy(int); Q = {f for k in F25 for f in B.FAMILIES[k]}
    old = {k: v for k, v in B.HP.items() if k not in ("n_estimators", "max_delta_step", "gamma", "random_state")} | {"n_estimators": 100}; new = {k: v for k, v in B.HP.items() if k != "random_state"}; Xa, Xb = a[f25].to_numpy(np.float32), b[f25].to_numpy(np.float32)
    def mk(X, y, hp, w):  # noqa: E306
        return lambda k, fi, s, Z: xgb.XGBClassifier(**hp, random_state=s, n_jobs=1).fit(X[k][:, fi], y[k], sample_weight=B.unit_weights(b[k]) if w else None).predict_proba(Z)[:, 1]
    X5, X6, ym, cm = matched(a, f25); assert xgb.__version__ == "3.4.1"
    for nm, args, ch in (("M0s", (Xa, ya, old, False), ca), ("V25", (X5, ym, old, False), cm), ("V26", (X6, ym, old, False), cm), ("M1", (Xb, yb, old, False), cb), ("M2", (Xa, ya, new, False), ca), ("M3", (Xb, yb, new, True), cb)):
        if not (OUT / f"scores_ladder_{nm}.npz").exists():
            np.savez_compressed(OUT / f"scores_ladder_{nm}.npz", **G.run(F, f25, {"FULL": set(), "no_Q": Q}, ch, mk(*args))); print("done", nm, flush=True)


def analysis():
    import v169_02_analysis as A  # (its path list gives the other stages)
    from v102_lib import gene_clusters
    K1, K2 = (pd.read_parquet(p / "features26.parquet", columns=["id", "gene", "rank"]) for p in (R168, OUT)); n = len(K1); col = ["id", "chromosome", "pos", "gene", "callA"]; o = pd.read_parquet(R168 / "old_loci.parquet"); o = o[o.id26.notna()]; w = pd.read_parquet(REPO / "results/v164_new_loci/calls.parquet"); w = w[w.call_any.notna()]
    T = pd.concat([o.assign(callA=o.call_any)[col].assign(set="one"), w.assign(callA=w.call_any)[col].assign(set="one"), pd.read_parquet(OUT / "loci.parquet")[col].assign(set="several")], ignore_index=True); s = T.assign(i=range(len(T)), p=T.pos.astype(int)).sort_values(["chromosome", "p"]); b = (s.chromosome != s.chromosome.shift()) | (s.p - s.p.shift() >= 1_000_000)
    T.loc[s.i.to_numpy(), "bp"] = b.cumsum().to_numpy(); T["block"] = gene_clusters([[f"b{int(x)}", y, z] for x, y, z in zip(T.bp, T.gene, T.callA)]); S = {}
    for m, v in (("M0", "25"), ("M4", "26")):
        S[m] = {"one": A.Fits(K1, dict(np.load(R168 / f"scores{v}.npz"))), "several": A.Fits(K2, dict(np.load(OUT / f"scores{v}.npz")))}
    for m in ("M0s", "V25", "V26", "M1", "M2", "M3"):
        z = np.load(OUT / f"scores_ladder_{m}.npz"); S[m] = {"one": A.Fits(K1, {a: z[a][:, :n] for a in z.files}), "several": A.Fits(K2, {a: z[a][:, n:] for a in z.files})}
    R = {"training tables": {}, "loci": {"one called gene": int((T.set == "one").sum()), "several called genes": int((T.set == "several").sum())}}
    for nm, p, l in (("25.12", "ot_l2g_model_25_12", "studyLocusId"), ("26.12", "ot_l2g_model_26_12", "credibleSetId")):
        d = pd.read_parquet(REPO / "Data" / p / "train.parquet"); y = d.goldStandardSet.isin([1, "positive"]); od = lambda f: round(float((lambda a, c: (a / (1 - a)) / (c / (1 - c)))((d[f][y] >= .8).mean(), (d[f][~y] >= .8).mean())), 1)  # noqa: E731,B023
        R["training tables"][nm] = {"rows": len(d), "credible sets": int(d[l].nunique()), "positives": int(y.sum()), "genes": int(d.geneId[y].nunique()), "odds ratio of h4 >= 0.8, positives against negatives": {k: od(f"{k}ColocH4Maximum") for k in ("eQtl", "sQtl", "pQtl")}}
    for ms in A.MEAS:
        g = {m: A.gains(T, v, ms) for m, v in S.items()}; X = {}
        for nm, k in (("several called genes", (T.set == "several").to_numpy()), ("every locus with a call", np.ones(len(T), bool))):
            X[nm] = {m: A.est({"A": a, "B": b_, "O": a - b_}, T, k, 4000) for m, (a, b_) in g.items()}; d = lambda x, y: A.est({"O": g[x][0] - g[x][1] - g[y][0] + g[y][1], "A": g[x][0] - g[y][0], "B": g[x][1] - g[y][1]}, T, k, 10000)  # noqa: E731,B023
            X[nm] |= {"software (M0s - M0)": d("M0s", "M0"), "training table (M1 - M0s)": d("M1", "M0s"), "  feature values only (V26 - V25)": d("V26", "V25"), "  rows and labels only (M1 - V26)": d("M1", "V26"), "settings on the new table (M3 - M1)": d("M3", "M1"), "new features (M4 - M3)": d("M4", "M3"), "part of the settings on the old table (M2 - M0s)": d("M2", "M0s"), "all changes (M4 - M0)": d("M4", "M0")}
        R[ms] = X
    json.dump(R, open(OUT / "ladder.json", "w"), indent=1); h = lambda v: f"{v[0]:+.2f} [{v[1]:.2f}, {v[2]:.2f}]"  # noqa: E731
    print(json.dumps(R["training tables"], indent=0), R["loci"])
    for ms in A.MEAS:
        for nm, X in R[ms].items():
            print("\n==", ms, "|", nm); [print(f"  {a:40s}", " ".join(f"{q} {h(v[q])}" for q in "ABO")) for a, v in X.items()]


if __name__ == "__main__":
    {"fit": fit, "analysis": analysis}[sys.argv[1]]()
