"""v169_06 — does the change that lowers the overstatement (v169_04: the 26.12 training table in L2G 25.12) keep or raise accuracy on labels that share little with the QTL evidence? Stored fits of v168/v169, no new model.
Every model of the ladder (M0 to M4, see v169_04), complete (all its features), chromosomes held out, 20 fits, at the same GWAS loci with a call and a little-shared label; each labelled gene counts once.
Read-outs: accuracy on the call-built label; accuracy on the little-shared label; the same without QTL features; accuracy on the little-shared label where only other genes carry a call; the overstatement of v169_04.
Fixed before any accuracy was computed (only gains had been seen, in v169_04):
  main comparison   M1 - M0s (first run as M1 - M0, which also changed the xgboost version; corrected on review), accuracy on little-shared labels, top-1, every locus with a call
  conclusion        higher: interval above 0; lower: interval below 0; kept: lower bound above -1 point (the margin of the masking test, v145); otherwise undecided
  forecast          the paired gain difference at these loci has a half-width of 1.3 points, so a 1-point margin is reached only if the estimate is above about +0.3
Everything else is descriptive; the contrast "call-built minus little-shared" (do the two kinds of label judge a change differently?) was added after the first run. Writes results/v169_several_calls/accuracy.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v169_several_calls/accuracy.json. Inputs: those of v169_04 analysis (stored scores). Run: .venv/bin/python -P code/4_consequences/v169_several_calls/v169_06_accuracy.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v169_several_calls"; R168 = REPO / "results/v168_why_differ"; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v169_02_analysis as A  # noqa: E402
from v102_lib import gene_clusters  # noqa: E402

MARGIN = 1.0
STEPS = {"software (M0s - M0)": ("M0s", "M0"), "training table (M1 - M0s)": ("M1", "M0s"), "part of the settings on the old table (M2 - M0s)": ("M2", "M0s"), "settings on the new table (M3 - M1)": ("M3", "M1"), "new features (M4 - M3)": ("M4", "M3"), "all changes (M4 - M0)": ("M4", "M0")}


def word(e):
    return "higher" if e[1] > 0 else "lower" if e[2] < 0 else "kept within the margin" if e[1] > -MARGIN else "undecided"


def robustness(T, S, H, every):
    """Added on review: does the effect of the training table (O, and its parts A on call-built and B on little-shared labels) hold without the genes most in favour of it and by label type;
    does the contrast between the two kinds of label hold without the genes most in favour of it?"""
    X = {}; gene = T.gene.to_numpy()
    def without(V, n):  # noqa: E306
        t = pd.Series(V.mean(0)).groupby(gene).mean().round(9).sort_values(kind="stable"); return ~T.gene.isin(t.index[:n]).to_numpy()
    for ms in A.MEAS:
        g = {m: A.gains(T, f, ms) for m, f in S.items()}; D = lambda x, y: {"O": g[x][0] - g[x][1] - g[y][0] + g[y][1], "A": g[x][0] - g[y][0], "B": g[x][1] - g[y][1]}; d = D("M1", "M0s"); Y = X.setdefault(ms, {})  # noqa: E731,B023
        Y["training table (M1 - M0s)"] = A.est(d, T, every, 10000); t = pd.Series(d["O"].mean(0)).groupby(gene).mean(); e = A.MEAS[ms]; Y["genes that lower / raise / neither"] = [int((t < -e).sum()), int((t > e).sum()), int((t.abs() <= e).sum())]
        for n in (5, 10, 20):
            Y[f"without the {n} genes most in favour"] = A.est(d, T, without(d["O"], n), 10000)
        for nm, k in (("burden labels", T.type == "burden"), ("CRISPRi labels", T.type == "crispri"), ("metabolite and Mendelian labels", T.type.isin(["metabolite", "mendelian"]))):
            Y[nm] = A.est(d, T, k.to_numpy(), 10000)
    c = {a: H["M4"][a] - H["M0"][a] for a in H["M0"]}; c["contrast"] = c["call-built labels"] - c["little-shared labels"]; X["whole release, accuracy on the two kinds of label"] = {"all": A.est(c, T, every, 10000)} | {f"without the {n} genes most in favour of the contrast": A.est(c, T, without(c["contrast"], n), 10000) for n in (5, 10, 20)}
    return X


def tables():
    """Share of positive and of negative training rows with a colocalisation (h4 >= 0.8), and overlap of the positive genes."""
    R, G = {}, []
    for nm, p in (("25.12", "ot_l2g_model_25_12"), ("26.12", "ot_l2g_model_26_12")):
        d = pd.read_parquet(REPO / "Data" / p / "train.parquet"); y = d.goldStandardSet.isin([1, "positive"]).to_numpy(); G.append(set(d.geneId[y])); R[nm] = {w: {q: round(100 * float((d[f"{q}ColocH4Maximum"][k] >= .8).mean()), 1) for q in ("eQtl", "sQtl", "pQtl")} for w, k in (("positives, %", y), ("negatives, %", ~y))}
    R["positive genes shared by both tables"] = len(G[0] & G[1]); return R


def main():
    K1, K2 = (pd.read_parquet(p / "features26.parquet", columns=["id", "gene", "rank"]) for p in (R168, OUT)); n = len(K1); col = ["id", "chromosome", "pos", "gene", "type", "callA"]
    o = pd.read_parquet(R168 / "old_loci.parquet"); o = o[o.id26.notna()]; w = pd.read_parquet(REPO / "results/v164_new_loci/calls.parquet"); w = w[w.call_any.notna()]; s = pd.read_parquet(OUT / "loci.parquet")
    T = pd.concat([o.assign(callA=o.call_any)[col].assign(set="one"), w.assign(callA=w.call_any)[col].assign(set="one"), s[col + ["called"]].assign(set="several")], ignore_index=True)
    T["other_only"] = [g not in set(c) if k == "several" else g != a for g, c, k, a in zip(T.gene, T.called, T.set, T.callA)]
    q = T.assign(i=range(len(T)), p=T.pos.astype(int)).sort_values(["chromosome", "p"]); b = (q.chromosome != q.chromosome.shift()) | (q.p - q.p.shift() >= 1_000_000); T.loc[q.i.to_numpy(), "bp"] = b.cumsum().to_numpy(); T["block"] = gene_clusters([[f"b{int(x)}", y, z] for x, y, z in zip(T.bp, T.gene, T.callA)])
    S = {m: {"one": A.Fits(K1, dict(np.load(R168 / f"scores{v}.npz"))), "several": A.Fits(K2, dict(np.load(OUT / f"scores{v}.npz")))} for m, v in (("M0", "25"), ("M4", "26"))}
    for m in ("M0s", "M1", "M2", "M3"):
        z = np.load(OUT / f"scores_ladder_{m}.npz"); S[m] = {"one": A.Fits(K1, {a: z[a][:, :n] for a in z.files}), "several": A.Fits(K2, {a: z[a][:, n:] for a in z.files})}
    near = pd.concat([K1.assign(set="one"), K2.assign(set="several")]); near = near[near["rank"] == near.groupby(["set", "id"])["rank"].transform("min")].drop_duplicates(["set", "id"]).set_index(["set", "id"]).gene; nb = near.reindex(pd.MultiIndex.from_frame(T[["set", "id"]])).to_numpy()

    def hit(F, arm, lab, ms):
        V = np.zeros((20, len(T)))
        for k, f in F.items():
            j = (T.set == k).to_numpy(); i = f.ix.reindex(pd.MultiIndex.from_arrays([T.id[j], T[lab][j]])).fillna(-1).astype(int).to_numpy(); r = f.rr[arm][:, i]; V[:, j] = np.where(i >= 0, (r == 1).astype(float) if ms == "top-1 accuracy" else r, 0)
        return V
    every = np.ones(len(T), bool); strata = {"every locus with a call": every, "only other genes carry a call": T.other_only.to_numpy(), "the labelled gene carries a call": ~T.other_only.to_numpy(), "burden labels": (T.type == "burden").to_numpy(), "CRISPRi labels": (T.type == "crispri").to_numpy(), "metabolite and Mendelian labels": T.type.isin(["metabolite", "mendelian"]).to_numpy()}
    R = {"margin": MARGIN, "share of loci where only other genes carry a call, %": round(100 * float(T.other_only.mean()), 1), "models": {}, "steps": {}}; w1 = 1 / T.groupby("gene").gene.transform("size"); R["the same, each gene once, %"] = round(100 * float((T.other_only * w1).sum() / w1.sum()), 1)
    for ms in A.MEAS:
        H = {m: {"call-built labels": hit(F, "FULL", "callA", ms), "little-shared labels": hit(F, "FULL", "gene", ms), "little-shared labels, no QTL features": hit(F, "no_Q", "gene", ms)} for m, F in S.items()}; R["models"][ms], R["steps"][ms] = {}, {}
        for st, k in strata.items():
            R["models"][ms][st] = {m: A.est(h, T, k, 4000) for m, h in H.items()}; R["steps"][ms][st] = {}
            if ms == "top-1 accuracy":
                R["models"][ms][st]["nearest gene"] = A.est({"call-built labels": np.tile((nb == T.callA.to_numpy()).astype(float), (20, 1)), "little-shared labels": np.tile((nb == T.gene.to_numpy()).astype(float), (20, 1))}, T, k, 4000)
            for nm, (x, y) in STEPS.items():
                D = {a: H[x][a] - H[y][a] for a in H[x]}; e = A.est(D | {"call-built minus little-shared": D["call-built labels"] - D["little-shared labels"]}, T, k, 10000); e["conclusion, little-shared labels"] = word(e["little-shared labels"]); R["steps"][ms][st][nm] = e
    R["MAIN: training table, accuracy on little-shared labels"] = R["steps"]["top-1 accuracy"]["every locus with a call"]["training table (M1 - M0s)"]["little-shared labels"] + [R["steps"]["top-1 accuracy"]["every locus with a call"]["training table (M1 - M0s)"]["conclusion, little-shared labels"]]
    R["robustness"] = robustness(T, S, {m: {"call-built labels": hit(F, "FULL", "callA", "top-1 accuracy"), "little-shared labels": hit(F, "FULL", "gene", "top-1 accuracy")} for m, F in S.items()}, every); R["what the tables hold"] = tables()
    json.dump(R, open(OUT / "accuracy.json", "w"), indent=1); h = lambda v: f"{v[0]:+6.2f} [{v[1]:6.2f}, {v[2]:6.2f}]"  # noqa: E731
    print({k: v for k, v in R.items() if k not in ("models", "steps", "robustness")}); [print("\n== robustness |", ms, "\n" + "\n".join(f"  {a:60s} " + (" | ".join(f"{k} {h(v)}" for k, v in e.items() if isinstance(v, list)) if isinstance(e, dict) else str(e)) for a, e in Y.items())) for ms, Y in R["robustness"].items()]
    for part in ("models", "steps"):
        for ms, X in R[part].items():
            for st, Y in X.items():
                print(f"\n== {part} | {ms} | {st} ({Y[next(iter(Y))]['loci']} loci, {Y[next(iter(Y))]['genes']} genes)"); [print(f"  {m:38s}", " | ".join(h(v) for k, v in e.items() if isinstance(v, list)), e.get("conclusion, little-shared labels", "")) for m, e in Y.items()]


if __name__ == "__main__":
    main()
