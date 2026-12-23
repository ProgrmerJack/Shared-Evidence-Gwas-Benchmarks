"""v152_02 — does a benchmark whose labels come from a second eQTL source (bulk cohorts other than GTEx) still overstate the value of GTEx evidence in cS2G, judged by the encoding gene at the same signals?
Signals: GTEx names exactly one gene AND the other cohorts name exactly one gene (v152_lib.eligible), first protein set, replication set, and both pooled. Per signal and judge J: credit of cS2G with the GTEx strategy minus without
(published weights, silence filled by the nearest gene body). Gain(J) = gene-weighted mean in points. PRIMARY: Delta_external = Gain(other-cohort label) - Gain(encoding gene), pooled. Secondary: Delta_GTEx = Gain(GTEx label) -
Gain(encoding gene); share of the GTEx-label inflation removed by switching labels = (Gain(GTEx) - Gain(other)) / Delta_GTEx, ratio taken in every bootstrap replicate (it rests only on signals where the two labels differ).
Words, fixed before computing: "second-source labels still overstate" if the 95% interval of Delta_external lies above 0; "second-source labels do not overstate" if it lies within -1 to +1; otherwise "undecided".
Each set: each encoding gene weight 1 within the set, blocks of v136/v138. Pooled: each gene weight 1 per set, blocks rebuilt over the pooled signals (1 Mb), so a gene in both sets is resampled as one. 5,000 replicates (v136_05.Boot).
Also: the published overstatement on all single GTEx calls of each set (gate: point estimates of F61 and F65 reproduced); silence earning nothing; label source with the two Estonian Biobank cohorts kept (v136/v138 definition);
random-label null: the other-cohort label and the encoding gene replaced by random candidates of the signal, 200 draws. Writes results/v152_second_source/analysis.json.
Run: RUN_LOG_DIR=logs/v152 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v152_02_analysis .venv/bin/python code/4_consequences/v152_second_source/v152_02_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v152_lib as V  # noqa: E402

A = V.A; NNULL = 200; SEED = 20261550


def word(q):
    lo, hi = q["ci95"]; return "second-source labels still overstate" if lo > 0 else "second-source labels do not overstate" if lo >= -1 and hi <= 1 else "undecided"


def selftest():
    q = lambda a, b: {"est": (a + b) / 2, "ci95": [a, b]}  # noqa: E731
    assert [word(q(*x)) for x in ((.1, 4), (-.9, .8), (-1.5, .5), (-3, -1.2), (-1, 1))] == ["second-source labels still overstate", "second-source labels do not overstate", "undecided", "undecided", "second-source labels do not overstate"]; print("words: self-test passed")


def ratio(num, den):
    """Point and percentile interval of num/den over replicates; den <= 0 in a replicate is counted and kept (the ratio is then not a share)."""
    r = num / den; x = r[1:][np.isfinite(r[1:])]; return {"est": float(r[0]), "ci95": [float(v) for v in np.percentile(x, [2.5, 97.5])], "replicates with Delta_GTEx <= 0, %": round(100 * float((den[1:] <= 0).mean()), 2)}


def block(D, J):
    """All quantities for one set of signals; D carries gene and block, J the three judges (rows x seeds)."""
    B = A.Boot(D.reset_index(drop=True)); m = {k: B.m(v) for k, v in J.items()}; dE, dG, dd = B.m(J["O"] - J["T"]), B.m(J["G"] - J["T"]), B.m(J["G"] - J["O"]); dif = (D.rg != D.ro).to_numpy(); ch = (D.f1 != D.f0).to_numpy()
    o = {"signals": len(D), "genes": int(D.gene.nunique()), "labels differ": int(dif.sum()), "labels differ and the pick changes": int((dif & ch).sum()), "gain judged by the GTEx label": A.ci(m["G"]), "gain judged by the other-cohort label": A.ci(m["O"]), "gain judged by the encoding gene": A.ci(m["T"]),
         "Delta_external (other-cohort label - encoding gene)": A.ci(dE), "Delta_GTEx (GTEx label - encoding gene)": A.ci(dG), "GTEx label - other-cohort label": A.ci(dd), "share of the GTEx-label inflation removed": ratio(dd, dG)}
    if dif.sum() >= 20:
        o["where the labels differ: gain by the GTEx label / other-cohort label / encoding gene"] = [A.ci(B.m(J[k], dif)) for k in ("G", "O", "T")]
    o["word"] = word(o["Delta_external (other-cohort label - encoding gene)"]); return o


def run(excl, fill=True):
    E = [V.eligible(w, excl) for w in (0, 1)]; J = [V.judges(D, Z, fill) for D, Z in E]; o = {}
    for w in (0, 1):
        o[V.SETS[w]] = block(E[w][0], J[w])
    P = pd.concat([E[0][0], E[1][0]], ignore_index=True); P["gene"] = P.set + "|" + P.gene; P["block"] = V.pooled_blocks(P); o["pooled"] = block(P, {k: np.concatenate([J[0][k], J[1][k]]) for k in ("G", "O", "T")}); return o


def gate():
    """Published overstatement on all single GTEx calls of each set, with the code of this stage; point estimates must equal F61 / F65 (corrected primary)."""
    st = {0: json.load(open(V.S1 / "analysis.json"))["cells"]["cS2G, GTEx"]["new genes, all signals"]["single calls"]["overstatement"]["est"], 1: json.load(open(V.S2 / "corrected.json"))["CORRECTED PRIMARY: several-gene assays left out"]["silence filled by the nearest gene (fixed in advance)"]["overstatement"]["est"]}; o = {}
    for w in (0, 1):
        out, K, D = V.gtex_single(w); Z = V.picks(out); D = D.assign(rg=D.rc); J = V.judges(D.assign(ro=D.rc), Z); B = A.Boot(D); x = A.ci(B.m(J["G"] - J["T"])); o[V.SETS[w]] = {"signals": len(D), "overstatement, this code": x, "stored point estimate": st[w], "equal": bool(abs(x["est"] - st[w]) < 1e-9)}
    return o


def null(excl):
    """Random-label null of Delta_external: other-cohort label and encoding gene drawn at random among the candidates of each signal (independently)."""
    g = np.random.default_rng(SEED); E = [V.eligible(w, excl)[0] for w in (0, 1)]; K = [V.cand(V.S1), V.cand(V.S2)]; P = pd.concat(E, ignore_index=True); P["gene"] = P.set + "|" + P.gene; P["block"] = V.pooled_blocks(P); Bs = [A.Boot(E[0]), A.Boot(E[1]), A.Boot(P)]; res = {k: [] for k in (*V.SETS, "pooled")}
    n = [np.bincount(k.code) for k in K]; st = [np.r_[0, np.cumsum(x[:-1])] for x in n]
    for _ in range(NNULL):
        xs = []
        for w in (0, 1):
            D = E[w]; li = D.li.to_numpy(); ro, rt = (st[w][li] + (g.random(len(D)) * n[w][li]).astype(int) for _ in range(2)); f1, f0 = D.f1.to_numpy(), D.f0.to_numpy(); xs.append(((f1 == ro) * 1. - (f0 == ro)) - ((f1 == rt) * 1. - (f0 == rt)))
        for nm, B, x in ((V.SETS[0], Bs[0], xs[0]), (V.SETS[1], Bs[1], xs[1]), ("pooled", Bs[2], np.concatenate(xs))):
            res[nm].append(A.ci(B.m(x)))
    return {nm: {"draws": NNULL, "mean estimate": float(np.mean([q["est"] for q in v])), "word frequency, %": {wd: round(100 * float(np.mean([word(q) == wd for q in v])), 1) for wd in ("second-source labels still overstate", "second-source labels do not overstate", "undecided")}, "interval excludes 0 above or below, %": round(100 * float(np.mean([q["ci95"][0] > 0 or q["ci95"][1] < 0 for q in v])), 1)} for nm, v in res.items()}


def main():
    selftest(); res = {"label source": f"bulk eQTL projects other than GTEx, without {', '.join(V.EXCL)} (Estonian Biobank; EGCUT samples are part of eQTLGen, an input of cS2G)", "gate: published overstatement reproduced": gate()}; print(json.dumps(res["gate: published overstatement reproduced"], indent=1), flush=True)
    assert all(v["equal"] for v in res["gate: published overstatement reproduced"].values()), "gate failed"
    res["PRIMARY: silence filled by the nearest gene"] = run(V.EXCL); print("primary done", flush=True); res["silence earns nothing"] = run(V.EXCL, False); res["label source with the Estonian Biobank cohorts kept (v136/v138 definition)"] = run(()); print("sensitivities done", flush=True)
    res["random-label null"] = null(V.EXCL); p = res["PRIMARY: silence filled by the nearest gene"]["pooled"]; res["decision"] = {"word": p["word"], "Delta_external": p["Delta_external (other-cohort label - encoding gene)"], "Delta_GTEx": p["Delta_GTEx (GTEx label - encoding gene)"], "share removed": p["share of the GTEx-label inflation removed"]}
    V.OUT.mkdir(exist_ok=True); json.dump(res, open(V.OUT / "analysis.json", "w"), indent=1); print(json.dumps(res["decision"], indent=1)); print("finished")


if __name__ == "__main__":
    main()
