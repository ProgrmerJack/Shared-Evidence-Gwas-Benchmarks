"""v139_02 — Amendment 47: at GWAS loci with a little-shared label where a QTL source names one gene, is the gain from that evidence larger on the label built from its call than by the little-shared label?
Per locus, A = credit with minus without the evidence on the called gene; B = the same on the little-shared label; overstatement O = A - B. Each labelled gene counts once. Interval: 10,000 draws of blocks, and of the 20 fits for L2G.
Coincidental labels, share c: O_true = (O - c * O_wrong) / (1 - c), O_wrong = O with the little-shared label replaced by another random candidate (20 draws). Run with python -P. --selftest; --placebo (labels replaced at random, no real label read); default writes results/v139_gwas_same_loci/analysis.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v139_gwas_same_loci/ (F63); amendments named in its code: Amendment 47.
  Run: .venv/bin/python code/4_consequences/v139_gwas_same_loci/v139_02_analysis.py  (logged runtime 10 s, logs/v139/v139_02.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v139/v139_02_analysis.py
End of reproduction notes.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
O = Path(__file__).resolve().parents[3] / "results/v139_gwas_same_loci"; NB, SEED, MARGIN, SEEDS = 10000, 20261214, 2.0, range(101, 121); SHARES = (0.0, 0.06, 0.13, 0.25, 0.35)
CELLS = {"L2G, all QTL": ("any", "no_Q"), "cS2G, GTEx": ("gtex", "cS2G"), "L2G, eQTL": ("eqtl", "no_E"), "L2G, eQTL, GTEx call": ("gtex", "no_E"), "L2G, eQTL, other-cohort call": ("eother", "no_E"), "L2G, sQTL": ("sqtl", "no_S"), "L2G, pQTL": ("pqtl", "no_P")}; PRIMARY = "L2G, all QTL"


def word(c):
    return "overstatement at GWAS loci" if c[0] > 0 else "opposite" if c[1] < 0 else "no overstatement" if c[1] < MARGIN else "undecided"


class Data:
    def __init__(self):
        self.L = pd.read_parquet(O / "loci.parquet").sort_values("id", ignore_index=True); self.K = pd.read_parquet(O / "cand.parquet"); self.z = dict(np.load(O / "picks.npz")); self.g = self.K.gene.to_numpy(str); self.near = np.nonzero(self.K["rank"].to_numpy() == 0)[0]; assert (self.z["sl"] == self.L.id.to_numpy(str)).all(); i = self.K.id.to_numpy(str); self.st = np.r_[0, np.nonzero(i[1:] != i[:-1])[0] + 1, len(i)]

    def arms(self, a, fill=True):
        """Pairs (with, without) of candidate rows; -1 = no answer."""
        if a == "cS2G":
            p = (self.z["cS2G|FULL"], self.z["cS2G|noGTEX"]); return [tuple(np.where(x < 0, self.near, x) for x in p) if fill else p]
        return [(self.z[f"L2G|FULL|{s}"], self.z[f"L2G|{a}|{s}"]) for s in SEEDS]

    def credit(self, p, y):
        return np.where(p >= 0, self.g[p] == y, False).astype(np.float32)

    def gains(self, a, y, fill=True):
        return np.stack([self.credit(f, y) - self.credit(n, y) for f, n in self.arms(a, fill)])

    def other(self, rng, y):
        """A random candidate that is not y (y itself if it is the only one)."""
        o = y.copy()
        for i in range(len(y)):
            c = self.g[self.st[i]:self.st[i + 1]]; c = c[c != y[i]]
            if len(c):
                o[i] = c[rng.integers(len(c))]
        return o


def boot(block, nb, seed):
    u, b = np.unique(block, return_inverse=True); r = np.random.default_rng(seed); return b, r.multinomial(len(u), np.ones(len(u)) / len(u), nb).astype(np.float32), r


def interval(V, k, gene, block, nb=NB, seed=SEED):
    """V: {name: seeds x loci}. Weighted means over loci k, each gene once. Returns estimates, 95% intervals and draws."""
    n = int(k.sum()); ge = pd.Series(gene[k]); w = 1 / ge.map(ge.value_counts()).to_numpy(float); b, W, r = boot(block[k], nb, seed); den = W @ np.bincount(b, w); S = next(iter(V.values())).shape[0]; pick = r.integers(S, size=(nb, S)); o, dr = {}, {}
    for nm, v in V.items():
        x = v[:, k] * w; C = np.stack([np.bincount(b, q, minlength=W.shape[1]) for q in x]); t = W @ C.T; d = 100 * np.take_along_axis(t, pick, 1).mean(1) / den; dr[nm] = d; o[nm] = {"est": 100 * float(x.sum() / (S * w.sum())), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return o, dr, {"loci": n, "genes": int(ge.nunique()), "blocks": W.shape[1]}


def cell(D, s, a, k, fill=True, nb=NB, label=None, coincidence=False):
    L = D.L; y = L.gene.to_numpy(str) if label is None else label; q = L[f"call_{s}"].fillna("").to_numpy(str); A, B = D.gains(a, q, fill), D.gains(a, y, fill); V = {"A": A, "B": B, "O": A - B}; gene, bl = L.gene.to_numpy(), L.block.to_numpy()
    if coincidence:
        rng = np.random.default_rng(SEED + 1); V["O_wrong"] = A - np.mean([D.gains(a, D.other(rng, y), fill) for _ in range(20)], axis=0)
    o, dr, n = interval(V, k, gene, bl, nb); o |= n; ge = pd.Series(gene[k]); w = 1 / ge.map(ge.value_counts()).to_numpy(float); o["labels differ"] = [float((q[k] != y[k]).mean()), float((w * (q[k] != y[k])).sum() / w.sum())]; o["word"] = word(o["O"]["ci"])
    if coincidence:
        c_ = {}
        for c in SHARES:
            t = (dr["O"] - c * dr["O_wrong"]) / (1 - c); i = [float(np.percentile(t, 2.5)), float(np.percentile(t, 97.5))]; c_[str(c)] = {"est": (o["O"]["est"] - c * o["O_wrong"]["est"]) / (1 - c), "ci": i, "word": word(i)}
        o["by coincidental share"] = c_; g_ = np.linspace(0, 0.99, 991); e = [(o["O"]["est"] - c * o["O_wrong"]["est"]) / (1 - c) for c in g_]; lo = [float(np.percentile(dr["O"] - c * dr["O_wrong"], 2.5)) for c in g_]
        o["share at which the estimate is 0"] = next((float(c) for c, x in zip(g_, e) if x <= 0), None); o["share at which the lower bound is 0"] = next((float(c) for c, x in zip(g_, lo) if x <= 0), None)
    return o


def selftest():
    assert [word(c) for c in ([.1, 5], [-3, -1], [-1, 1.5], [-1, 3])] == ["overstatement at GWAS loci", "opposite", "no overstatement", "undecided"]
    v = np.zeros((2, 6)); v[:, 0] = 1; o, _, n = interval({"x": v}, np.ones(6, bool), np.array(list("aabcde")), np.arange(6), 2000, 1); assert abs(o["x"]["est"] - 100 * .5 / 5) < 1e-9 and n["genes"] == 5
    v = np.random.default_rng(3).normal(size=(1, 400)); o, _, _ = interval({"x": v}, np.ones(400, bool), np.arange(400).astype(str), np.arange(400), 4000, 1); assert abs((o["x"]["ci"][1] - o["x"]["ci"][0]) / 2 - 196 * v.std() / 20) < 1; print("selftest passed")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    D = Data(); L = D.L
    if "--placebo" in sys.argv:  # both labels replaced by random candidates: every mean must be near 0
        rng = np.random.default_rng(5); r = {}
        for nm, (s, a) in CELLS.items():
            k = L[f"call_{s}"].notna().to_numpy(); e = []
            for _ in range(20):
                x, y = D.other(rng, L.nearest.to_numpy(str)), D.other(rng, L.nearest.to_numpy(str)); v = (D.gains(a, x) - D.gains(a, y)).mean(0)[k]; e.append(100 * v.mean())
            r[nm] = [round(float(np.mean(e)), 2), round(float(np.std(e)), 2)]
        return print("placebo mean and spread", r)
    R = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "primary": PRIMARY, "cells": {}}
    ty, types = L.type.to_numpy(), L.types.to_numpy(str)
    for nm, (s, a) in CELLS.items():
        call = L[f"call_{s}"].notna().to_numpy(); y, q, nn = L.gene.to_numpy(str), L[f"call_{s}"].fillna("").to_numpy(str), L.nearest.to_numpy(str); c = {"registered": cell(D, s, a, call, coincidence=True)}; f2 = lambda m: cell(D, s, a, call & m, nb=4000) if (call & m).sum() > 4 else None  # noqa: E731
        if a == "cS2G":
            c["silent loci earn nothing"] = cell(D, s, a, call, fill=False, coincidence=True)
        c["type"] = {t: f2(ty == t) for t in ("metabolite", "mendelian", "crispri", "burden")} | {"metabolite + mendelian": f2(np.isin(ty, ["metabolite", "mendelian"]))}
        c["labels agree"], c["labels differ"] = f2(q == y), f2(q != y); c["nearest gene right"], c["nearest gene wrong"] = f2(nn == y), f2(nn != y)
        c["not used in F2 or F46"], c["not used in F2, F46 or F59"] = f2(~(L.used_F2 | L.used_F46).to_numpy()), f2(~(L.used_F2 | L.used_F46 | L.used_F59).to_numpy()); c["used in F2 or F46"] = f2((L.used_F2 | L.used_F46).to_numpy())
        c["no coding variant in the set"] = f2(~L.coding.to_numpy(bool)); big = pd.Series(L.gene[call]).value_counts().index[0]; c["without the most frequent gene"] = f2(y != big); c["share at most 0.10"] = f2(L.share.to_numpy() <= .1); c["FinnGen"], c["not FinnGen"] = (f2(L.studyId.str.contains("FINNGEN", case=False).to_numpy() == v) for v in (True, False))
        w = 1 / pd.Series(y).groupby(np.where(call, y, "-")).transform("size").to_numpy(); ac = {}
        for lab, t in (("called gene", q), ("little-shared label", y)):
            z = [[float((D.credit(p, t) * w)[call].sum() / w[call].sum()) for p in pr] for pr in D.arms(a)]; ac[lab] = {"with": 100 * float(np.mean([v[0] for v in z])), "without": 100 * float(np.mean([v[1] for v in z])), "nearest gene": 100 * float(((nn == t) * w)[call].sum() / w[call].sum())}
        c["accuracy"] = ac; R["cells"][nm] = c; print("done", nm, flush=True)
    json.dump(R, open(O / "analysis.json", "w"), indent=1)


if __name__ == "__main__":
    main()
