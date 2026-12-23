"""v163_01 — the GWAS-locus overstatement of v139 (F63) measured with the rank of the labelled gene instead of top-1 accuracy, at the same loci, with the same labels and the same fits.
Why: top-1 accuracy changes only where the evidence changes the winner, so in v139 26 of 319 genes carried the result. The rank moves at most loci.
Design, fixed before any outcome of this stage was computed:
  credit   = reciprocal rank of the labelled gene among the locus's candidates (1 = first), times 100; ties go to the gene nearest the lead (v139's order). cS2G: candidates without a score
             follow the scored ones in order of distance, so a silent locus is ranked by distance.
  gain     = credit with the evidence minus credit without it; A on the label built from the call, B on the little-shared label, O = A - B (overstatement). Each labelled gene counts once;
             interval from v139_02.interval (10,000 draws of blocks, and of the 20 L2G fits).
  PRIMARY  = L2G, all QTL features (v139's primary cell). Secondary: the other cells of v139. Conclusion word: v139_02.word ('overstatement at GWAS loci' if the interval is above 0).
  Checks   = genes that raise or lower O; O without the 5, 10 and 20 genes that favour it most; loci without a pQTL call; coincidental labels (v139's correction); label types; loci where
             the nearest gene is right or wrong.
The loci, labels and fits were used in v139, so this is a second measure of the same data, not a replication. As in v139 the sign is partly built in (evidence moves ranks towards the gene it
names); the size, and the gain by the little-shared label, are not.
Steps: cs2g (per-candidate cS2G scores, v139_00.cs2g rerun with its scores kept; its picks must equal the stored ones) | analysis. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v163_gwas_rank/.
  Inputs: results/v139_gwas_same_loci/{loci,cand}.parquet, picks.npz; results/v129_true_value/scores.npz; cS2G scores and variants as v139_00.
  Run: code/4_consequences/v163_gwas_rank/run_build.sh (memory cap 5 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v163_gwas_rank"; sys.path.insert(0, str(REPO / "code/4_consequences/v139_gwas_same_loci"))
import v139_00_build as B0  # noqa: E402
import v139_02_analysis as M  # noqa: E402


def cs2g():
    """v139_00.cs2g with the per-candidate scores captured where it picks the best one; nothing of v139 is written."""
    kept, save, one = [], {}, B0.Cand.one
    B0.Cand.one = lambda self, s: (kept.append(np.array(s)), one(self, s))[1]; real = np.savez_compressed
    B0.np.savez_compressed = lambda f, **k: save.update(k)
    try:
        B0.cs2g()
    finally:
        B0.Cand.one = one; B0.np.savez_compressed = real
    z = np.load(M.O / "picks.npz"); same = {k: bool((save[k] == z[k]).all()) for k in ("cS2G|FULL", "cS2G|noGTEX")}; print("picks equal the stored ones:", same)
    if not all(same.values()) or len(kept) != 2:
        sys.exit("STOP: the rerun of v139_00.cs2g differs from the stored picks")
    real(OUT / "cs2g_scores.npz", FULL=kept[0], noGTEX=kept[1])


class Ranks(M.Data):
    """v139_02.Data with the reciprocal rank as credit: every arm is an array (candidate rows) of 1/rank."""
    def __init__(self):
        super().__init__(); C = B0.Cand(); assert (C.gene == self.g).all(); self.C, self.dist = C, C.rank; z = np.load(REPO / "results/v129_true_value/scores.npz"); r = C.row(z["sl"][z["code"]], z["gene"]); k = r >= 0; self.rr, top = {}, []
        for i, a in enumerate(z["arms"]):
            for j, s in enumerate(z["seeds"]):
                x = np.full(len(C.K), -np.inf); x[r[k]] = z["scores"][i, j][k]; self.rr[f"L2G|{a}|{s}"] = self.recip(x); top.append(self.first(f"L2G|{a}|{s}"))
        c = np.load(OUT / "cs2g_scores.npz")
        for a in ("FULL", "noGTEX"):
            self.rr[f"cS2G|{a}"] = self.recip(c[a])
        self.agree_top1 = float(np.mean(top)); self.lab = {}

    def recip(self, score):
        """1/rank within the locus: score descending (relative tolerance as v139's ties: scores rounded to 12 significant digits), then distance."""
        s = np.where(np.isfinite(score), score, -np.inf); q = np.array([float(f"{v:.12g}") if np.isfinite(v) else -np.inf for v in s]); o = np.lexsort((self.dist, -q, self.C.code)); c = self.C.code[o]; st = np.r_[True, c[1:] != c[:-1]]; pos = np.arange(len(o)); rk = np.empty(len(o)); rk[o] = pos - np.maximum.accumulate(np.where(st, pos, 0)) + 1; return 1 / rk

    def first(self, k):
        p = self.z[k]; return float((self.rr[k][p[p >= 0]] == 1).mean())

    def arms(self, a, fill=True):
        return [("cS2G|FULL", "cS2G|noGTEX")] if a == "cS2G" else [(f"L2G|FULL|{s}", f"L2G|{a}|{s}") for s in M.SEEDS]

    def credit(self, p, y):
        r = self.C.row(self.L.id.to_numpy(), y); return np.where(r >= 0, self.rr[p][r], 0).astype(np.float32)


def analysis():
    D = Ranks(); L = D.L; print("stored top-1 picks that are rank 1 here:", D.agree_top1); y, nn, bl = L.gene.to_numpy(str), L.nearest.to_numpy(str), L.block.to_numpy(); ty = L.type.to_numpy(); pq = (L.n_pqtl > 0).to_numpy()
    R = {"credit": "100 / rank of the labelled gene", "primary": M.PRIMARY, "stored top-1 picks ranked first here (share)": D.agree_top1, "cells": {}}
    for nm, (s, a) in M.CELLS.items():
        k = L[f"call_{s}"].notna().to_numpy(); q = L[f"call_{s}"].fillna("").to_numpy(str); c = {"all": M.cell(D, s, a, k, coincidence=True)}; f = lambda m: M.cell(D, s, a, k & m, nb=4000) if (k & m).sum() > 4 else None  # noqa: E731,B023
        O = (D.gains(a, q) - D.gains(a, y)).mean(0); t = pd.DataFrame({"g": y[k], "o": O[k]}).groupby("g").o.mean().sort_values(); c["genes"] = {"raise it": int((t > 0.005).sum()), "lower it": int((t < -0.005).sum()), "within half a point": int((t.abs() <= 0.005).sum())}
        tot = t.sum(); c["share of the estimate from the 5 genes that favour it most"] = float(t[::-1][:5].sum() / tot) if tot else None
        for n in (5, 10, 20):
            c[f"without the {n} genes that favour it most"] = f(~np.isin(y, t.index[::-1][:n]))
        c["loci without a pQTL call"], c["nearest gene wrong"], c["nearest gene right"] = f(~pq), f(nn != y), f(nn == y); c["labels differ"] = f(q != y); c["share at most 0.10"] = f(L.share.to_numpy() <= 0.1)
        c["type"] = {v: f(ty == v) for v in ("metabolite", "mendelian", "crispri", "burden")}; c["not used in F2 or F46"] = f(~(L.used_F2 | L.used_F46).to_numpy()); R["cells"][nm] = c; print("done", nm, flush=True)
    json.dump(R, open(OUT / "analysis.json", "w"), indent=1); g = lambda v: f"{v['est']:+.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"  # noqa: E731
    for nm, c in R["cells"].items():
        print(nm, "|", c["all"]["loci"], c["all"]["genes"], "| A", g(c["all"]["A"]), "B", g(c["all"]["B"]), "O", g(c["all"]["O"]), c["all"]["word"], "| genes", c["genes"], "top5", round(c["share of the estimate from the 5 genes that favour it most"], 2))
        for n in ("without the 5 genes that favour it most", "without the 10 genes that favour it most", "without the 20 genes that favour it most", "loci without a pQTL call", "nearest gene wrong", "nearest gene right", "share at most 0.10", "not used in F2 or F46"):
            print("    ", n, *((c[n]["loci"], c[n]["genes"], g(c[n]["O"])) if c[n] else ("too few loci",)))
        print("     by coincidental share", {u: g(v) for u, v in c["all"]["by coincidental share"].items()}, "lower bound 0 at", c["all"]["share at which the lower bound is 0"]); print("     types", {u: g(v["O"]) for u, v in c["type"].items() if v})


if __name__ == "__main__":
    {"cs2g": cs2g, "analysis": analysis}[sys.argv[1]]()
