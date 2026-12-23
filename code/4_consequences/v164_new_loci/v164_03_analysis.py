"""v164_03 — does the overstatement of F63 (top-1 accuracy) and F87 (reciprocal rank x 100) repeat at loci of studies new since release 25.12? Design, measures and words: v164_01.
Interval, gene weights and correction for coincidental labels are those of v139_02 (cell, interval), the ranking that of v163_01 (recip), run on the 26.12 scores of v164_02.
Added after the first results were read, and marked so in the output: the row without the block that lowers O most, the list of the most negative genes, and the difference from F63/F87.
Writes results/v164_new_loci/analysis.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v164_new_loci/.
  Inputs: results/v164_new_loci/{calls,cand}.parquet, scores.npz, forecast.json; results/v139_gwas_same_loci/{loci,cand}.parquet, picks.npz, results/v163_gwas_rank/cs2g_scores.npz and
  results/v129_true_value/scores.npz (pooled row only).
  Run: code/4_consequences/v164_new_loci/run_build.sh analysis (memory cap 5 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v164_new_loci"; sys.path[:0] = [str(REPO / "code" / d) for d in ("4_consequences/v163_gwas_rank", "4_consequences/v139_gwas_same_loci", "1_core/v100_v104_corrected_pipeline")]
import v139_02_analysis as M  # noqa: E402
import v163_01_rank as V63  # noqa: E402

MEAS = {"top-1 accuracy": 0.05, "reciprocal rank x 100": 0.005}  # value: change of a gene's mean O above which it counts as raising or lowering it (v139_04, v163_01)
CELLS = {"all QTL": ("any", "no_Q"), "eQTL": ("eqtl", "no_E"), "sQTL": ("sqtl", "no_S"), "pQTL": ("pqtl", "no_P")}; WORD = {"overstatement at GWAS loci": "replicates", "opposite": "opposite", "no overstatement": "null", "undecided": "undecided"}


class New(M.Data):
    """v139_02.Data on the new loci. Every arm is an array over candidate rows: 1 for the best row (top-1) or 1/rank."""
    def __init__(self, measure):
        V63.B0.OUT = OUT; self.C = V63.B0.Cand(); self.dist = self.C.rank; self.K, self.g = self.C.K, self.C.gene; self.L = pd.read_parquet(OUT / "calls.parquet").sort_values("id", ignore_index=True); assert (self.C.sl == self.L.id.to_numpy(str)).all()
        self.st = np.r_[np.nonzero(np.r_[True, np.diff(self.C.code) > 0])[0], len(self.K)]; z = np.load(OUT / "scores.npz"); self.partner, self.n = z["partner"], len(z["seeds"]); assert list(z["seeds"]) == list(M.SEEDS); self.cr = {}
        for a in z.files:
            if a not in ("seeds", "partner", "called"):
                r = np.stack([V63.Ranks.recip(self, s.astype(float)) for s in z[a]]); self.cr[a] = (r == 1).astype(np.float32) if measure == "top-1 accuracy" else r.astype(np.float32)

    def arms(self, a, fill=True):
        return [(("FULL_x" if a == "no_Q_x" else "FULL", j), (a, j)) for j in range(self.n)]

    def credit(self, p, y):
        r = self.C.row(self.L.id.to_numpy(), y); return np.where(r >= 0, self.cr[p[0]][p[1]][r], 0).astype(np.float32)

    def moved(self):
        """A and B when the evidence of the called gene sits on partner[j] and the call is rebuilt from it (fits x loci)."""
        r = self.C.row(self.L.id.to_numpy(), self.L.gene.to_numpy()); p = np.maximum(self.partner, 0); f, n = self.cr["MOVED"], self.cr["no_Q"]; return np.take_along_axis(f, p, 1) - np.take_along_axis(n, p, 1), f[:, r] - n[:, r]


def short(c):
    c["word"] = WORD[c["word"]]; return c


def ratio(dr, a, b, est):
    """Estimate and interval of a/b from paired draws; no interval when b is not above 0 in 97.5% of them."""
    bad = float((dr[b] <= 0).mean()); r = dr[a] / np.where(dr[b] == 0, np.nan, dr[b]); return {"est": est[a]["est"] / est[b]["est"] if est[b]["est"] else None, "ci": [float(np.nanpercentile(r, q)) for q in (2.5, 97.5)] if bad < 0.025 else None, "draws with a denominator of 0 or less": bad}


def pooled(D, measure):
    """Descriptive: loci of F63/F87 (L2G 25.12) and the new loci (L2G 26.12) stacked; a gene counts once over both; blocks rebuilt over both."""
    from v102_lib import gene_clusters
    V63.B0.OUT = M.O; o = M.Data() if measure == "top-1 accuracy" else V63.Ranks(); V63.B0.OUT = OUT; P, G = [], []
    for d in (o, D):
        q = d.L.call_any.fillna("").to_numpy(str); k = d.L.call_any.notna().to_numpy(); A, B = d.gains("no_Q", q), d.gains("no_Q", d.L.gene.to_numpy(str)); P.append(np.stack([A, B])[:, :, k]); G.append(d.L.loc[k, ["chromosome", "pos", "gene", "call_any"]])
    V, g = np.concatenate(P, 2), pd.concat(G, ignore_index=True); s = g.assign(i=range(len(g))).sort_values(["chromosome", "pos"]); new = (s.chromosome != s.chromosome.shift()) | (s.pos - s.pos.shift() >= 1_000_000); g.loc[s.i.to_numpy(), "bp"] = new.cumsum().to_numpy(); bl = np.asarray(gene_clusters([[f"b{int(b)}", x, y] for b, x, y in zip(g.bp, g.gene, g.call_any)]))
    r, _, n = M.interval({"A": V[0], "B": V[1], "O": V[0] - V[1]}, np.ones(len(g), bool), g.gene.to_numpy(), bl); m = P[0].shape[2]; e = []
    for u, d, sd in ((slice(0, m), o, M.SEED), (slice(m, None), D, M.SEED + 7)):  # difference of the two estimates of O, drawn independently (the sets share genes, so this is approximate)
        x, dr, _ = M.interval({"O": (V[0] - V[1])[:, u]}, np.ones(len(g[u]), bool), g.gene.to_numpy()[u], d.L.block.to_numpy()[d.L.call_any.notna().to_numpy()], seed=sd); e.append((x["O"]["est"], dr["O"]))
    r["O of F63/F87 minus O here"] = {"est": e[0][0] - e[1][0], "ci": [float(v) for v in np.percentile(e[0][1] - e[1][1], [2.5, 97.5])]}; return r | n


def main():
    fc = json.load(open(OUT / "forecast.json")); R = {"words": "replicates = interval of O above 0; opposite = below 0; null = upper end below 2; else undecided", "measures": {}}
    for ms, eps in MEAS.items():
        D = New(ms); L = D.L; y, nn, bl, ty = L.gene.to_numpy(str), L.nearest.to_numpy(str), L.block.to_numpy(), L.type.to_numpy(); pq = (L.n_pqtl > 0).to_numpy(); new = L.new_F63.to_numpy(bool); X = {"cells": {}}
        for nm, (s, a) in CELLS.items():
            k = L[f"call_{s}"].notna().to_numpy(); X["cells"][nm] = {"all": short(M.cell(D, s, a, k, coincidence=True)), "labelled gene did not carry F63": short(M.cell(D, s, a, k & new, coincidence=True)), "labelled gene carried F63": short(M.cell(D, s, a, k & ~new))}
        s, a = "any", "no_Q"; k = L.call_any.notna().to_numpy(); q = L.call_any.fillna("").to_numpy(str); c = X["cells"]["all QTL"]; f = lambda m, arm=a: short(M.cell(D, s, arm, k & m)) if (k & m).sum() > 4 else None  # noqa: E731,B023
        A, B = D.gains(a, q), D.gains(a, y); t = pd.DataFrame({"g": y[k], "o": (A - B).mean(0)[k]}).groupby("g").o.mean().sort_values(); tot = t.sum(); c["genes"] = {"raise it": int((t > eps).sum()), "lower it": int((t < -eps).sum()), "neither": int((t.abs() <= eps).sum()), "largest contributors (points)": {g: round(100 * v / len(t), 2) for g, v in t[::-1][:8].items()}, "most negative contributors (points)": {g: round(100 * v / len(t), 2) for g, v in t[:8].items() if v < 0}, "genes that did not carry F63": {"raise it": int((t[t.index.isin(y[k & new])] > eps).sum()), "lower it": int((t[t.index.isin(y[k & new])] < -eps).sum())}, "share of the estimate from the 5 that favour it most": float(t[::-1][:5].sum() / tot) if tot else None}
        for n in (5, 10, 20):
            c[f"without the {n} genes that favour it most"] = f(~np.isin(y, t.index[::-1][:n]))
        c["without a pQTL call"], c["with a pQTL call"] = f(~pq), f(pq); c["type"] = {v: f(ty == v) for v in ("metabolite", "mendelian", "burden")}; c["nearest gene right"], c["nearest gene wrong"] = f(nn == y), f(nn != y); c["call and label differ"] = f(q != y); c["fine-mapped (SuSiE)"], c["not fine-mapped"] = f(L.susie.to_numpy(bool)), f(~L.susie.to_numpy(bool))
        c["studies without UK Biobank"] = f(~L.ukb.to_numpy(bool)); c["one publication left out"] = {p: f((L.pubmedId != p).to_numpy()) for p in L.pubmedId[k].value_counts().index[:5]}; c["training rows of new studies left out"] = f(np.ones(len(L), bool), "no_Q_x")
        # post hoc, after the results were read: one block (a cluster of neighbouring genes) pulls the estimate down; the same row without it, for information only
        z = pd.DataFrame({"b": bl[k], "g": y[k], "o": (A - B).mean(0)[k]}); z["o"] /= z.groupby("g").o.transform("size"); low = z.groupby("b").o.sum().idxmin(); c["post hoc: without the block that lowers it most"] = f(bl != low) | {"loci of the block": int((k & (bl == low)).sum()), "labelled genes of the block": sorted(set(y[k & (bl == low)])), "called genes of the block": sorted(set(q[k & (bl == low)]))}
        for n in [n for n in c if n.startswith(("without the ", "post hoc"))]:  # loci chosen by their outcome: no word
            c[n].pop("word")
        w = 1 / pd.Series(y).groupby(np.where(k, y, "-")).transform("size").to_numpy(); m = lambda v: 100 * float((v * w)[k].sum() / w[k].sum())  # noqa: E731,B023
        near = {n: D.C.row(L.id.to_numpy(), g) for n, g in (("called gene", q), ("little-shared label", y))}; inv = D.dist
        c["level"] = {n: {"with": m(np.mean([D.credit(p[0], g) for p in D.arms(a)], 0)), "without": m(np.mean([D.credit(p[1], g) for p in D.arms(a)], 0)), "by distance alone": m((inv[near[n]] == 0).astype(float) if ms == "top-1 accuracy" else 1 / (1.0 + inv[near[n]]))} for n, g in (("called gene", q), ("little-shared label", y))}
        # share of the credited gain that the little-shared label confirms; built-in reference
        c["B/A"] = {}
        for n, u in (("all", k), ("labelled gene did not carry F63", k & new)):
            e, dr, _ = M.interval({"A": A, "B": B}, u, y, bl); c["B/A"][n] = ratio(dr, "B", "A", e)
        Ar, Br = D.moved(); has = k & (D.partner >= 0).all(0); assert ((D.partner >= 0).any(0) == (D.partner >= 0).all(0)).all(); V = {"A": A, "B": B, "O": A - B, "A moved": Ar, "B moved": Br, "O moved": Ar - Br, "O moved - O": Ar - Br - A + B}; c["built-in reference"] = {}
        for n, u in (("all loci with a swap partner", has), ("labelled gene did not carry F63", has & new), ("call and label agree", has & (q == y)), ("call and label differ", has & (q != y)), ("without a pQTL call", has & ~pq)):
            e, dr, z = M.interval(V, u, y, bl); c["built-in reference"][n] = e | z | {"O / O moved": ratio(dr, "O", "O moved", e)}
        X["pooled with F63/F87, descriptive"] = pooled(D, ms); h = lambda v: round((v["O"]["ci"][1] - v["O"]["ci"][0]) / 2, 2)  # noqa: E731
        X["forecast against reached half-width"] = {n: {"forecast": fc[ms][n]["expected half-width"], "reached": h(v)} for n, v in (("all", c["all"]), ("labelled gene did not carry F63", c["labelled gene did not carry F63"]), ("without a pQTL call", c["without a pQTL call"]))}; R["measures"][ms] = X; print("done", ms, flush=True)
    json.dump(R, open(OUT / "analysis.json", "w"), indent=1); g = lambda v: f"{v['est']:+.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"  # noqa: E731
    for ms, X in R["measures"].items():
        print("\n==", ms); row = lambda n, v: print(f"{n:48s}", (v["loci"], v["genes"], "A", g(v["A"]), "B", g(v["B"]), "O", g(v["O"]), v.get("word", "")) if v else "too few loci")  # noqa: E731
        for nm, c in X["cells"].items():
            for n in ("all", "labelled gene did not carry F63", "labelled gene carried F63"):
                row(f"{nm} | {n}", c[n])
        c = X["cells"]["all QTL"]
        for n, v in c.items():
            if n in ("type", "one publication left out"):
                [row(f"  {n} {u}", x) for u, x in v.items()]
            elif isinstance(v, dict) and "O" in v and n not in ("all", "labelled gene did not carry F63", "labelled gene carried F63"):
                row("  " + n, v)
        print(c["genes"]); print("level", c["level"]); print("B/A", c["B/A"]); print("coincidental", {u: g(v) for u, v in c["all"]["by coincidental share"].items()}, "O_wrong", g(c["all"]["O_wrong"]), "differ", c["all"]["labels differ"])
        for n, v in c["built-in reference"].items():
            print("ref |", n, v["loci"], v["genes"], {u: g(v[u]) for u in V}, v["O / O moved"])
        row("pooled", X["pooled with F63/F87, descriptive"]); print("earlier minus new", g(X["pooled with F63/F87, descriptive"]["O of F63/F87 minus O here"])); print(X["forecast against reached half-width"])


if __name__ == "__main__":
    main()
