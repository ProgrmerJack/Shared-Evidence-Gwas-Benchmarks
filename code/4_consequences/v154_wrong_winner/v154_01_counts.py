"""v154_01 — label-free counts and the decidability line, written before any accuracy is compared between methods or judges.
Per set and fixed pair: signals, genes, blocks; signals where the two picks differ (any seed); where they differ AND the GTEx call is not the encoding gene (only these can move the difference of differences).
Half-widths: random-sign null with the gene-weighted block bootstrap of the analysis (v136_05.Boot): +1 or -1 at random on the signals that can move a quantity, 0 elsewhere, 200 draws; magnitude 1
(a row of the difference of differences can move by up to 2, so the half-width with magnitude 2 is twice this).
Expected effects from stored results only (v136 analysis.json, first set; seen before, so the forecast is not blind): at wrong calls a method gains (names the called gene - names the encoding gene) on the call-built label
relative to the truth; the difference of differences of a pair is the share of wrong calls times the difference of these gaps. Stored gaps: cS2G with GTEx 43.0 - 31.2; FLAMES without MAGMA 37.7 - 25.8;
L2G: range between the cell 'L2G, eQTL features from GTEx only' (GTEx calls, other arm) and 'L2G, eQTL' (same arm, calls of all eQTL sources); nearest gene: called gene is the nearest at 42.0% of wrong calls,
nearest is the encoding gene at wrong calls = 20.0% x (1 - 0.352) / 0.379. Expected truth differences: accuracies by the encoding gene at all loci with a call (stored, 2,479 signals; L2G from the 'L2G, eQTL' cell).
Writes results/v154_wrong_winner/counts.json.
Run: RUN_LOG_DIR=logs/v154 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v154_01_counts .venv/bin/python code/4_consequences/v154_wrong_winner/v154_01_counts.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v154_lib as W  # noqa: E402

A = W.A; NDRAW = 200; SEED = 20261540


def stored():
    a = json.load(open(W.V.S1 / "analysis.json")); c = a["cells"]; s = "new genes, all signals"; e = a["errors"][s]["gtex"]
    gap = lambda k: c[k][s]["wrong"]["names the wrong gene, with E"]["est"] - c[k][s]["wrong"]["names the true gene, with E"]["est"]  # noqa: E731
    acc = lambda k: c[k][s]["all loci with a call"]["accuracy with E"]["est"]  # noqa: E731
    w = e["wrong, % of single calls"]["est"] / 100; nr_w = e["wrong where the nearest gene is the true one"]["est"] / 100 * (1 - e["nearest gene wrong at the same loci"]["est"] / 100) / w
    G = {"cS2G": [gap("cS2G, GTEx")] * 2, "FLAMES": [gap("FLAMES without MAGMA (not the published method), GTEx")] * 2, "L2G": sorted([gap("L2G, eQTL features from GTEx only"), gap("L2G, eQTL")]), "nearest": [e["called gene is the nearest, % of wrong calls"]["est"] - 100 * nr_w] * 2}
    T = {"cS2G": acc("cS2G, GTEx"), "FLAMES": acc("FLAMES without MAGMA (not the published method), GTEx"), "L2G": acc("L2G, eQTL"), "nearest": c["cS2G, GTEx"][s]["all loci with a call"]["nearest gene body"]["est"]}
    return w, G, T


def half(B, k, g):
    h = []
    for _ in range(NDRAW):
        x = np.where(k, g.choice([-1.0, 1.0], len(k)), 0.0); q = A.ci(B.m(x)); h.append((q["ci95"][1] - q["ci95"][0]) / 2)
    return float(np.mean(h))


def main():
    w, G, T = stored(); g = np.random.default_rng(SEED); res = {"stored inputs (first set)": {"share of wrong single GTEx calls": w, "gap at wrong calls (names called - names encoding), points": G, "accuracy by the encoding gene at loci with a call": T}, "sets": {}}
    for which in (0, 1):
        D, M = W.load(which); nm = W.SETS[which]; res["sets"][nm] = {"single GTEx calls": len(D), "wrong": int((D.called != D.truth).sum())}
        for p in W.PAIRS:
            if not W.available(M, p):
                res["sets"][nm][" vs ".join(p)] = "not available (no FLAMES picks in this set)"; continue
            r = W.rows_for(D, p); Q = D[r].reset_index(drop=True); B = A.Boot(Q); p1, p2 = M[p[0]][0][r], M[p[1]][0][r]; dif = (p1 != p2).any(1); wr = (Q.called != Q.truth).to_numpy()
            o = {"signals": len(Q), "genes": int(Q.gene.nunique()), "blocks": int(Q.block.nunique()), "picks differ (any seed)": int(dif.sum()), "picks differ, mean over seeds, %": round(100 * float((p1 != p2).mean()), 2), "picks differ AND call is not the encoding gene": int((dif & wr).sum())}
            o["half-width of a difference, random-sign magnitude 1"] = half(B, dif, g); o["half-width of the difference of differences, random-sign magnitude 1"] = h = half(B, dif & wr, g)
            ex = [w * (G[p[0]][i] - G[p[1]][j]) for i in (0, 1) for j in (0, 1)]; o["expected difference of differences (stored, first set), range"] = [min(ex), max(ex)]; o["expected truth difference (stored proxy)"] = T[p[0]] - T[p[1]]
            o["ratio |expected DiD| / half-width (magnitude 1), range"] = [min(abs(x) for x in ex) / h if min(ex) * max(ex) > 0 else 0.0, max(abs(x) for x in ex) / h]
            et = o["expected truth difference (stored proxy)"]; o["flip possible by the stored numbers (DiD opposite in sign to the truth difference and larger)"] = bool(any(x * et < 0 and abs(x) > abs(et) for x in ex)); res["sets"][nm][" vs ".join(p)] = o; print(nm, p, json.dumps(o), flush=True)
    W.OUT.mkdir(exist_ok=True); json.dump(res, open(W.OUT / "counts.json", "w"), indent=1); print("written")


if __name__ == "__main__":
    main()
