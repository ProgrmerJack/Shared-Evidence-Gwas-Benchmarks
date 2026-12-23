"""v169_07 — separate recomputation of the main cells of v169_06 (nothing imported from the project): accuracy of M0 to M4 on call-built and little-shared labels over every GWAS locus with a call, the same where
only other genes carry a call, the steps between models and the contrast between the two labels. Writes results/v169_several_calls/accuracy_check.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v169_several_calls/accuracy_check.json. Inputs: as v169_06. Run: .venv/bin/python -P code/4_consequences/v169_several_calls/v169_07_accuracy_check.py
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3] / "results"; O, W = R / "v169_several_calls", R / "v168_why_differ"
old = pd.read_parquet(W / "old_loci.parquet").query("id26.notna()"); new = pd.read_parquet(R / "v164_new_loci/calls.parquet").query("call_any.notna()"); sev = pd.read_parquet(O / "loci.parquet")
rows = [dict(key=f"1|{r.id}", chrom=r.chromosome, pos=int(r.pos), gene=r.gene, call=r.call_any, called={r.call_any}) for d in (old, new) for r in d.itertuples()] + [dict(key=f"2|{r.id}", chrom=r.chromosome, pos=int(r.pos), gene=r.gene, call=r.callA, called=set(r.called)) for r in sev.itertuples()]
T = pd.DataFrame(rows); T["only_other"] = [g not in c for g, c in zip(T.gene, T.called)]
# blocks: connected components of loci linked by a labelled gene, a called gene or a gap below 1 Mb (breadth-first search)
adj = {}
for i, r in enumerate(T.itertuples()):
    for g in (r.gene, r.call):
        adj.setdefault(("g", g), []).append(i); adj.setdefault(i, []).append(("g", g))
t = T.reset_index().sort_values(["chrom", "pos"]); pr = None
for r in t.itertuples():
    if pr is not None and pr.chrom == r.chrom and r.pos - pr.pos < 1_000_000:
        adj[pr.index].append(r.index); adj[r.index].append(pr.index)
    pr = r
bl, c = {}, 0
for i in range(len(T)):
    if i not in bl:
        todo = [i]; bl[i] = c
        while todo:
            for y in adj[todo.pop()]:
                if y not in bl:
                    bl[y] = c; todo.append(y)
        c += 1
B = np.array([bl[i] for i in range(len(T))])
K = pd.concat([pd.read_parquet(p / "features26.parquet", columns=["id", "gene", "rank"]).assign(key=lambda d, n=n: f"{n}|" + d.id) for n, p in ((1, W), (2, O))], ignore_index=True)
def scores(ARM):  # noqa: E302
    return {"M0": [np.load(W / "scores25.npz")[ARM], np.load(O / "scores25.npz")[ARM]], "M4": [np.load(W / "scores26.npz")[ARM], np.load(O / "scores26.npz")[ARM]], **{m: [np.load(O / f"scores_ladder_{m}.npz")[ARM]] for m in ("M0s", "M1", "M2", "M3")}}
Z = scores("FULL")


def hits(z):
    x = np.concatenate(z, 1); y = np.zeros((2, 20, len(T)))
    for s in range(20):
        d = K.assign(v=[float(f"{a:.12g}") if np.isfinite(a) else -9. for a in x[s].astype(float)]); top = d.sort_values(["v", "rank"], ascending=[False, True], kind="stable").drop_duplicates("key").set_index("key").gene; pick = T.key.map(top).to_numpy(); y[0, s], y[1, s] = pick == T.call, pick == T.gene
    return y


H = {m: hits(z) for m, z in Z.items()}; Q0 = {m: hits(z) for m, z in scores("no_Q").items()}


def ci(x, k, n=5000):
    b = pd.factorize(B[k])[0]; w = (1 / T.gene[k].map(T.gene[k].value_counts())).to_numpy(); N = b.max() + 1; num = np.stack([np.bincount(b, w * r, N) for r in x[:, k]]); den = np.bincount(b, w, N); g = np.random.default_rng(11); d = np.empty(n)
    for j in range(n):
        i = g.integers(N, size=N); d[j] = num[g.integers(20, size=20)][:, i].sum() / 20 / den[i].sum()
    return [round(100 * float(num.sum() / 20 / den.sum()), 2), *[round(100 * float(q), 2) for q in np.percentile(d, [2.5, 97.5])]]


A = json.load(open(O / "accuracy.json")); N = {"M0s - M0": "software (M0s - M0)", "M1 - M0s": "training table (M1 - M0s)", "M2 - M0s": "part of the settings on the old table (M2 - M0s)", "M3 - M1": "settings on the new table (M3 - M1)", "M4 - M3": "new features (M4 - M3)", "M4 - M0": "all changes (M4 - M0)"}; out, bad, edge = {}, [], []
for st, k in (("every locus with a call", np.ones(len(T), bool)), ("only other genes carry a call", T.only_other.to_numpy())):
    for j, lab in enumerate(("call-built labels", "little-shared labels")):
        for m in Z:
            out[f"{st} | {lab} | {m}"] = (ci(H[m][j], k), A["models"]["top-1 accuracy"][st][m][lab])
        for q, nm in N.items():
            a, b = q.split(" - "); out[f"{st} | {lab} | {q}"] = (ci(H[a][j] - H[b][j], k), A["steps"]["top-1 accuracy"][st][nm][lab])
    for q, nm in N.items():
        a, b = q.split(" - "); out[f"{st} | call-built minus little-shared | {q}"] = (ci((H[a] - H[b])[0] - (H[a] - H[b])[1], k), A["steps"]["top-1 accuracy"][st][nm]["call-built minus little-shared"])
G = {m: H[m] - Q0[m] for m in H}; RB = A["robustness"]; V = {"O": lambda x: x[0] - x[1], "A": lambda x: x[0], "B": lambda x: x[1]}; ev = np.ones(len(T), bool); d = G["M1"] - G["M0s"]; low = lambda x, n: ~T.gene.isin(pd.Series(x.mean(0)).groupby(T.gene).mean().round(9).sort_values(kind="stable").index[:n]).to_numpy()  # noqa: E731
for nm, x, k in (("training table (M1 - M0s)", d, ev), *((f"without the {n} genes most in favour", d, low(V["O"](d), n)) for n in (5, 10))):
    for v, fn in V.items():
        out[f"robustness | {nm} | {v} - "] = (ci(fn(x), k), RB["top-1 accuracy"][nm][v])
c = H["M4"] - H["M0"]
for n in (5, 10, 20):
    out[f"robustness | contrast without {n} genes |  - "] = (ci(c[0] - c[1], low(c[0] - c[1], n)), RB["whole release, accuracy on the two kinds of label"][f"without the {n} genes most in favour of the contrast"]["contrast"])
for n, (e, f) in out.items():
    step = " - " in n.split(" | ")[2]
    flip = step and ((e[1] > 0) != (f[1] > 0) or (e[2] < 0) != (f[2] < 0)); near0 = all(min(abs(x[1]), abs(x[2])) < 0.15 for x in (e, f))  # an interval end at zero is set by the random seed: reported, not to be quoted as decided
    if abs(e[0] - f[0]) > 0.02 or max(abs(e[i] - f[i]) for i in (1, 2)) > 0.5 or (flip and not near0):
        bad.append([n, e, f])
    elif flip:
        edge.append([n, e, f])
json.dump({"result": "VERIFIED" if not bad else "DIFFERENCES", "differences": bad, "interval end at zero, side depends on the seed": edge, "recomputed": {n: e for n, (e, _) in out.items()}}, open(O / "accuracy_check.json", "w"), indent=1); print("VERIFIED" if not bad else "DIFFERENCES", bad, len(out), "cells; end at zero:", edge); [print(n, e, f) for n, (e, f) in out.items() if " - " in n]
