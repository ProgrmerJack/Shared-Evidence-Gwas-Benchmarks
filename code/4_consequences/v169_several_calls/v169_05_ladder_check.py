"""v169_05 — separate recomputation of the main cells of v169_04 (nothing imported from the project): O of M0, M1, M3, M4 and the steps M0s - M0, M1 - M0s, M3 - M1, M4 - M3 over every GWAS locus with a call, both
measures. Writes results/v169_several_calls/ladder_check.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v169_several_calls/ladder_check.json. Inputs: as v169_04. Run: .venv/bin/python -P code/4_consequences/v169_several_calls/v169_05_ladder_check.py
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3] / "results"; O, W = R / "v169_several_calls", R / "v168_why_differ"
a, b = (pd.read_parquet(p / "features26.parquet", columns=["id", "gene", "rank"]) for p in (W, O)); K = pd.concat([a, b], ignore_index=True); K["L"] = np.r_[np.zeros(len(a), int), np.ones(len(b), int)]; K["id"] = K.L.astype(str) + "|" + K.id
o = pd.read_parquet(W / "old_loci.parquet"); o = o[o.id26.notna()].assign(c=lambda d: d.call_any, L=0); n = pd.read_parquet(R / "v164_new_loci/calls.parquet"); n = n[n.call_any.notna()].assign(c=lambda d: d.call_any, L=0); s = pd.read_parquet(O / "loci.parquet").assign(c=lambda d: d.callA, L=1); T = pd.concat([x[["id", "chromosome", "pos", "gene", "c", "L"]] for x in (o, n, s)], ignore_index=True); T["id"] = T.L.astype(str) + "|" + T.id
par = {}
def f(x):  # noqa: E302
    par.setdefault(x, x)
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
q = T.assign(p=T.pos.astype(int)).sort_values(["chromosome", "p"]); last = None
for r in q.itertuples():
    par[f("G" + r.gene)] = f("L" + r.id); par[f("G" + r.c)] = f("L" + r.id)
    if last is not None and last.chromosome == r.chromosome and r.p - last.p < 1_000_000:
        par[f("L" + last.id)] = f("L" + r.id)
    last = r
bl = pd.factorize(np.array([f("L" + i) for i in T.id]))[0]; w = (1 / T.groupby("gene").gene.transform("size")).to_numpy(); ix = pd.MultiIndex.from_frame(K[["id", "gene"]]); ic, il = (ix.get_indexer(pd.MultiIndex.from_arrays([T.id, y])) for y in (T.c, T.gene))
S = {"M0": [np.load(W / "scores25.npz"), np.load(O / "scores25.npz")], "M4": [np.load(W / "scores26.npz"), np.load(O / "scores26.npz")], **{m: [np.load(O / f"scores_ladder_{m}.npz")] for m in ("M0s", "M1", "M3")}}; D = {}
for m, z in S.items():
    G = {}
    for arm in ("FULL", "no_Q"):
        x = np.concatenate([y[arm] for y in z], 1); r = []
        for v in x:
            d = pd.DataFrame({"id": K.id, "s": np.where(np.isfinite(v), np.round(v.astype(float), 12), -9), "d": K["rank"]}).sort_values(["id", "s", "d"], ascending=[True, False, True], kind="stable"); d["r"] = d.groupby("id", sort=False).cumcount() + 1; r.append((1 / d.r).sort_index().to_numpy())
        G[arm] = np.stack(r)
    for t, ms in ((True, "top-1 accuracy"), (False, "reciprocal rank x 100")):
        h = lambda y, i: np.where(i >= 0, (y[:, i] == 1).astype(float) if t else y[:, i], 0)  # noqa: E731,B023
        D[ms, m] = 100 * ((h(G["FULL"], ic) - h(G["no_Q"], ic)) - (h(G["FULL"], il) - h(G["no_Q"], il)))
def ci(x, k=5000):  # noqa: E302
    nb = bl.max() + 1; M = np.stack([np.bincount(bl, w * r, nb) for r in x]); B = np.bincount(bl, w, nb); g = np.random.default_rng(5); d = []
    for _ in range(k):
        i = g.integers(nb, size=nb); d.append(M[g.integers(20, size=20)][:, i].sum() / 20 / B[i].sum())
    return [round(float((x * w).sum() / w.sum() / 20), 2), *[round(float(v), 2) for v in np.percentile(d, [2.5, 97.5])]]
A = json.load(open(O / "ladder.json")); out, bad = {}, []
for ms in ("top-1 accuracy", "reciprocal rank x 100"):
    for nm, x in (("M0", D[ms, "M0"]), ("M0s", D[ms, "M0s"]), ("M1", D[ms, "M1"]), ("M3", D[ms, "M3"]), ("M4", D[ms, "M4"]), ("software (M0s - M0)", D[ms, "M0s"] - D[ms, "M0"]), ("training table (M1 - M0s)", D[ms, "M1"] - D[ms, "M0s"]), ("settings on the new table (M3 - M1)", D[ms, "M3"] - D[ms, "M1"]), ("new features (M4 - M3)", D[ms, "M4"] - D[ms, "M3"])):
        e, t = ci(x), A[ms]["every locus with a call"][nm]["O"]; out[f"{ms} | {nm}"] = e
        if abs(e[0] - t[0]) > 0.02 or max(abs(e[i] - t[i]) for i in (1, 2)) > 0.4 or (e[1] > 0) != (t[1] > 0) or (e[2] < 0) != (t[2] < 0):
            bad.append([ms, nm, e, t])
json.dump({"result": "VERIFIED" if not bad else "DIFFERENCES", "differences": bad, "recomputed": out}, open(O / "ladder_check.json", "w"), indent=1); print("VERIFIED" if not bad else "DIFFERENCES", bad); [print(k, v) for k, v in out.items()]
