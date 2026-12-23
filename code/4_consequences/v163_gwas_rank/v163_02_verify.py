"""v163_02 — separate recomputation of v163_01 from the stored scores, without importing the analysis code or v139: own ranking (pandas), own gene weights, own block bootstrap.
Compared: loci, genes, A, B and O of every cell (tolerance 0.01 points), both interval ends of O (tolerance 0.25 points, different draws), O without the five most favourable genes and at loci
without a pQTL call, and whether the interval is above zero. Writes results/v163_gwas_rank/verify.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v163_gwas_rank/.
  Inputs: results/v139_gwas_same_loci/{loci,cand}.parquet; results/v129_true_value/scores.npz; results/v163_gwas_rank/{analysis.json,cs2g_scores.npz}.
  Run: code/4_consequences/v163_gwas_rank/run_build.sh verify (memory cap 5 GB).
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3] / "results"; O = R / "v163_gwas_rank"
L = pd.read_parquet(R / "v139_gwas_same_loci/loci.parquet").set_index("id"); K = pd.read_parquet(R / "v139_gwas_same_loci/cand.parquet")
CELLS = {"L2G, all QTL": ("any", "no_Q"), "cS2G, GTEx": ("gtex", None), "L2G, eQTL": ("eqtl", "no_E"), "L2G, eQTL, GTEx call": ("gtex", "no_E"), "L2G, eQTL, other-cohort call": ("eother", "no_E"), "L2G, sQTL": ("sqtl", "no_S"), "L2G, pQTL": ("pqtl", "no_P")}
z = np.load(R / "v129_true_value/scores.npz"); arms = [str(a) for a in z["arms"]]; key = pd.MultiIndex.from_arrays([z["sl"][z["code"]], z["gene"]]); want = pd.MultiIndex.from_frame(K[["id", "gene"]]); pos = key.get_indexer(want); SC = z["scores"]


def recip(score):
    d = pd.DataFrame({"id": K.id.to_numpy(), "s": score, "near": K["rank"].to_numpy()}); d["s"] = d.s.where(np.isfinite(d.s), -1e300); d = d.sort_values(["id", "s", "near"], ascending=[True, False, True], kind="stable"); d["r"] = d.groupby("id").cumcount() + 1; return (1 / d.r).sort_index().to_numpy()


def l2g(arm, j):
    v = np.full(len(K), -np.inf); v[pos >= 0] = SC[arms.index(arm), j][pos[pos >= 0]]; return recip(v)


FULL = [l2g("FULL", j) for j in range(SC.shape[1])]; c = np.load(O / "cs2g_scores.npz"); stored = json.load(open(O / "analysis.json"))["cells"]; out, bad = {}, []
for nm, (src, arm) in CELLS.items():
    q = L[L[f"call_{src}"].notna()]; pairs = [(f, l2g(arm, j)) for j, f in enumerate(FULL)] if arm else [(recip(c["FULL"]), recip(c["noGTEX"]))]
    ic, il = want.get_indexer(pd.MultiIndex.from_arrays([q.index, q[f"call_{src}"]])), want.get_indexer(pd.MultiIndex.from_arrays([q.index, q.gene])); take = lambda v, i: np.where(i >= 0, v[i], 0.0)  # noqa: E731
    A = 100 * np.stack([take(f, ic) - take(n, ic) for f, n in pairs]); B = 100 * np.stack([take(f, il) - take(n, il) for f, n in pairs])

    def est(mask, seed=7):
        g = q.gene[mask]; w = (1 / g.groupby(g).transform("size")).to_numpy(); a, b = A[:, mask], B[:, mask]; o = a - b; rng = np.random.default_rng(seed); bl = pd.factorize(q.block[mask])[0]; n = bl.max() + 1; S = np.stack([np.bincount(bl, w * x, minlength=n) for x in o]); W = np.bincount(bl, w, minlength=n); dr = []
        for _ in range(6000):
            i = rng.integers(n, size=n); s = rng.integers(len(S), size=len(S)); dr.append(S[s][:, i].sum() / len(S) / W[i].sum())
        return {"loci": int(mask.sum()), "genes": int(g.nunique()), "A": float((a * w).sum() / w.sum() / len(a)), "B": float((b * w).sum() / w.sum() / len(b)), "O": float((o * w).sum() / w.sum() / len(o)), "ci": [float(v) for v in np.percentile(dr, [2.5, 97.5])]}
    m = np.ones(len(q), bool); gm = pd.Series((A - B).mean(0)).groupby(q.gene.to_numpy()).mean().sort_values(ascending=False); r = {"all": est(m), "without the 5 genes that favour it most": est(~q.gene.isin(gm.index[:5]).to_numpy())}
    if (q.n_pqtl == 0).sum() > 4:
        r["loci without a pQTL call"] = est((q.n_pqtl == 0).to_numpy())
    for k, v in r.items():
        s = stored[nm][k]
        for f in ("loci", "genes"):
            if v[f] != s[f]:
                bad.append(f"{nm} | {k} | {f}: {v[f]} against {s[f]}")
        for f in ("A", "B", "O"):
            if abs(v[f] - s[f]["est"]) > 0.01:
                bad.append(f"{nm} | {k} | {f}: {v[f]:.3f} against {s[f]['est']:.3f}")
        for i in (0, 1):
            if abs(v["ci"][i] - s["O"]["ci"][i]) > 0.25 or (i == 0 and (v["ci"][0] > 0) != (s["O"]["ci"][0] > 0)):
                bad.append(f"{nm} | {k} | interval end {i}: {v['ci'][i]:.3f} against {s['O']['ci'][i]:.3f}")
    out[nm] = r
json.dump({"result": "VERIFIED" if not bad else "DIFFERENCES", "differences": bad, "recomputed": out}, open(O / "verify.json", "w"), indent=1); print("VERIFIED" if not bad else "DIFFERENCES", *bad, sep="\n")
for k, v in out.items():
    print(k, {a: round(v["all"][a], 2) for a in "ABO"}, np.round(v["all"]["ci"], 2).tolist())
