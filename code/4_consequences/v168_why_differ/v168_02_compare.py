"""v168_02 — the grid and the composition rows described in v168_01 (design fixed there). Writes results/v168_why_differ/analysis.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v168_why_differ/.
  Inputs: results/v168_why_differ/{old_loci,features26}.parquet, scores25.npz, scores26.npz; results/v139_gwas_same_loci; results/v163_gwas_rank; results/v164_new_loci/calls.parquet.
  Run: code/4_consequences/v168_why_differ/run_build.sh analysis
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v168_why_differ"; sys.path[:0] = [str(REPO / "code" / d) for d in ("4_consequences/v163_gwas_rank", "4_consequences/v139_gwas_same_loci", "1_core/v100_v104_corrected_pipeline")]
import v139_02_analysis as M  # noqa: E402
import v163_01_rank as V63  # noqa: E402

F = pd.read_parquet(OUT / "features26.parquet", columns=["id", "gene", "rank", "set"]); OLD = pd.read_parquet(OUT / "old_loci.parquet"); NEW = pd.read_parquet(REPO / "results/v164_new_loci/calls.parquet"); NEW = NEW[NEW.call_any.notna()].reset_index(drop=True)
code, ids = pd.factorize(F.id); dist = F["rank"].to_numpy(); IX = pd.Series(np.arange(len(F)), index=pd.MultiIndex.from_frame(F[["id", "gene"]])); MEAS = ("top-1 accuracy", "reciprocal rank x 100")


def recip(s):
    """1/rank within a locus, ties (12 significant digits) by distance, as v163_01."""
    q = np.array([float(f"{v:.12g}") if np.isfinite(v) else -np.inf for v in s.astype(float)]); o = np.lexsort((dist, -q, code)); c = code[o]; st = np.r_[True, c[1:] != c[:-1]]; p = np.arange(len(o)); r = np.empty(len(o)); r[o] = p - np.maximum.accumulate(np.where(st, p, 0)) + 1; return 1 / r


CR = {}
for mod in ("25", "26"):
    z = np.load(OUT / f"scores{mod}.npz")
    for a in z.files:
        r = np.stack([recip(s) for s in z[a]]); CR[mod, a, MEAS[1]] = r.astype(np.float32); CR[mod, a, MEAS[0]] = (r == 1).astype(np.float32)


def gain(mod, ms, L, y):
    r = IX.reindex(pd.MultiIndex.from_arrays([L.id, y])).fillna(-1).astype(int).to_numpy(); t = lambda a: np.where(r >= 0, CR[mod, a, ms][:, r], 0)  # noqa: E731
    return t("FULL") - t("no_Q")


def est(A, B, L, k, nb=4000):
    if k.sum() < 8:
        return None
    o, _, n = M.interval({"A": A, "B": B, "O": A - B}, k, L.gene.to_numpy(), L.block.to_numpy(), nb); return {v: [round(o[v]["est"], 2), *[round(x, 2) for x in o[v]["ci"]]] for v in "ABO"} | {"loci": n["loci"], "genes": n["genes"]}


def once(L, k):
    g = L.gene.where(k); return np.where(k, 1 / g.map(g.value_counts()), 0.0)


R = {"grid": {}, "original": {}, "composition": {}, "inside": {}}
for ms, f in ((MEAS[0], "v139_gwas_same_loci/analysis.json"), (MEAS[1], "v163_gwas_rank/analysis.json")):
    d = json.load(open(REPO / "results" / f))["cells"]["L2G, all QTL"]; d = d.get("registered", d.get("all")); R["original"][ms] = {"O": [round(d["O"]["est"], 2), *[round(x, 2) for x in d["O"]["ci"]]], "loci": d["loci"], "genes": d["genes"]}
OLD["call25"], NEW["call26"] = OLD.call_any, NEW.call_any; on = OLD.id26.notna().to_numpy(); G = {}
for ms in MEAS:
    for nm, L, mod, c, k in (("earlier loci, L2G 25.12, calls 25.12", OLD, "25", "call25", on), ("earlier loci, L2G 26.12, calls 25.12", OLD, "26", "call25", on), ("earlier loci, L2G 25.12, calls 26.12", OLD, "25", "call26", on & OLD.call26.notna().to_numpy()), ("earlier loci, L2G 26.12, calls 26.12", OLD, "26", "call26", on & OLD.call26.notna().to_numpy()),
                             ("earlier loci with one call in both, L2G 25.12, calls 25.12", OLD, "25", "call25", on & OLD.call26.notna().to_numpy()), ("earlier loci that name several genes in 26.12, L2G 26.12, calls 25.12", OLD, "26", "call25", on & (OLD.n26 > 1).to_numpy()),
                             ("new loci, L2G 25.12, calls 26.12", NEW, "25", "call26", np.ones(len(NEW), bool)), ("new loci, L2G 26.12, calls 26.12", NEW, "26", "call26", np.ones(len(NEW), bool))):
        A, B = gain(mod, ms, L, L[c].fillna("").to_numpy(str)), gain(mod, ms, L, L.gene.to_numpy(str)); G[ms, nm] = (A, B, L, k, L[c].fillna("").to_numpy(str)); R["grid"][f"{ms} | {nm}"] = est(A, B, L, k, 10000) | {"call and label differ, % of loci": round(100 * float((L[c][k] != L.gene[k]).mean()), 1)}
both = set(OLD.gene) & set(NEW.gene)
for (ms, nm), (A, B, L, k, q) in G.items():
    if "calls 26.12" not in nm and "L2G 26.12, calls 25.12" not in nm and "L2G 25.12, calls 25.12" not in nm:
        continue
    s, y, nn, t = L.susie.to_numpy(bool), L.gene.to_numpy(str), L.nearest.to_numpy(str), L.type.to_numpy(str); f = lambda m: est(A, B, L, k & m)  # noqa: E731,B023
    R["composition"][f"{ms} | {nm}"] = {"fine-mapped, % of loci": round(100 * float(s[k].mean()), 1), "fine-mapped": f(s), "not fine-mapped": f(~s), "call and label differ": f(q != y), "nearest gene right": f(nn == y), "nearest gene wrong": f(nn != y), "without CRISPRi labels": f(t != "crispri"), "burden labels": f(t == "burden"), "genes in both sets": f(np.isin(y, list(both))), "genes in one set only": f(~np.isin(y, list(both)))}
    w = once(L, pd.Series(k)); o = 100 * (A - B).mean(0); b = pd.DataFrame({"b": L.block, "n": w * o, "w": w}).groupby("b").sum(); tot, tw = b.n.sum(), b.w.sum(); lo = ((tot - b.n) / (tw - b.w))[b.w > 0]; i, j = lo.idxmin(), lo.idxmax(); nmz = lambda v: {"labelled": sorted(set(L.gene[(L.block == v) & k])), "called": sorted(set(q[(L.block == v).to_numpy() & k]))[:6], "loci": int(((L.block == v) & k).sum())}  # noqa: E731,B023
    R["inside"][f"{ms} | {nm}"] = {"O": round(tot / tw, 2), "O without the block that raises it most": round(lo[i], 2), "that block": nmz(i), "O without the block that lowers it most": round(lo[j], 2), "this block": nmz(j), "blocks that move O by more than 0.5": int(((tot / tw - lo).abs() > 0.5).sum()), "effective number of blocks (weights)": round(float(b.w.sum() ** 2 / (b.w ** 2).sum()), 1)}
# one set reweighted to the composition of the other: strata fine-mapped x call and label differ
for ms in MEAS:
    a, b = (G[ms, n] for n in ("earlier loci, L2G 26.12, calls 26.12", "new loci, L2G 26.12, calls 26.12")); S = []
    for A, B, L, k, q in (a, b):
        w = once(L, pd.Series(k)); o = 100 * (A - B).mean(0); st = L.susie.astype(int).to_numpy() * 2 + (q != L.gene.to_numpy(str)); S.append({u: (float(w[(st == u) & k].sum() / w[k].sum()), float((w * o)[(st == u) & k].sum() / max(w[(st == u) & k].sum(), 1e-9))) for u in range(4)})
    R["grid"][f"{ms} | strata (share, O): not fine-mapped agree, not fine-mapped differ, fine-mapped agree, fine-mapped differ"] = {"earlier": [[round(x, 3) for x in S[0][u]] for u in range(4)], "new": [[round(x, 3) for x in S[1][u]] for u in range(4)]}
    R["grid"][f"{ms} | O of the earlier loci at the composition of the new"] = round(sum(S[1][u][0] * S[0][u][1] for u in range(4)), 2); R["grid"][f"{ms} | O of the new loci at the composition of the earlier"] = round(sum(S[0][u][0] * S[1][u][1] for u in range(4)), 2)
json.dump(R, open(OUT / "analysis.json", "w"), indent=1)
for k, v in R.items():
    print("\n##", k)
    for a, b in v.items():
        print(" ", a, "\n     ", b if k != "composition" else "\n      ".join(f"{x}: {y}" for x, y in b.items()))
