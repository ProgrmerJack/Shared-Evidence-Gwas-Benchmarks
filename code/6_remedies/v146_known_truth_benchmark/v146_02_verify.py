"""v146_02 — separate code for the primary of Amendment 54 (pandas group operations instead of index arithmetic; own cS2G scoring, units, blocks, Spearman and bootstrap). Writes verify.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v146_known_truth_benchmark/ (F70); amendments named in its code: Amendment 54.
  Inputs from earlier results (paths written in this file or its imports): v122_second_method.
  Run: .venv/bin/python code/6_remedies/v146_known_truth_benchmark/v146_02_verify.py  (logged runtime 35 s, logs/v146/v146_02.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/35_v146/v146_02_verify.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v146_known_truth_benchmark"; sys.path[:0] = [str(R / "code/2_evidence_sharing/v122_second_method")]
from v122_lib import K, W  # noqa: E402  (strategy names and published weights only)

X = pd.read_parquet(O / "cand.parquet"); X["S"] = X.set.where(~X.set.str.startswith("B_"), "B"); X["i"] = np.arange(len(X)); z = np.load(O / "l2g.npz"); arms = list(z["arms"]); has = z["has"]


def pick(score):
    d = X[["key", "rank", "gene", "label"]].assign(s=score); d = d[np.isfinite(d.s)]; d = d.sort_values(["key", "s", "rank"], ascending=[True, False, True]).drop_duplicates("key"); return d.set_index("key")


near = X[X["rank"] == 0].set_index("key")
loc = X.drop_duplicates("key").set_index("key")[["S", "set", "label", "chrom", "pos"]]; loc["unit"] = np.where(loc.S == "B", loc.set + "|" + loc.label, loc.label); loc["w"] = 1 / loc.groupby(["S", "unit"]).unit.transform("size")


def credit(p, fill=None):
    g = p.gene.reindex(loc.index)
    if fill is not None:
        g = g.fillna(fill.gene.reindex(loc.index))
    return (g == loc.label).astype(float)


G = {}
for f, a in {"L2G eQTL": "noE", "L2G sQTL": "noS", "L2G eQTL+sQTL": "noES", "L2G position": "noPOS", "L2G variant effect": "noVEP"}.items():
    g = []
    for j in range(len(z["seeds"])):
        full = pick(np.where(has, z["scores"][arms.index("BASE"), j], np.nan)); red = pick(np.where(has, z["scores"][arms.index(a), j], np.nan)); ok = full.gene.reindex(loc.index).notna()
        g.append((credit(full) - credit(red)).where(ok))
    G[f] = pd.concat(g, axis=1).mean(1)
base = np.array(W, float)
cand = X[["studyLocusId", "gene"]].drop_duplicates()  # candidates are applied AFTER normalisation over all genes of a SNP
allk = pd.read_parquet(O / "links.parquet").dropna(subset=["gene"])
def cs(wt):  # noqa: E302
    v = allk[list(K)].to_numpy() @ wt; tot = pd.Series(v).groupby([allk.vid.to_numpy(), allk.snp.to_numpy()]).transform("sum").to_numpy(); s = allk.pip.to_numpy() * np.round(v / np.maximum(tot, 1), 3)
    t = pd.DataFrame({"studyLocusId": allk.studyLocusId.to_numpy(), "gene": allk.gene.to_numpy(), "s": s}).merge(cand, on=["studyLocusId", "gene"]).groupby(["studyLocusId", "gene"]).s.sum()
    sc = t.reindex(pd.MultiIndex.from_arrays([X.studyLocusId, X.gene])).to_numpy(); sc = np.where(sc > 1e-12, sc, np.nan); return credit(pick(sc), near)
full = cs(base)
for i, k in enumerate(K):
    w = base.copy(); w[i] = 0; G[f"cS2G {k}"] = full - cs(w)
G = pd.DataFrame(G); out = {}
for s in ("A1", "A2", "B", "C"):
    m = loc.S == s; out[s] = {f: 100 * float((G.loc[m, f] * loc.w[m]).sum() / loc.w[m][G.loc[m, f].notna()].sum()) for f in G}
rho = lambda a, b: float(pd.Series(a).rank().corr(pd.Series(b).rank()))  # noqa: E731
fam = list(G); e = {s: [out[s][f] for f in fam] for s in out}; o = {"gains": out, "rho A1 C": rho(e["A1"], e["C"]), "rho B C": rho(e["B"], e["C"]), "rho A2 C": rho(e["A2"], e["C"])}; o["D"] = o["rho A1 C"] - o["rho B C"]
# own bootstrap, 500 draws, blocks = 1 Mb chains within set
loc = loc.sort_values(["S", "chrom", "pos"]); loc["blk"] = ((loc.S != loc.S.shift()) | (loc.chrom != loc.chrom.shift()) | (loc.pos - loc.pos.shift() >= 1_000_000)).cumsum(); rs = np.random.RandomState(7); D = []
for _ in range(500):
    gm = {}
    for s in ("A1", "B", "C"):
        l = loc[loc.S == s]; u = l.blk.unique(); c = pd.Series(rs.multinomial(len(u), np.ones(len(u)) / len(u)), index=u); ww = l.w * l.blk.map(c); g = G.loc[l.index]; gm[s] = [float((g[f] * ww).sum() / ww[g[f].notna()].sum()) for f in fam]
    D.append(rho(gm["A1"], gm["C"]) - rho(gm["B"], gm["C"]))
o["D ci (500 draws)"] = [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))]; a = json.load(open(O / "analysis.json")); P = a["PRIMARY D = rho(A1,C) - rho(B,C)"]
o["equal gains"] = all(abs(out[s][f] - a["gains"][s][f]) < 0.05 for s in out for f in fam); o["D equal"] = abs(o["D"] - P["est"]) < 1e-6; o["ci close"] = max(abs(x - y) for x, y in zip(o["D ci (500 draws)"], P["ci"])) < 0.15; o["all_match"] = bool(o["equal gains"] and o["D equal"] and o["ci close"])
json.dump(o, open(O / "verify.json", "w"), indent=1); print(json.dumps({k: v for k, v in o.items() if k != "gains"}, indent=1))
