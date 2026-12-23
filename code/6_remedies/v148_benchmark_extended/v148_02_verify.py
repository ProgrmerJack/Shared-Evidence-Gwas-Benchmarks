"""v148_02 — separate code for the primary of Amendment 56 (pandas group operations; own cS2G scoring, units, blocks, Spearman, bootstrap; nothing imported from v146_01 or v148_01). Writes verify.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v148_benchmark_extended/ (F72); amendments named in its code: Amendment 56, Amendment 54.
  Inputs from earlier results (paths written in this file or its imports): v122_second_method.
  Run: .venv/bin/python code/6_remedies/v148_benchmark_extended/v148_02_verify.py  (logged runtime 3 min, logs/v148/v148_02.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/36_v148/v148_02_verify.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v148_benchmark_extended"; sys.path[:0] = [str(R / "code/2_evidence_sharing/v122_second_method")]
from v122_lib import K, W  # noqa: E402  (names and published weights only)
X = pd.read_parquet(O / "cand.parquet"); X["S"] = X.set.where(~X.set.str.startswith("B_"), "B"); z = np.load(O / "l2g.npz"); arms = list(z["arms"]); has = z["has"]
loc = X.drop_duplicates("key").set_index("key")[["S", "set", "label", "chrom", "pos"]]; loc["unit"] = np.where(loc.S == "B", loc.set + "|" + loc.label, loc.label); loc["w"] = 1 / loc.groupby(["S", "unit"]).unit.transform("size"); near = X[X["rank"] == 0].set_index("key")


def pick(sc):
    d = X[["key", "rank", "gene"]].assign(s=sc); d = d[np.isfinite(d.s)].sort_values(["key", "s", "rank"], ascending=[True, False, True]).drop_duplicates("key"); return d.set_index("key").gene


def credit(g):
    return (g.reindex(loc.index) == loc.label).astype(float).where(g.reindex(loc.index).notna())


G = {}
names = {"noE": "eQTL", "noS": "sQTL", "noES": "eQTL+sQTL", "noPOS": "position", "noVEP": "variant effect", "noDSENT": "distance to lead", "noDMEAN": "distance, credible-set mean", "noDTSS": "distance to TSS", "noDFOOT": "distance to gene body", "noDNEIGH": "distance relative to neighbours", "noDENS": "gene density", "noCONF": "credible-set confidence", "noVEPMAX": "variant effect maximum", "noVEPMEAN": "variant effect mean", "noEH4": "eQTL h4", "noECLPP": "eQTL CLPP", "noSH4": "sQTL h4", "noSCLPP": "sQTL CLPP"}
for a, n in names.items():
    G[f"L2G {n}"] = pd.concat([credit(pick(np.where(has, z["scores"][arms.index("BASE"), j], np.nan))) - credit(pick(np.where(has, z["scores"][arms.index(a), j], np.nan))) for j in range(3)], axis=1).mean(1)
lk = pd.read_parquet(O / "links.parquet").dropna(subset=["gene"]); cand = X[["studyLocusId", "gene"]].drop_duplicates(); base = np.array(W, float)
def cs(wt):  # noqa: E302
    v = lk[list(K)].to_numpy() @ wt; tot = pd.Series(v).groupby([lk.vid.to_numpy(), lk.snp.to_numpy()]).transform("sum").to_numpy(); s = lk.pip.to_numpy() * np.round(v / np.maximum(tot, 1), 3)
    t = pd.DataFrame({"studyLocusId": lk.studyLocusId.to_numpy(), "gene": lk.gene.to_numpy(), "s": s}).merge(cand, on=["studyLocusId", "gene"]).groupby(["studyLocusId", "gene"]).s.sum(); sc = t.reindex(pd.MultiIndex.from_arrays([X.studyLocusId, X.gene])).to_numpy()
    g = pick(np.where(sc > 1e-12, sc, np.nan)).reindex(loc.index).fillna(near.gene.reindex(loc.index)); return (g == loc.label).astype(float)
full = cs(base)
for n, ks in {"Exon": ["Exon"], "Promoter": ["Promoter"], "GTEx": ["GTeX_Finemapped"], "eQTLGen": ["eQTLGen_Finemapped"], "EpiMap": ["EpiMap"], "ABC": ["ABC"], "Cicero": ["Cicero"], "both eQTL strategies": ["GTeX_Finemapped", "eQTLGen_Finemapped"], "enhancer strategies": ["EpiMap", "ABC", "Cicero"], "Exon + Promoter": ["Exon", "Promoter"]}.items():
    w = base.copy(); w[np.isin(K, ks)] = 0; G[f"cS2G {n}"] = full - cs(w)
G = pd.DataFrame(G); fam = list(G); g = {}
for s in ("A1", "A2", "B", "C", "E"):
    m = loc.S == s; g[s] = [100 * float((G.loc[m, f] * loc.w[m]).sum() / loc.w[m][G.loc[m, f].notna()].sum()) if G.loc[m, f].notna().any() else np.nan for f in fam]
rho = lambda a, b: float(pd.DataFrame({"a": a, "b": b}).dropna().rank().corr().iloc[0, 1])  # noqa: E731
o = {"rho A1 C": rho(g["A1"], g["C"]), "rho B C": rho(g["B"], g["C"]), "rho A2 C": rho(g["A2"], g["C"])}; o["D"] = o["rho A1 C"] - o["rho B C"]
loc = loc.sort_values(["S", "chrom", "pos"]); loc["blk"] = ((loc.S != loc.S.shift()) | (loc.chrom != loc.chrom.shift()) | (loc.pos - loc.pos.shift() >= 1_000_000)).cumsum(); rs = np.random.RandomState(11); Dd = []
for _ in range(400):
    gm = {}
    for s in ("A1", "B", "C"):
        l = loc[loc.S == s]; u = l.blk.unique(); c = pd.Series(rs.multinomial(len(u), np.ones(len(u)) / len(u)), index=u); ww = l.w * l.blk.map(c); q = G.loc[l.index]; gm[s] = [float((q[f] * ww).sum() / ww[q[f].notna()].sum()) for f in fam]
    Dd.append(rho(gm["A1"], gm["C"]) - rho(gm["B"], gm["C"]))
a = json.load(open(O / "analysis.json")); o["D ci (400 draws)"] = [float(np.percentile(Dd, 2.5)), float(np.percentile(Dd, 97.5))]; o["equal gains"] = all(abs(x - a["gains"][s][f]) < 0.05 for s in g for f, x in zip(fam, g[s]) if not np.isnan(x)); o["D equal"] = abs(o["D"] - a["PRIMARY D"]["est"]) < 1e-6; o["ci close"] = max(abs(x - y) for x, y in zip(o["D ci (400 draws)"], a["PRIMARY D"]["ci"])) < 0.15; o["all_match"] = bool(o["equal gains"] and o["D equal"] and o["ci close"])
json.dump(o, open(O / "verify.json", "w"), indent=1); print(json.dumps(o, indent=1))
