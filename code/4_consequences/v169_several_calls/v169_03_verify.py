"""v169_03 — separate recomputation of v169 without the analysis code (only the GENCODE gene table and the folder of the 25.12 tables come from project helpers): the strongest call rebuilt from the raw colocalisation, credible-set and study tables (pandas), disjointness from every earlier test,
ranks, gene weights, blocks and bootstrap of its own. Compared with analysis.json: label A, loci, genes, estimates (0.02), interval ends (0.6; other draws), and whether an interval is above zero.
Writes results/v169_several_calls/verify.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v169_several_calls/verify.json. Inputs: as v169_01 and v169_02. Run: .venv/bin/python -P code/4_consequences/v169_several_calls/v169_03_verify.py (below 5 GB)
End of reproduction notes.
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import yaml

REPO = Path(__file__).resolve().parents[3]; R = REPO / "results"; O = R / "v169_several_calls"; ROOT = Path(os.environ.get("NEWBIO_ROOT", (REPO / yaml.safe_load(open(REPO / "config/paths.yaml"))["external_root"]).resolve()))
L = pd.read_parquet(O / "loci.parquet"); out, bad = {}, []
def tab(fs, cols, flt): return ds.dataset(fs).to_table(columns=cols, filter=flt).to_pandas()  # noqa: E704,E302
cands = pd.concat([pd.read_parquet(R / "v139_gwas_same_loci/cand.parquet")[["id", "gene", "rank"]], pd.read_parquet(R / "v164_new_loci/cand.parquet")[["id", "gene", "rank"]]]).drop_duplicates(["id", "gene"])
# gene positions: distance to TSS is recovered from the candidate table (dtss) is not enough for QTL leads, so GENCODE TSS are read from the target table of the release
tg = ds.dataset(glob.glob(str(REPO / "Data/ot_26_12/target/*.parquet"))).to_table(columns=["id", "genomicLocation"]).to_pandas()
def top(S):  # noqa: E302
    S = S.merge(cands, on=["id", "gene"]); S["h"] = S.h4.round(6); g = S.groupby(["id", "gene"]).agg(h=("h", "max"), n=("q", "nunique"), r=("rank", "first")).reset_index(); g = g.sort_values(["id", "h", "n", "r"], ascending=[True, False, False, True]); return g.drop_duplicates("id").set_index("id").gene
E, N = L[L.set == "E"], L[L.set == "N"]
fs = sorted(glob.glob(str(REPO / "Data/ot_26_12/colocalisation/*.parquet"))); a = pd.concat([tab([f], ["leftLocusId", "rightLocusId", "rightStudyType", "h4"], pc.field("leftLocusId").isin(pa.array(sorted(N.id))) & (pc.field("h4") >= .8) & (pc.field("rightStudyType") != "gwas")) for f in fs]); a.columns = ["id", "q", "k", "h4"]
cs = tab([str(REPO / "Data/ot_26_12/credible_set/00000000.parquet")], ["id", "studyId", "leadVariantId"], pc.field("id").isin(pa.array(sorted(a.q.unique()), pa.large_string()))); st = tab(sorted(glob.glob(str(REPO / "Data/ot_26_12/study/*.parquet"))), ["studyId", "geneId", "projectId"], pc.field("geneId").is_valid()).drop_duplicates("studyId"); a = a.merge(cs.rename(columns={"id": "q"}), on="q").merge(st, on="studyId")
a["p"] = a.leadVariantId.str.split("_").str[1].astype(int); a["c"] = a.leadVariantId.str.split("_").str[0]; import sys; sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))  # noqa: E402,E702
from v100_10_b1_benchmarks import genes_pc  # noqa: E402  (gene positions only: GENCODE v38 table)
g0 = genes_pc().drop_duplicates("gene").set_index("gene"); a = a[a.geneId.isin(g0.index)]; a = a[(a.c == a.geneId.map(g0.chrom).astype(str)) & ((a.p - a.geneId.map(g0.tss)).abs() <= 1e6) & ((a.k != "pqtl") | (a.projectId == "UKB_PPP_EUR"))].rename(columns={"geneId": "gene"}); tN = top(a[["id", "q", "gene", "h4"]])
f25 = sorted(glob.glob(str(REPO / "Data/ot_25_12/colocalisation/*.parquet"))); b = pd.concat([tab([f], ["leftStudyLocusId", "rightStudyLocusId", "rightStudyType", "h4"], pc.field("leftStudyLocusId").isin(pa.array(sorted(E.id))) & (pc.field("h4") >= .8) & pc.field("rightStudyType").isin(["eqtl", "sceqtl", "sqtl", "tuqtl", "pqtl"])) for f in f25]); b.columns = ["id", "q", "k", "h4"]
from v101_01_coverage import OT  # noqa: E402  (folder of the 25.12 tables only)
cs = tab(sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))), ["studyLocusId", "studyId", "chromosome", "position"], pc.field("studyLocusId").isin(pa.array(sorted(b.q.unique())))); st = tab(sorted(glob.glob(str(OT / "study_25.12/*.parquet"))), ["studyId", "geneId", "projectId"], pc.field("geneId").is_valid()).drop_duplicates("studyId"); b = b.merge(cs.rename(columns={"studyLocusId": "q"}), on="q").merge(st, on="studyId")
b = b[b.geneId.isin(g0.index)]; b = b[(b.chromosome.astype(str) == b.geneId.map(g0.chrom).astype(str)) & ((b.position - b.geneId.map(g0.tss)).abs() <= 1e6) & ((b.k != "pqtl") | (b.projectId == "UKB_PPP_EUR"))].rename(columns={"geneId": "gene"}); tE = top(b[["id", "q", "gene", "h4"]])
eq = float((L.id.map(pd.concat([tE, tN])) == L.callA).mean()); out["strongest call equal, share of loci"] = eq; bad += [["label A", eq]] if eq < 1 else []
o1, n1 = pd.read_parquet(R / "v139_gwas_same_loci/loci.parquet"), pd.read_parquet(R / "v164_new_loci/calls.parquet"); prev = set(o1.id[o1.call_any.notna()]) | set(n1.id[n1.call_any.notna()]); out["loci shared with a single-call test"] = len(prev & set(L.id)); bad += [["overlap", 1]] if prev & set(L.id) else []
# blocks: union-find over leads within 1 Mb and shared labelled or called genes
par = {}
def fd(x):  # noqa: E302
    par.setdefault(x, x)
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
s = L.assign(p=L.pos.astype(int)).sort_values(["chromosome", "p"]); pc_, pp = None, 0
for r in s.itertuples():
    for k in ("G" + r.gene, "G" + r.callA):
        par[fd("L" + r.id)] = fd(k)
    if pc_ is not None and pc_.chromosome == r.chromosome and r.p - pp < 1_000_000:
        par[fd("L" + r.id)] = fd("L" + pc_.id)
    pc_, pp = r, r.p
L["b"] = pd.factorize(np.array([fd("L" + i) for i in L.id]))[0]; out["blocks"] = int(L.b.nunique())
def rk(K, sc):  # noqa: E302
    r = []
    for v in sc:
        d = pd.DataFrame({"id": K.id.to_numpy(), "s": np.where(np.isfinite(v), np.round(v.astype(float), 12), -9), "d": K["rank"].to_numpy()}); d = d.sort_values(["id", "s", "d"], ascending=[True, False, True], kind="stable"); d["r"] = d.groupby("id", sort=False).cumcount() + 1; r.append((1 / d.r).sort_index().to_numpy())
    return np.stack(r)
K = pd.read_parquet(O / "features26.parquet", columns=["id", "gene", "rank"]); S = {v: {a_: rk(K, np.load(O / f"scores{v}.npz")[a_]) for a_ in ("FULL", "no_Q")} for v in ("25", "26")}; iK = pd.Series(range(len(K)), index=pd.MultiIndex.from_frame(K[["id", "gene"]]))
z = np.load(R / "v129_true_value/scores.npz"); KE = cands[cands.id.isin(set(E.id))].reset_index(drop=True); pz = pd.Series(range(len(z["gene"])), index=pd.MultiIndex.from_arrays([z["sl"][z["code"]], z["gene"]])).reindex(pd.MultiIndex.from_frame(KE[["id", "gene"]])).to_numpy(); ar = [str(x) for x in z["arms"]]; have = ~np.isnan(pz)
NT = {}
for a_ in ("FULL", "no_Q"):
    v = np.full((20, len(KE)), -np.inf); v[:, have] = z["scores"][ar.index(a_)][:, pz[have].astype(int)]; NT[a_] = rk(KE, v)
iE = pd.Series(range(len(KE)), index=pd.MultiIndex.from_frame(KE[["id", "gene"]])); isE = (L.set == "E").to_numpy()
def gain(src, ix, ids, g, t):  # noqa: E302
    i = ix.reindex(pd.MultiIndex.from_arrays([ids, g])).to_numpy(); k = ~np.isnan(i); x = np.zeros((20, len(i))); c = lambda m: (m == 1).astype(float) if t else m; x[:, k] = c(src["FULL"][:, i[k].astype(int)]) - c(src["no_Q"][:, i[k].astype(int)]); return 100 * x  # noqa: E731
def boot(o, k, n=5000):  # noqa: E302
    q = L[k]; w = (1 / q.groupby("gene").gene.transform("size")).to_numpy(); b_ = pd.factorize(q.b)[0]; nb = b_.max() + 1; W = np.bincount(b_, w, nb); T = np.stack([np.bincount(b_, w * r, nb) for r in o[:, k]]); g = np.random.default_rng(11); d = []
    for _ in range(n):
        i = g.integers(nb, size=nb); s_ = g.integers(20, size=20); d.append(T[s_][:, i].sum() / 20 / W[i].sum())
    return [round(float((o[:, k] * w).sum() / w.sum() / 20), 3), *[round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]]
A = json.load(open(O / "analysis.json"))["measures"]; al = np.ones(len(L), bool)
for t, ms in ((True, "top-1 accuracy"), (False, "reciprocal rank x 100")):
    g = lambda src, ix, y: gain(src, ix, L.id, y, t)  # noqa: E731,B023
    p = g(S["25"], iK, L.callA) - g(S["25"], iK, L.gene); q = g(NT, iE, L.callA) - g(NT, iE, L.gene); P = np.where(isE, q, p); D = p - (g(S["26"], iK, L.callA) - g(S["26"], iK, L.gene)); m = pd.Series(P.mean(0)).groupby(L.gene.to_numpy()).mean().sort_values(ascending=False)
    for nm, o, k in (("PRIMARY: L2G 25.12", P, al), ("L2G 26.12", p - D, al), ("25.12 minus 26.12 on the same loci and features", D, al), ("genes in no single-call test", P, L.new_gene.to_numpy()), ("without a pQTL call", P, (L.n_pqtl == 0).to_numpy()), ("N: loci of new studies", P, ~isE), ("without the 5 genes that favour it most", P, ~L.gene.isin(m.index[:5]).to_numpy())):
        e, s_ = boot(o, k), A[ms][nm]; out[f"{ms} | {nm}"] = e
        if abs(e[0] - s_["O"][0]) > .02 or max(abs(e[i] - s_["O"][i]) for i in (1, 2)) > .6 or (e[1] > 0) != (s_["O"][1] > 0) or int(k.sum()) != s_["loci"] or L.gene[k].nunique() != s_["genes"]:
            bad.append([ms, nm, e, s_["O"]])
json.dump({"result": "VERIFIED" if not bad else "DIFFERENCES", "differences": bad, "recomputed": out}, open(O / "verify.json", "w"), indent=1); print("VERIFIED" if not bad else "DIFFERENCES", bad)
for k, v in out.items():
    print(k, v)
