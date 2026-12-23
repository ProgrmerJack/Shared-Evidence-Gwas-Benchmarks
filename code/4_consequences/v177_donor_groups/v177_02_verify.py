"""v177_02 -- separate recomputation of v177_01 from the stored tables (colocalisations, candidates, calls and picks), with joins, gene weights, regions and bootstrap of its own; nothing is imported from the analysis code.
Taken from elsewhere: which 3,789 signals are published (results/v171_agreement/support.parquet, ids only) and the assays that stand for several genes (rule of the published replication sample, rebuilt here). The donor groups are written out again below.
Compared: counts exactly, estimates to 0.05, interval ends to 0.9 points, and on which side of zero an interval lies. Writes results/v177_donor_groups/verify.json; exit 1 on a mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v177_donor_groups/verify.json. Inputs: as v177_01. Run: .venv/bin/python -P code/4_consequences/v177_donor_groups/v177_02_verify.py (below 5 GB)
End of reproduction notes.
"""
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

R = Path(__file__).resolve().parents[3] / "results"; O = R / "v177_donor_groups"; ST = json.load(open(O / "analysis.json")); S = (R / "v136_real_errors", R / "v138_replication"); bad, worst, n_cmp, OUTV = [], [0.0, 0.0], 0, {}
ONE_GROUP = ("HipSci Alasoo_2018 Schwartzentruber_2018 BLUEPRINT Bossini-Castillo_2019", "Fairfax_2012 Fairfax_2014 Naranbhai_2015 Gilchrist_2021", "Kasela_2017 Lepik_2017", "BrainSeq CommonMind", "Aygun_2021 Walker_2019")
DOCUMENTED = ("HipSci Alasoo_2018 Schwartzentruber_2018", "Fairfax_2012 Fairfax_2014 Naranbhai_2015 Gilchrist_2021", "Kasela_2017 Lepik_2017")
rule = lambda t: {p: f"group {i}" for i, m in enumerate(t) for p in m.split()}  # noqa: E731
RULES = {"projects": {}, "donor groups": rule(ONE_GROUP), "documented sharing only": rule(DOCUMENTED)}


def regions(d):
    x = d.assign(c=d.chromosome.astype(str), p=d.position.astype(int)).sort_values(["c", "p"]); return ((x.c != x.c.shift()) | (x.p.diff() > 1_000_000)).cumsum().reindex(d.index).to_numpy() - 1


def mean(d, y, k, n=4000, seed=11):
    """Per cent, every gene of a set once: estimate, then draws of regions (and of seeds, where y has one column per seed)."""
    k = np.asarray(k, bool); y = np.asarray(y, float); y = (y if y.ndim == 2 else y[:, None])[k]; q = d[k]; w = (1 / q.groupby("unit").unit.transform("size")).to_numpy(); b = q.reg.to_numpy(); m = int(d.reg.max()) + 1; t = np.stack([np.bincount(b, w * c, m) for c in y.T], 1); s = np.bincount(b, w, m); r = np.random.default_rng(seed); e = [100 * t.sum() / y.shape[1] / s.sum()]
    for _ in range(n):
        c = np.bincount(r.integers(m, size=m), minlength=m); f = r.integers(y.shape[1], size=y.shape[1]); e.append(100 * (c @ t)[f].mean() / (c @ s))
    return np.array(e)


def cmp(name, v, s):
    global n_cmp
    e = [float(v[0]), *np.percentile(v[1:], [2.5, 97.5])]; n_cmp += 1; a, b = abs(e[0] - s["est"]), max(abs(e[1] - s["ci95"][0]), abs(e[2] - s["ci95"][1])); worst[0], worst[1] = max(worst[0], a), max(worst[1], b); OUTV[name] = [round(x, 2) for x in e]
    side = lambda i: int(i[0] > 0) - int(i[1] < 0)  # noqa: E731
    if a > .05 or b > .9 or side(e[1:]) != side(s["ci95"]):
        bad.append([name, OUTV[name], s["est"], s["ci95"]])


def same(name, a, b):
    global n_cmp
    n_cmp += 1
    if a != b:
        bad.append([name, a, b])


IDS = pd.read_parquet(R / "v171_agreement/support.parquet", columns=["set", "studyLocusId", "chromosome", "position"]); T, names = [], set()
for i, f in enumerate(S):
    d = IDS[IDS.set.str.startswith("first") == (i == 0)].reset_index(drop=True); K = pd.read_parquet(f / "cand.parquet"); K["row"] = np.arange(len(K)); c = pd.read_parquet(f / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4", "tissue"]); names |= set(c.project[c.kind == "eqtl"]) - {"GTEx"}
    c = c[(c.kind == "eqtl") & c.cis & (c.h4 >= .8) & c.studyLocusId.isin(d.studyLocusId)].merge(K[["studyLocusId", "gene"]], left_on=["studyLocusId", "geneId"], right_on=["studyLocusId", "gene"]); g = c[c.project == "GTEx"].groupby("studyLocusId").agg(call=("gene", "first"), k=("gene", "nunique"), tis=("tissue", "nunique"), top=("h4", "max")); same(f"set {i}: one GTEx gene per signal", int((g.k != 1).sum()), 0)
    d = d.merge(g, left_on="studyLocusId", right_index=True); d["truth"] = d.studyLocusId.map(K[K.truth].drop_duplicates("studyLocusId").set_index("studyLocusId").gene); d["near"] = d.studyLocusId.map(K[K["rank"] == 0].drop_duplicates("studyLocusId").set_index("studyLocusId").gene); o = c[(c.project != "GTEx")].merge(d[["studyLocusId", "call"]], on="studyLocusId"); o = o[o.gene == o.call]
    for nm, m in RULES.items():
        d[nm] = d.studyLocusId.map(o.assign(x=[m.get(p, p) for p in o.project]).groupby("studyLocusId").x.nunique()).fillna(0).astype(int)
    z = np.load(f / "picks_cs2g.npz"); G = K.gene.to_numpy(str); at = pd.Series(np.arange(len(z["sl"])), index=z["sl"].astype(str)).reindex(d.studyLocusId).to_numpy(); d["p1"], d["p0"] = G[z["FULL"][at]], G[z["noGTEX"][at]]; d["n1"], d["n0"] = z["FULL_answers"][at].astype(float), z["noGTEX_answers"][at].astype(float); d["w"] = i; T.append(d)
D = pd.concat(T, ignore_index=True); D["reg"] = regions(D); D["unit"] = D.truth + "|" + D.w.astype(str); wrong, near = (D.call != D.truth).to_numpy(), (D.near != D.truth).to_numpy(); over = ((D.p1 == D.call) * 1. - (D.p0 == D.call) - (D.p1 == D.truth) * 1. + (D.p0 == D.truth)).to_numpy(); A = ST["donors"]
same("projects", len(names), 34); same("signals", len(D), A["signals"]); same("groups", [len({m.get(p, p) for p in names}) for m in RULES.values()], [A["cohorts"][k] for k in RULES]); st = pd.cut(D.tis, [0, 1, 3, 9, 99], labels=False).astype(str) + "|" + (D.top >= D.top.median()).astype(str); gw = (1 / D.groupby("unit").unit.transform("size")).to_numpy()
for nm in RULES:
    x = D[nm].to_numpy()
    for b, k in {"0": x == 0, "1": x == 1, "2-3": (x > 1) & (x < 4), "4-7": (x > 3) & (x < 8), "8 or more": x > 7, "4 or more": x > 3, "4 or more, first two studies": (x > 3) & (D.w == 0).to_numpy(), "4 or more, further studies": (x > 3) & (D.w == 1).to_numpy()}.items():
        q = A[nm][b]; a, n = mean(D, wrong, k), mean(D, near, k); same(f"{nm} {b} signals", int(k.sum()), q["signals"]); cmp(f"{nm} {b} wrong", a, q["wrong, %"]); cmp(f"{nm} {b} nearest", n, q["nearest gene wrong, %"]); cmp(f"{nm} {b} difference", a - n, q["call minus nearest gene"])
    t, W = 0, 0
    for v in sorted(st.unique()):
        k = (st == v).to_numpy()
        if min((k & (x <= 1)).sum(), (k & (x >= 4)).sum()) >= 20:
            t = t + gw[k].sum() * (mean(D, wrong, k & (x >= 4)) - mean(D, wrong, k & (x <= 1))); W += gw[k].sum()
    cmp(nm + " strata", t / W, A[nm]["four or more against at most one, within strata of breadth and strength"]["difference"]); cmp(nm + " labels backed by 8 or more", mean(D, over, x > 7), A[nm]["overstatement in cS2G, labels backed by eight or more"])

# credit at wrong and at right calls. Assays that stand for several genes: several Ensembl identifiers in the EPIC-Norfolk assay list, or a joint name in UKB-PPP
_t = pd.read_csv(glob.glob(str(R.parent / "Data/pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); _x = Path(os.environ.get("NEWBIO_ROOT", str(R.parent.parent / "New-Bio-analysis"))); _s = ds.dataset(sorted(glob.glob(str(_x / "data/external/ot_25_12_l2g_prediction/study_25.12/*.parquet")))).to_table(columns=["studyId", "projectId", "traitFromSource"], filter=ds.field("projectId") == "UKB_PPP_EUR").to_pandas()
_m = set(_t.groupby("OlinkID").ensembl_gene_id.nunique().loc[lambda x: x > 1].index) | {re.search(r"OID\d+", a)[0] for a, b in zip(_s.studyId, _s.traitFromSource.astype(str)) if "_" in b.split(":")[0]}; MULTI = _m | set(_t.pheno[_t.OlinkID.isin(_m)]); PAIRS = set()
for f in S:  # called gene carries a protein-altering variant, the encoding gene none
    K = pd.read_parquet(f / "cand.parquet", columns=["studyLocusId", "gene", "pip_alter", "truth"]); t = K[K.truth].drop_duplicates("studyLocusId").set_index("studyLocusId"); own = K.studyLocusId[K.truth & (K.pip_alter > .01)]; x = K[(K.pip_alter >= .5) & ~K.truth & ~K.studyLocusId.isin(own)]; PAIRS |= set(zip(t.gene.reindex(x.studyLocusId), x.gene))


def l2g(i, src, arm):
    f = S[i]; c = pd.read_parquet(f / "calls.parquet"); c = c[(c.source_e == src) & c.single]; L = pd.read_parquet(f / "loci.parquet"); L = L[~L.seen] if i == 0 else L[L.study.isin(["EPIC", "MESA_ALL"]) & ~L.assay.isin(MULTI)]; z = np.load(f / "picks_l2g.npz"); G = pd.read_parquet(f / ("cand.parquet" if i == 0 else "in_l2g/cand.parquet")).gene.to_numpy(str); at = pd.Series(np.arange(len(z["sl"])), index=z["sl"].astype(str))
    d = c.merge(L[["studyLocusId", "gene", "chromosome", "position"]], on="studyLocusId"); d = d[d.studyLocusId.isin(at.index)]; d = d[[i == 0 or p not in PAIRS for p in zip(d.gene, d.called)]].reset_index(drop=True); a = at.reindex(d.studyLocusId).to_numpy(); ok = z["BASE|0"][a] >= 0; d, a = d[ok].reset_index(drop=True), a[ok]
    y = np.stack([(G[z[f"BASE|{j}"][a]] == d.called).to_numpy(float) - (G[z[f"{arm}|{j}"][a]] == d.called).to_numpy(float) for j in range(20)], 1); d["unit"] = d.gene + f"|{i}"; return d, y


def credit(nm, d, y):
    w = (d.called != d.gene).to_numpy(); q = ST["credit"][nm]; a, r = mean(d, y, w), mean(d, y, ~w); same(nm + " calls", [int(w.sum()), int((~w).sum())], [q["wrong calls"], q["right calls"]]); cmp(nm + " wrong", a, q["gain recorded at wrong calls"]); cmp(nm + " right", r, q["gain recorded at right calls"]); cmp(nm + " difference", a - r, q["difference"])


for nm, src, arm in (("L2G, eQTL features", "eqtl", "noE"), ("L2G, sQTL features", "sqtl", "noS")):
    P = [l2g(i, src, arm) for i in (0, 1)]; d = pd.concat([p[0] for p in P], ignore_index=True); d["reg"] = regions(d); credit(nm, d, np.concatenate([p[1] for p in P]))
d = D.rename(columns={"call": "called", "truth": "gene"}); credit("cS2G, GTEx evidence", d, ((D.p1 == D.call) * 1. - (D.p0 == D.call)).to_numpy()); credit("cS2G, GTEx evidence; silent loci earn no credit", d, ((D.p1 == D.call) * D.n1 - (D.p0 == D.call) * D.n0).to_numpy())
K = pd.read_parquet(S[0] / "cand.parquet", columns=["gene"]).gene.to_numpy(str); z = np.load(S[0] / "picks_flames.npz"); d = d[d.w == 0].reset_index(drop=True); a = pd.Series(np.arange(len(z["sl"])), index=z["sl"].astype(str)).reindex(d.studyLocusId).to_numpy(); ok = z["FULL"][a] >= 0; d, a = d[ok].reset_index(drop=True), a[ok]; d["reg"] = regions(d); credit("FLAMES without MAGMA, GTEx evidence", d, (K[z["FULL"][a]] == d.called).to_numpy(float) - (K[z["noGTEX"][a]] == d.called).to_numpy(float))
V = {"comparisons": n_cmp, "largest difference in an estimate": round(worst[0], 4), "largest difference in an interval end": round(worst[1], 3), "mismatches": bad, "VERIFIED": not bad, "values": OUTV}; json.dump(V, open(O / "verify.json", "w"), indent=1, default=str); print(json.dumps({k: v for k, v in V.items() if k != "values"}, indent=1, default=str)); sys.exit(bool(bad))
