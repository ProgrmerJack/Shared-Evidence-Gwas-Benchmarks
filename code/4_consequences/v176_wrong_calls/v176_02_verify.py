"""v176_02 -- separate recomputation of v176_01 from the stored tables (calls, candidates, colocalisations, picks and scores), with joins, gene weights, regions and bootstrap of its own; nothing is imported from the analysis code.
Taken from elsewhere: which 2,221 replication signals are published (results/v171_agreement/support.parquet), the assays that stand for several genes (signals of the L2G rows are filtered through that list and the rule on protein-altering variants, rebuilt here), and the
stored posterior of a shared variant for the MR picks (recomputed on its own in v173_02). Compared: counts exactly, estimates to 0.05, interval ends to 0.9 points, and on which side of zero an interval lies. Writes results/v176_wrong_calls/verify.json; exit 1 on a mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v176_wrong_calls/verify.json. Inputs: as v176_01. Run: .venv/bin/python -P code/4_consequences/v176_wrong_calls/v176_02_verify.py (below 5 GB)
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

R = Path(__file__).resolve().parents[3] / "results"; O = R / "v176_wrong_calls"; ST = json.load(open(O / "analysis.json")); bad, worst, n_cmp, OUTV = [], [0.0, 0.0], 0, {}
S1, S2 = R / "v136_real_errors", R / "v138_replication"; SUP = pd.read_parquet(R / "v171_agreement/support.parquet"); SUP["w"] = np.where(SUP.set.str.startswith("first"), 0, 1)


def regions(d):
    """Signals closer than 1 Mb on a chromosome form one region."""
    x = d.assign(c=d.chromosome.astype(str), p=d.position.astype(int)).sort_values(["c", "p"]); new = (x.c != x.c.shift()) | (x.p.diff() > 1_000_000); return new.cumsum().reindex(d.index).to_numpy() - 1


def mean(d, y, k, g="unit", n=4000, seed=3, fits=1):
    """Per cent, every unit (gene within a set) once: estimate and draws; y rows or rows x fits (fits resampled too)."""
    k = np.asarray(k, bool); q = d[k]; y = np.asarray(y, float); y = (y if y.ndim == 2 else y[:, None])[k]; w = (1 / q.groupby(g)[g].transform("size")).to_numpy(); b = q.reg.to_numpy(); m = int(d.reg.max()) + 1; t = np.zeros((m, y.shape[1])); np.add.at(t, b, y * w[:, None]); s = np.bincount(b, w, m); r = np.random.default_rng(seed); e = [100 * t.sum() / y.shape[1] / s.sum()]
    for _ in range(n):
        c = np.bincount(r.integers(m, size=m), minlength=m); f = r.integers(y.shape[1], size=y.shape[1]); e.append(100 * (c @ t)[f].mean() / (c @ s))
    return np.array(e)


def cmp(name, v, s):
    """v: estimate and draws of this script; s: stored estimate and interval."""
    global n_cmp
    e = [float(v[0]), *np.percentile(v[1:], [2.5, 97.5])]; n_cmp += 1; a, b = abs(e[0] - s["est"]), max(abs(e[1] - s["ci95"][0]), abs(e[2] - s["ci95"][1])); worst[0], worst[1] = max(worst[0], a), max(worst[1], b); OUTV[name] = [round(x, 2) for x in e]
    side = lambda i: int(i[0] > 0) - int(i[1] < 0)  # noqa: E731
    if a > .05 or b > .9 or (side(e[1:]) != side(s["ci95"]) and min(abs(x) for x in s["ci95"]) > .25):
        bad.append([name, OUTV[name], s["est"], s["ci95"]])


def same(name, a, b):
    global n_cmp
    n_cmp += 1
    if a != b:
        bad.append([name, a, b])


def table(w):
    """The published single GTEx calls of one set with the other cohorts' calls, the breadth and strength of the GTEx call and the picks of cS2G, from the raw tables."""
    d = SUP[SUP.w == w][["studyLocusId", "chromosome", "position", "gene"]].reset_index(drop=True); K = pd.read_parquet((S1, S2)[w] / "cand.parquet"); c = pd.read_parquet((S1, S2)[w] / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4", "tissue"]).rename(columns={"geneId": "g"}); c = c[c.cis & (c.kind == "eqtl") & (c.h4 >= .8) & c.studyLocusId.isin(d.studyLocusId)]
    c = c.merge(K[["studyLocusId", "gene"]].rename(columns={"gene": "g"}), on=["studyLocusId", "g"]); gt = c[c.project == "GTEx"].groupby(["studyLocusId", "g"]).agg(tis=("tissue", "nunique"), top=("h4", "max")).reset_index(); same(f"set {w}: one GTEx gene per signal", int(gt.studyLocusId.duplicated().sum()), 0); d = d.merge(gt, on="studyLocusId").rename(columns={"g": "call"})
    o = c[c.project != "GTEx"][["studyLocusId", "g", "project"]].drop_duplicates(); m = o.groupby("studyLocusId").g.agg(lambda x: "|".join(sorted(set(x)))); d["oth"] = d.studyLocusId.map(m).fillna(""); s = o.groupby(["studyLocusId", "g"]).project.nunique(); d["n_sup"] = s.reindex(pd.MultiIndex.from_arrays([d.studyLocusId, d.call])).fillna(0).astype(int).to_numpy()
    K = K.assign(row=np.arange(len(K))); near = K[K["rank"] == 0].drop_duplicates("studyLocusId").set_index("studyLocusId").gene; d["near"] = d.studyLocusId.map(near); d["set"] = w; d["unit"] = d.gene + f"|{w}"; ix = K.set_index(["studyLocusId", "gene"]); z = np.load((S1, S2)[w] / "picks_cs2g.npz"); at = pd.Series(np.arange(len(z["sl"])), index=z["sl"].astype(str)).reindex(d.studyLocusId).to_numpy(); G = K.gene.to_numpy(str)
    for a, f in (("p1", "FULL"), ("p0", "noGTEX")):
        d[a] = G[z[f][at]]; d[a + "_ans"] = z[f + "_answers"][at]
    v = ix.reindex(pd.MultiIndex.from_arrays([d.studyLocusId, d.call])); d["strict"] = strict(w, d, v); return d


def strict(w, d, v):
    L = pd.read_parquet((S1, S2)[w] / "loci.parquet", columns=["studyLocusId", "cod_true"]).drop_duplicates("studyLocusId").set_index("studyLocusId").cod_true; return (L.reindex(d.studyLocusId).to_numpy() <= .01) & (v.pip_alter.to_numpy() <= .01) & ~v.para.to_numpy().astype(bool)


D = pd.concat([table(0), table(1)], ignore_index=True); D["reg"] = regions(D); bad_call = (D.call != D.gene).to_numpy(); SETS = {"all studies": np.ones(len(D), bool), "first two studies": (D.set == 0).to_numpy(), "further studies": (D.set == 1).to_numpy()}
one = (D.oth != "").to_numpy() & ~D.oth.str.contains("|", regex=False).to_numpy(); rep = (D.oth == D.call).to_numpy(); s = D.n_sup.to_numpy()
for nm, k in SETS.items():  # rates
    q = ST["rates"][nm]; a, b = mean(D, bad_call, k), mean(D, D.near != D.gene, k); same(nm + " wrong", int((bad_call & k).sum()), q["wrong"]); same(nm + " signals", int(k.sum()), q["signals"]); cmp(nm + " wrong, %", a, q["wrong, %"]); cmp(nm + " nearest", b, q["nearest gene wrong, %"]); cmp(nm + " difference", a - b, q["difference"])
    same(nm + " repeated n", [int((bad_call & k & one).sum()), int((bad_call & k & one & rep).sum()), int((bad_call & k & (s > 0)).sum())], [q["wrong, others name one gene"], q["of these, the same wrong gene"], q["wrong calls that at least one other cohort supports"]]); cmp(nm + " repeat", mean(D, rep, bad_call & k & one), q["wrong call repeated where the others name one gene, %"]); cmp(nm + " right repeat", mean(D, rep, ~bad_call & k & one), q["right call repeated where the others name one gene, %"])
    cmp(nm + " any repeat", mean(D, s > 0, bad_call & k), q["the same, %"]); cmp(nm + " none to one", mean(D, bad_call, k & (s == 1)) - mean(D, bad_call, k & (s == 0)), q["change from none to one supporting cohort"])
hit = lambda p, g: (D[p] == D[g]).to_numpy(float)  # noqa: E731
for nm, z in (("nearest gene answers at silent loci", 0), ("silent loci earn no credit", 1)):  # cS2G, both scoring rules
    y = {g: hit("p1", g) * (D.p1_ans if z else 1) - hit("p0", g) * (D.p0_ans if z else 1) for g in ("call", "gene")}
    for st, k in SETS.items():
        a, b = mean(D, y["call"], k), mean(D, y["gene"], k); q = ST["silence"][nm][st]; cmp(f"{nm} {st} reported", a, q["reported"]); cmp(f"{nm} {st} true", b, q["by the encoding gene"]); cmp(f"{nm} {st} over", a - b, q["overstatement"])
W = {}
for nm, tr in (("", np.ones(len(D), bool)), (", strict truth", D.strict.to_numpy(bool))):
    for st, k in SETS.items():
        W[st + nm] = k & tr & bad_call; q = ST["wrong"]["cS2G, GTEx evidence"][st + nm]; same("cS2G wrong " + st + nm, int(W[st + nm].sum()), q["wrong calls"]); cmp("cS2G call " + st + nm, mean(D, hit("p1", "call") - hit("p0", "call"), W[st + nm]), q["gain recorded by the label from the call"]); cmp("cS2G gene " + st + nm, mean(D, hit("p1", "gene") - hit("p0", "gene"), W[st + nm]), q["gain by the encoding gene"])


def altered(w):
    """(encoding gene, called gene) pairs whose called gene carries a protein-altering variant of posterior 0.5 or more while the encoding gene carries none above 0.01, from both candidate tables."""
    o = set()
    for f in (S1, S2):
        K = pd.read_parquet(f / "cand.parquet", columns=["studyLocusId", "gene", "pip_alter", "truth"]); t = K[K.truth].drop_duplicates("studyLocusId").set_index("studyLocusId"); own = K[K.truth & (K.pip_alter > .01)].studyLocusId; x = K[(K.pip_alter >= .5) & ~K.truth & ~K.studyLocusId.isin(own)]; o |= set(zip(t.gene.reindex(x.studyLocusId), x.gene))
    return o


def l2g(w, src, arm):
    f = (S1, S2)[w]; c = pd.read_parquet(f / "calls.parquet"); c = c[(c.source_e == src) & c.single]; L = pd.read_parquet(f / "loci.parquet"); z = np.load(f / "picks_l2g.npz"); K = pd.read_parquet(f / ("cand.parquet" if w == 0 else "in_l2g/cand.parquet")); G = K.gene.to_numpy(str); at = pd.Series(np.arange(len(z["sl"])), index=z["sl"].astype(str))
    L = L[~L.seen] if w == 0 else L[L.study.isin(["EPIC", "MESA_ALL"])]; d = c.merge(L[["studyLocusId", "gene", "chromosome", "position"]], on="studyLocusId"); d = d[d.studyLocusId.isin(at.index)].reset_index(drop=True)
    if w == 1:
        p = altered(w); d = d[[x not in p for x in zip(d.gene, d.called)]].reset_index(drop=True); multi = set(pd.read_parquet(S2 / "loci.parquet", columns=["studyLocusId", "assay"]).merge(MULTI, on="assay").studyLocusId); d = d[~d.studyLocusId.isin(multi)].reset_index(drop=True)
    i = at.reindex(d.studyLocusId).to_numpy(); ok = z["BASE|0"][i] >= 0; d, i = d[ok].reset_index(drop=True), i[ok]; y = np.zeros((len(d), 20)); t = np.zeros((len(d), 20))
    for j in range(20):
        a, b = G[z[f"BASE|{j}"][i]], G[z[f"{arm}|{j}"][i]]; y[:, j] = (a == d.called).astype(float) - (b == d.called); t[:, j] = (a == d.gene).astype(float) - (b == d.gene)
    v = K.set_index(["studyLocusId", "gene"]).reindex(pd.MultiIndex.from_arrays([d.studyLocusId, d.called])); d["strict"] = strict(w, d, v); d["set"] = w; d["unit"] = d.gene + f"|{w}"; return d, y, t


# assays that stand for several genes: several Ensembl identifiers in the EPIC-Norfolk assay list, or a joint name in UKB-PPP
_t = pd.read_csv(glob.glob(str(R.parent / "Data/pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); _x = Path(os.environ.get("NEWBIO_ROOT", str(R.parent.parent / "New-Bio-analysis"))); _s = ds.dataset(sorted(glob.glob(str(_x / "data/external/ot_25_12_l2g_prediction/study_25.12/*.parquet")))).to_table(columns=["studyId", "projectId", "traitFromSource"], filter=ds.field("projectId") == "UKB_PPP_EUR").to_pandas()
_m = set(_t.groupby("OlinkID").ensembl_gene_id.nunique().loc[lambda x: x > 1].index) | {re.search(r"OID\d+", a)[0] for a, b in zip(_s.studyId, _s.traitFromSource.astype(str)) if "_" in b.split(":")[0]}; MULTI = pd.DataFrame({"assay": sorted(_m | set(_t.pheno[_t.OlinkID.isin(_m)]))})
for nm, src, arm in (("L2G, eQTL features", "eqtl", "noE"), ("L2G, sQTL features", "sqtl", "noS")):  # L2G at wrong calls
    P = [l2g(w, src, arm) for w in (0, 1)]; d = pd.concat([p[0] for p in P], ignore_index=True); d["reg"] = regions(d); y, t = np.concatenate([p[1] for p in P]), np.concatenate([p[2] for p in P]); w_ = (d.called != d.gene).to_numpy()
    for tn, tr in (("", np.ones(len(d), bool)), (", strict truth", d.strict.to_numpy(bool))):
        for st, k in (("all studies", np.ones(len(d), bool)), ("first two studies", (d.set == 0).to_numpy()), ("further studies", (d.set == 1).to_numpy())):
            q = ST["wrong"][nm][st + tn]; x = k & tr & w_; same(f"{nm} {st}{tn}", [int(x.sum()), int((k & tr).sum())], [q["wrong calls"], q["signals with a single call"]]); cmp(f"{nm} {st}{tn} call", mean(d, y, x), q["gain recorded by the label from the call"]); cmp(f"{nm} {st}{tn} gene", mean(d, t, x), q["gain by the encoding gene"])
z = np.load(S1 / "picks_flames.npz"); K = pd.read_parquet(S1 / "cand.parquet"); G = K.gene.to_numpy(str); d = D[D.set == 0]; i = pd.Series(np.arange(len(z["sl"])), index=z["sl"].astype(str)).reindex(d.studyLocusId).to_numpy(); ok = z["FULL"][i] >= 0; d, i = d[ok], i[ok]; a, b = G[z["FULL"][i]], G[z["noGTEX"][i]]; x = (d.call != d.gene).to_numpy(); q = ST["wrong"]["FLAMES without MAGMA, GTEx evidence"]["first two studies"]; same("FLAMES", int(x.sum()), q["wrong calls"])
cmp("FLAMES call", mean(d, (a == d.call).astype(float) - (b == d.call), x), q["gain recorded by the label from the call"]); cmp("FLAMES gene", mean(d, (a == d.gene).astype(float) - (b == d.gene), x), q["gain by the encoding gene"])
D["tb"] = np.select([D.tis == 1, D.tis <= 3, D.tis <= 9], ["1", "2-3", "4-9"], "10 or more"); D["hb"] = np.searchsorted(np.quantile(D.top, [.25, .5, .75]), D.top, side="left"); D["both"] = D.tb + "|" + (D.top >= D.top.median()).astype(str); wt = (1 / D.groupby("unit").unit.transform("size")).to_numpy()  # strength of the call
for col, key in (("tb", "by tissues"), ("hb", "by posterior"), ("both", "by both")):
    tot = tw = 0
    for v in D[col].unique():
        k = (D[col] == v).to_numpy(); lo, hi = k & (s <= 1), k & (s >= 4)
        if min(lo.sum(), hi.sum()) >= 20:
            tot = tot + wt[k].sum() * (mean(D, bad_call, hi) - mean(D, bad_call, lo)); tw += wt[k].sum()
    cmp("support " + key, tot / tw, ST["strength"]["support " + key]["difference, averaged over the strata"])
for nm, k in (("1", D.tis == 1), ("4 or more", D.tis >= 4), ("4 or more, first two studies", (D.tis >= 4) & (D.set == 0)), ("4 or more, further studies", (D.tis >= 4) & (D.set == 1)), ("4 or more, at most one supporting cohort", (D.tis >= 4) & (D.n_sup <= 1))):
    q = ST["strength"]["call against the nearest gene, by GTEx tissues"][nm]; same("signals, tissues " + nm, int(k.sum()), q["signals"]); cmp("call minus nearest, tissues " + nm, mean(D, bad_call, k) - mean(D, D.near != D.gene, k), q["call minus nearest gene"])
top1 = SUP[(SUP.w == 0) & (SUP.strongest == 1)].studyLocusId; k = ((D.set == 0) & D.studyLocusId.isin(top1)).to_numpy(); q = ST["rates"]["first two studies, strongest signal of each protein"]; same("strongest signals", int(k.sum()), q["signals"]); cmp("strongest signals, wrong", mean(D, bad_call, k), q["wrong, %"]); cmp("strongest signals, difference", mean(D, bad_call, k) - mean(D, D.near != D.gene, k), q["difference"])
cmp("support, crude", mean(D, bad_call, s >= 4) - mean(D, bad_call, s <= 1), ST["strength"]["crude: four or more against at most one supporting cohort"]); q = ST["strength"]["tissues by support"]["strata"]["0"]; cmp("no support, one tissue", mean(D, bad_call, (s == 0) & (D.tis == 1)), q["wrong, %"][0]); cmp("no support, four or more tissues", mean(D, bad_call, (s == 0) & (D.tis >= 4)), q["wrong, %"][1])

I = R / "v149_mr_protocol"; A = pd.read_parquet(I / "assays.parquet"); T = pd.read_parquet(I / "smr_eqtlgen.parquet"); G2 = pd.read_parquet(I / "smr_gtex.parquet"); C = pd.read_parquet(I / "cand.parquet"); T["gene"], G2["gene"] = T.probeID.str[:15], G2.probeID.str[:15]; m = json.load(open(I / "smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]  # MR picks
cand = set(zip(C.study, C.assay, C.gene)); N = T[(T.p_SMR < .05 / m) & (T.p_HEIDI >= .01)]; N = N[[x in cand for x in zip(N.study, N.assay, N.gene)]].merge(pd.read_parquet(R / "v173_mr_steps/coloc.parquet")[["study", "assay", "probeID", "H4"]], on=["study", "assay", "probeID"], how="left"); h = G2[G2.p_SMR < .05]; pos = {k: set(np.sign(v)) for k, v in h.groupby(["study", "assay", "gene"]).b_SMR}; N["rep"] = [np.sign(b) in pos.get(k, ()) for b, k in zip(N.b_SMR, zip(N.study, N.assay, N.gene))]
x = N.sort_values(["p_SMR", "gene"]).drop_duplicates(["study", "assay"]).merge(A[["study", "assay", "gene", "cluster"]].rename(columns={"gene": "enc"}), on=["study", "assay"]); allc = np.unique(A.cluster); x["reg"] = np.searchsorted(allc, x.cluster); x["unit"] = x.enc


def share(x, y, k, n_reg):
    """As mean(), over all regions of the study, also those without a pick."""
    q = x[k]; w = (1 / q.groupby("unit").unit.transform("size")).to_numpy(); t, c = np.bincount(q.reg, w * y[k], n_reg), np.bincount(q.reg, w, n_reg); M = np.random.default_rng(8).multinomial(n_reg, np.ones(n_reg) / n_reg, 5000); return np.r_[100 * t.sum() / c.sum(), 100 * (M @ t) / (M @ c)]


for nm, k in (("colocalisation", N.H4 >= .8), ("replication in GTEx", N.rep)):
    kept = set(zip(N.study[k], N.assay[k])); d = np.array([(a, b) not in kept for a, b in zip(x.study, x.assay)], float); w_ = (x.gene != x.enc).to_numpy(); q = ST["mr"]["protein assays: " + nm]; same("MR " + nm, [int(w_.sum()), int((w_ & (d > 0)).sum()), int((~w_).sum()), int((~w_ & (d > 0)).sum())], [q["wrong"], q["wrong, set aside"], q["right"], q["right, set aside"]]); a, b = share(x, d, w_, len(allc)), share(x, d, ~w_, len(allc)); cmp(f"MR {nm} wrong", a, q["wrong picks set aside, %"]); cmp(f"MR {nm} right", b, q["right picks set aside, %"]); cmp(f"MR {nm} difference", a - b, q["difference"])

z = np.load(R / "v132_training_cost/unit_credit_xgb.npz", allow_pickle=True); U = pd.read_parquet(R / "v132_training_cost/units_l2g.parquet").iloc[z["unit"]].reset_index(drop=True); arms, ev = [str(a) for a in z["arms"]], [str(a) for a in z["ev"]]; U["reg"] = pd.factorize(U.cl)[0]; U["unit"] = np.arange(len(U)).astype(str)  # training mixture
for sh, arm in (("0", "LITTLE"), ("50", "MIX50"), ("75", "MIX75"), ("100", "QTL")):
    for nm, e, k in (("benchmark built from QTL calls", "own", U.type.isin(["EQTL", "SQTL", "PQTL"])), ("QTL-free labels", "real", U.type.isin(["BURDEN", "CRISPRI", "METAB"]))):
        y = z["E"][:, arms.index(arm), ev.index(e)].T; k = k.to_numpy() & np.isfinite(y).all(1); same(f"mixture {sh} {nm}, pairs and genes", [int(k.sum()), len(set(U.gene[k]))], [ST["mixture"][sh][nm]["gene and label pairs"], ST["mixture"][sh][nm]["genes"]]); cmp(f"mixture {sh} {nm}", mean(U, np.nan_to_num(y), k, n=2000), ST["mixture"][sh][nm])

z = np.load(R / "v132_training_cost/picks_all_loci_xgb_seeds.npz"); arm = {str(a): i for i, a in enumerate(z["arms"])}; pos = {str(v): i for i, v in enumerate(z["studyLocusId"])}; gn = z["gene"].astype(str); d = pd.read_parquet(R / "v132_training_cost/rows.parquet", columns=["studyLocusId", "chromosome", "position", "gene", "type", "body"]); d = d[d.studyLocusId.isin(pos) & d.type.isin(["EQTL", "SQTL", "PQTL", "BURDEN", "CRISPRI", "METAB"])].reset_index(drop=True); i = d.studyLocusId.map(pos).to_numpy()  # two models against the nearest gene
free = d.type.isin(["BURDEN", "CRISPRI", "METAB"]).to_numpy(); near = np.array([v if isinstance(v, str) else (v[0] if len(v) else "") for v in d.body]) == d.gene.to_numpy(str); nf = z["pick"].shape[0]
def credit(names): return np.stack([gn[z["start"][i] + z["pick"][f, [arm[n] for n in names], i]] == d.gene.to_numpy(str) for f in range(nf)], 1).astype(float)  # noqa: E704,E302
q1, q2 = credit(["QTL"] * len(d)) - near[:, None], credit([f"LITTLE_{t}" if k else "LITTLE_ALL" for t, k in zip(d.type, free)]) - near[:, None]
for nm, k in (("labels built from QTL calls", ~free), ("QTL-free labels", free)):
    e = d[k].reset_index(drop=True); e["reg"] = regions(e); e["unit"] = e.gene; o = np.ones(len(e), bool); cmp("QTL-derived minus nearest, " + nm, mean(e, q1[k], o, n=2000), ST["models"][nm]["trained on QTL-derived labels, minus nearest gene"]); cmp("QTL-free minus nearest, " + nm, mean(e, q2[k], o, n=2000), ST["models"][nm]["trained on QTL-free labels, minus nearest gene"])
zz = np.load(R / "v132_training_cost/data_l2g.npz", allow_pickle=True); fn = list(zz["feats"].astype(str)); lid = zz["sl"].astype(str); gz, xz, sz = zz["gene"].astype(str), zz["X"], zz["start"]; carry = {}
for q_ in ("eQtl", "sQtl", "pQtl"):
    hit_ = np.flatnonzero(xz[:, fn.index(q_ + "ColocH4Maximum")] >= .8)
    for a, b in zip(lid[np.searchsorted(sz, hit_, side="right") - 1], gz[hit_]):
        carry.setdefault(a, set()).add(b)
e = d[free].reset_index(drop=True); cr = [(q_ + near[:, None])[free] for q_ in (q1, q2)]; S_ = [carry.get(a, set()) for a in e.studyLocusId]; k = np.array([bool(s_) and g_ not in s_ for s_, g_ in zip(S_, e.gene)]); e["reg"] = regions(e); e["unit"] = e.gene  # loci where only a neighbour has a QTL
q = ST["models"]["QTL-free labels"]["only other genes have a QTL"]; same("loci where only other genes have a QTL", int(k.sum()), q["loci (rows)"]); cmp("only a neighbour has a QTL, QTL-trained", mean(e, cr[0], k), q["trained on QTL-derived labels, %"]); cmp("only a neighbour has a QTL, QTL-free-trained", mean(e, cr[1], k), q["trained on QTL-free labels, %"])
k = np.array([s_ == {g_} for s_, g_ in zip(S_, e.gene)]); q = ST["models"]["QTL-free labels"]["only the labelled gene has a QTL"]; same("loci where only the labelled gene has a QTL", int(k.sum()), q["loci (rows)"]); cmp("only the labelled gene has a QTL, difference", mean(e, cr[0] - cr[1], k), q["difference"])

P = pd.read_csv(R / "v174_label_panel/gwas_loci.tsv", sep="\t", dtype=str, keep_default_na=False); P = P[P.qtl_call_gene != ""].reset_index(drop=True); P["reg"], P["unit"] = pd.factorize(P.block)[0], P.qtl_free_gene; same("L2G loci", len(P), ST["shared"]["top-1 accuracy: all called genes share the credit"]["loci"]); pos = {v: k for k, v in enumerate(P.locus_id)}; T1 = np.full((2, 20, len(P)), "", object); RR = {}  # L2G at all loci with a call, from the raw scores
def put(K, sc):  # noqa: E302
    """Top gene and reciprocal rank of every candidate, 20 fits, with and without the QTL features; ties go to the nearer gene."""
    K = K[["id", "gene", "rank"]].reset_index(drop=True); u = K.id.isin(pos).to_numpy(); K = K[u].reset_index(drop=True); g = K.id.to_numpy()
    for a, f in enumerate(("FULL", "no_Q")):
        for j in range(20):
            v = np.asarray(sc[f][j], float)[u]; v = np.where(np.isfinite(v), np.round(v, 12), -9.0); o = np.lexsort((K["rank"], -v, g)); r = pd.Series(1, index=o).groupby(g[o]).cumsum().sort_index().to_numpy()
            for lid, ge, rk in zip(g, K.gene, r):
                RR[(a, j, lid, ge)] = 1 / rk
C1 = pd.read_parquet(R / "v139_gwas_same_loci/cand.parquet", columns=["id", "gene", "rank"]); several = pd.read_parquet(R / "v169_several_calls/loci.parquet", columns=["id", "set"]); newest = set(several.id[several.set == "N"]); older = set(several.id[several.set == "E"]) | set(pd.read_parquet(R / "v168_why_differ/old_loci.parquet", columns=["id"]).id); z = np.load(R / "v129_true_value/scores.npz"); ar = [str(a) for a in z["arms"]]
C1 = C1[C1.id.isin(older)].reset_index(drop=True); ii = pd.Series(np.arange(len(z["gene"])), index=pd.MultiIndex.from_arrays([z["sl"][z["code"]].astype(str), z["gene"].astype(str)])).reindex(pd.MultiIndex.from_frame(C1[["id", "gene"]])).to_numpy(); sc = {}
for f in ("FULL", "no_Q"):
    v = np.full((20, len(C1)), -np.inf); v[:, ~np.isnan(ii)] = z["scores"][ar.index(f)][:, ii[~np.isnan(ii)].astype(int)]; sc[f] = v
put(C1, sc); F1 = pd.read_parquet(R / "v169_several_calls/features26.parquet", columns=["id", "gene", "rank"]); z = np.load(R / "v169_several_calls/scores25.npz"); k = F1.id.isin(newest).to_numpy(); put(F1[k], {f: z[f][:, k] for f in ("FULL", "no_Q")})
F2 = pd.read_parquet(R / "v168_why_differ/features26.parquet", columns=["id", "gene", "rank"]); z = np.load(R / "v168_why_differ/scores25.npz"); k = (~F2.id.isin(older | newest)).to_numpy(); put(F2[k], {f: z[f][:, k] for f in ("FULL", "no_Q")})
for ms, h in (("top-1 accuracy", lambda v: float(v == 1)), ("reciprocal rank x 100", float)):
    c = lambda g_, l: np.array([h(RR.get((0, j, l, g_), 0)) - h(RR.get((1, j, l, g_), 0)) for j in range(20)])  # noqa: E731,B023
    B = np.stack([c(g_, l) for g_, l in zip(P.qtl_free_gene, P.locus_id)]); s1 = np.stack([c(g_, l) for g_, l in zip(P.qtl_call_gene, P.locus_id)]); s2 = np.stack([np.mean([c(g_, l) for g_ in x.split(";")], 0) for x, l in zip(P.all_called_genes, P.locus_id)]); al = np.ones(len(P), bool)
    for nm, a in (("the strongest call supplies the label", s1), ("all called genes share the credit", s2)):
        q = ST["shared"][f"{ms}: {nm}"]; cmp(f"L2G {ms}, {nm}", mean(P, a - B, al, n=2000), q["overstatement"]); cmp(f"L2G {ms}, {nm}, reported", mean(P, a, al, n=2000), q["reported"])
V = {"comparisons": n_cmp, "largest difference in an estimate": round(worst[0], 4), "largest difference in an interval end": round(worst[1], 2), "mismatches": bad, "VERIFIED": not bad, "values": OUTV}; json.dump(V, open(O / "verify.json", "w"), indent=1, default=str); print(json.dumps({k: v for k, v in V.items() if k != "values"}, indent=1, default=str)); sys.exit(bool(bad))
