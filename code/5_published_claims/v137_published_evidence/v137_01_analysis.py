"""v137_01 — Amendment 45: does the published value of an evidence type hold on labels that do not share that evidence?
Claim A (Mountjoy 2021, Table 1): average precision (AP) of the model that uses only molecular QTL colocalisation, 0.36, next to distance 0.62, pathogenicity 0.48, interaction 0.26, on 445 curated loci.
  Scores: the released single-evidence scores of L2G 22.09 (out of fold by chromosome). New labels: v129 panel under its strict rule, leads found in 22.09, genes of the 445 left out.
  Value V = AP - prevalence, both sets weighted to the published prevalence. Retention R = V(new) / V(published labels, same scores).
Claim B (Aragam 2022, Fig. 5a, Tables S30-S31): the eQTL predictor agrees with the 'most likely causal gene' (most votes of eight predictors, the eQTL being one) at 88 of 97 associations.
  Same quantity with the predictor's own vote removed from the consensus. Value V = agreement - agreement of random genes of the locus. Retention R = V(own vote removed) / V(as published).
Modes: --selftest, --counts (no score is compared with a new label), --gate (published labels only), default = gate, then outcome. Run with python -P. Writes results/v137_published_evidence/.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v137_published_evidence/ (F58); amendments named in its code: Amendment 45.
  Inputs from earlier results (paths written in this file or its imports): v129_true_value.
  Raw inputs named in this file or its imports: Data/aragam2022_supp/MOESM4.xlsx, Data/mountjoy2021_supp/41588_2021_945_MOESM2_ESM.xlsx, Data/otg_22_09/l2g.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/5_published_claims/v137_published_evidence/v137_01_analysis.py  (logged runtime 68 s, logs/v137/v137_01b.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/31_v137/v137_01_analysis.py
End of reproduction notes.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v137_published_evidence"; sys.path[:0] = [str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
GROUPS = ["distance", "pathogenicity", "molecularQTL", "interaction"]; PUB_AP = {"distance": 0.62, "pathogenicity": 0.48, "molecularQTL": 0.36, "interaction": 0.26, "full": 0.65}
PREV, NB, SEED, KEEP, TAU, TOL = 445 / (445 + 6515), 5000, 20261213, 2 / 3, 0.25, 0.05
COLS = {**{g: f"y_proba_logi_{g}" for g in GROUPS}, "full": "y_proba_full_model", "without_QTL": "y_proba_logo_molecularQTL"}
PRED = ["nearest", "wes", "monogenic", "drug_mr", "pav", "pops", "eqtl", "mouse"]
S30 = {"nearest": (208, 239), "wes": (20, 23), "monogenic": (56, 65), "drug_mr": (22, 28), "pav": (41, 47), "pops": (212, 239), "eqtl": (88, 97), "mouse": (113, 120)}


# ---------- statistics ----------
def wap(y, s, w):
    """Weighted average precision, tied scores taken together."""
    o = np.argsort(-s, kind="stable"); y, s, w = y[o], s[o], w[o]; tp, al = np.cumsum(w * y), np.cumsum(w); e = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]; tp, al = tp[e], al[e]; d = np.diff(np.r_[0, tp])
    k = al > 0; return float((d[k] * tp[k] / al[k]).sum() / tp[-1])


def reweight(y, w):
    p = (w * y).sum() / w.sum(); return np.where(y, w, w * p / (1 - p) * (1 - PREV) / PREV)


def word(lo, hi):
    """From the 95% interval of the retention R. Same words for both claims, fixed in Amendment 45."""
    if not np.isfinite(lo + hi):
        return "undecided"
    if lo >= KEEP:
        return "claim holds" + (", larger" if lo > 1 else ", somewhat smaller" if hi < 1 else "")
    if hi < KEEP:
        return "shrinks by more than a third"
    return "shrinks, size not settled" if hi < 1 else "undecided"


ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731


def boot(unit, nb, seed):
    u = np.unique(unit, return_inverse=True)[1]; n = u.max() + 1; r = np.random.default_rng(seed)
    for _ in range(nb):
        yield np.bincount(r.integers(n, size=n), minlength=n)[u].astype(float)


# ---------- claim A ----------
def gold():
    g = pd.read_excel(REPO / "Data/mountjoy2021_supp/41588_2021_945_MOESM2_ESM.xlsx", sheet_name="8-Gold-standard genes"); c = g["Chr (build 38)"].astype(str) + "_" + g["Pos (build 38)"].astype(str) + "_"
    return pd.DataFrame({"study": g["Study ID"].astype(str), "v1": c + g["Ref allele"].astype(str) + "_" + g["Alt allele"].astype(str), "v2": c + g["Alt allele"].astype(str) + "_" + g["Ref allele"].astype(str), "gene": g["Gene ID"], "cls": g["Gold-standard class"], "set": g["Gold-standard set"]})


def otg(pos):
    t = ds.dataset(REPO / "Data/otg_22_09/l2g").to_table(columns=["study_id", "chrom", "pos", "ref", "alt", "gene_id", *COLS.values()], filter=pc.field("pos").isin(pa.array(sorted(pos)))).to_pandas()
    t["lead"] = t.chrom.astype(str) + "_" + t.pos.astype(str) + "_" + t.ref + "_" + t.alt; return t.rename(columns={"study_id": "study", "gene_id": "geneId", **{v: k for k, v in COLS.items()}})


def panel():
    """v129 panel, rule of v129_02.design: CRISPRi or coincidental share of the trait <= tau; fine-mapped sets; one gene per credible set and trait."""
    import os
    P = pd.read_parquet(REPO / "results/v129_true_value/panel.parquet"); P = P[P.susie.astype(bool)].copy(); P["share"] = np.where(P.type == "crispri", 0.0, np.minimum(P.trait_chance.astype(float) / P.trait_labels.astype(float), 1))
    c = ds.dataset(os.environ.get("OT_2512", os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ot_25_12_l2g_prediction") + "/credible_set_25.12").to_table(columns=["studyLocusId", "variantId"], filter=pc.field("studyLocusId").isin(pa.array(sorted(set(P.id))))).to_pandas()
    P["lead"] = P.id.map(c.drop_duplicates("studyLocusId").set_index("studyLocusId").variantId); return P


def new_labels(G, tau=TAU, drop_gold=True):
    """One row per lead variant: label gene, type, the 22.09 study whose scores are used (same study if present, else first by name)."""
    P = panel(); P = P[P.share <= tau]; P = P[P.groupby(["id", "trait"]).gene.transform("nunique") == 1]
    if drop_gold:
        P = P[~P.gene.isin(set(G.gene))]
    P = P[P.groupby("lead").gene.transform("nunique") == 1]; t = otg({int(x.split("_")[1]) for x in P.lead}); t = t[t.lead.isin(set(P.lead))]; have = t[["lead", "study"]].drop_duplicates(); P = P[P.lead.isin(set(have.lead))]
    own = P[["lead", "studyId"]].drop_duplicates().merge(have, left_on=["lead", "studyId"], right_on=["lead", "study"]).sort_values("study").drop_duplicates("lead").set_index("lead").study; first = have.sort_values("study").drop_duplicates("lead").set_index("lead").study
    L = P.sort_values(["lead", "share", "type"]).drop_duplicates("lead")[["lead", "gene", "type", "share"]].reset_index(drop=True); L["types"] = L.lead.map(P.groupby("lead").type.agg(lambda x: "+".join(sorted(set(x))))); L["study"] = [own.get(k, first[k]) for k in L.lead]; L["same_study"] = L.lead.isin(own.index)
    x = t.merge(L[["lead", "study"]], on=["lead", "study"]); return L, x


def table(L, x):
    """Long table; loci whose label gene has no score are dropped (as for the published set)."""
    x = x.copy(); x["loc"] = x.study + "|" + x.lead; L = L.copy(); L["loc"] = L.study + "|" + L.lead; m = L.groupby("loc").gene.agg(set); x = x[x["loc"].isin(m.index)]; x["y"] = [g in m[k] for g, k in zip(x.geneId, x["loc"])]
    x = x[x.groupby("loc").y.transform("any")]; u = L.drop_duplicates("loc").set_index("loc"); x["unit"] = x["loc"].map(u.gene); x["type"] = x["loc"].map(u.type) if "type" in L else "gold"; x["cls"] = x["loc"].map(u.cls) if "cls" in L else ""; x["share"] = x["loc"].map(u.share) if "share" in L else 0.0
    return x.sort_values(["loc", "geneId"], ignore_index=True)


def published(G):
    t = otg({int(v.split("_")[1]) for v in G.v1}); have = set(zip(t.study, t.lead)); L = G.copy(); L["lead"] = [a if (s, a) in have else b if (s, b) in have else None for s, a, b in zip(L.study, L.v1, L.v2)]; L = L.dropna(subset=["lead"])
    return table(L, t.merge(L[["study", "lead"]].drop_duplicates(), on=["study", "lead"]))


def values(x, w, cols):
    y = x.y.to_numpy(bool); q = reweight(y, w); return {c: wap(y, x[c].to_numpy(float), q) - PREV for c in cols}


def sample(x, cols, seed, nb=NB, w0=None):
    w0 = np.ones(len(x)) if w0 is None else w0; e = values(x, w0, cols); B = pd.DataFrame([values(x, w0 * w, cols) for w in boot(x.unit.to_numpy(), nb, seed)]); return e, B


def compare(N, P, cols):
    (en, bn), (ep, bp) = N, P; r = {}
    for c in cols:
        v = (bn[c] / bp[c]).to_numpy(); r[c] = {"value_published_labels": ep[c], "ci_published": ci(bp[c]), "value_new": en[c], "ci_new": ci(bn[c]), "R": en[c] / ep[c], "ci": ci(v), "word": word(*ci(v))}
    if "distance" in cols and "molecularQTL" in cols:
        v = (bn.molecularQTL / bp.molecularQTL) / (bn.distance / bp.distance); r["QTL_relative_to_distance"] = {"R": r["molecularQTL"]["R"] / r["distance"]["R"], "ci": ci(v)}
        for nm, b, e in (("new", bn, en), ("published", bp, ep)):
            r[f"QTL_minus_distance_{nm}"] = {"est": e["molecularQTL"] - e["distance"], "ci": ci(b.molecularQTL - b.distance)}; r[f"QTL_minus_pathogenicity_{nm}"] = {"est": e["molecularQTL"] - e["pathogenicity"], "ci": ci(b.molecularQTL - b.pathogenicity)}
            r[f"order_{nm}"] = sorted(GROUPS, key=lambda c: -e[c])
    return r


def at_half(x):
    y = x.y.to_numpy(bool); return {c: {"TP": int((y & (x[c] > 0.5)).sum()), "FP": int((~y & (x[c] > 0.5)).sum()), "positives": int(y.sum())} for c in COLS}


# ---------- claim B ----------
def names(*cells):
    s = set()
    for c in cells:
        if isinstance(c, str):
            s |= {a.strip(" *\n") for a in re.split(r"[,;/]", re.sub(r"\([^)]*\)", "", c))}
    return {a for a in s if a and a not in ("-", "NA", "nan")}


def votes():
    f = REPO / "Data/aragam2022_supp/MOESM4.xlsx"; d = pd.read_excel(f, sheet_name="ST31", header=None).iloc[4:].reset_index(drop=True); d = d[d[7].notna()]; p = pd.read_excel(f, sheet_name="ST24", header=None); R = []
    for r in d.itertuples(index=False):
        R.append({"rsid": r[1], "chrom": str(r[2]).split(":")[0], "pos": int(re.split(r"[:_]", str(r[2]))[1]), "nearest": names(r[7]), "wes": names(r[8]), "monogenic": names(r[9]), "drug_mr": names(r[10]), "pav": names(r[11]), "pops": names(r[12], r[13]), "eqtl": names(r[14], r[15], r[16], r[17]), "mouse": names(r[18]), "published": names(r[19]), "n_published": r[20]})
    A = pd.DataFrame(R); h = p.index[p.apply(lambda r: r.astype(str).str.fullmatch("gene|Gene|gene_name|GeneSymbol|symbol", case=False).any(), axis=1)]; return A, p, h


def consensus(row, use, least=2):
    c = {}
    for k in use:
        for g in row[k]:
            c[g] = c.get(g, 0) + 1
    m = max(c.values(), default=0); return ({g for g, n in c.items() if n == m} if m >= least else set()), m


def agree(A, k, use):
    """Per association: 1/0 whether predictor k names a consensus gene; nan if k names none or there is no consensus."""
    T = [consensus(r, use)[0] for r in A.to_dict("records")]; return np.array([np.nan if not (q and t) else float(bool(q & t)) for q, t in zip(A[k], T)]), T


def chance(A, k, T, pool):
    """Probability that as many random genes of the locus as k names include a consensus gene."""
    o = []
    for q, t, p in zip(A[k], T, pool):
        n, m, s = len(p), len(t & p), len(q); o.append(np.nan if not (q and t) else 1 - float(np.prod([(n - m - i) / (n - i) for i in range(min(s, n))])) if n else np.nan)
    return np.array(o)


def blocks(A):
    """Associations less than 1 Mb apart on one chromosome, or with a shared published gene, form one unit."""
    o = A.assign(i=range(len(A))).sort_values(["chrom", "pos"]); lab, u, last = np.zeros(len(A), int), -1, (None, 0)
    for i, c, p in zip(o.i, o.chrom, o.pos):
        u += not (c == last[0] and p - last[1] < 1_000_000); lab[i] = u; last = (c, p)
    own = {}
    for i, t in enumerate(A.published):
        for g in t:
            if g in own and lab[own[g]] != lab[i]:
                lab[lab == lab[i]] = lab[own[g]]
            own.setdefault(g, i)
    return lab


def claim_b(A, pool, nb=NB, outcome=True):
    unit = blocks(A); r = {}; W = list(boot(unit, nb, SEED + 5)); mean = lambda v, w: float((w * np.nan_to_num(v)).sum() / max((w * np.isfinite(v)).sum(), 1e-9))  # noqa: E731
    for k in PRED:
        f, T = agree(A, k, PRED); cf = chance(A, k, T, pool); r[k] = {"agree": int(np.nansum(f)), "of": int(np.isfinite(f).sum()), "chance": mean(cf, np.ones(len(A)))}
        if outcome:
            l, U = agree(A, k, [p for p in PRED if p != k]); cl = chance(A, k, U, pool); one = np.ones(len(A)); R = lambda w: (mean(l, w) - mean(cl, w)) / d if (d := mean(f, w) - mean(cf, w)) else np.nan  # noqa: E731  (a rare predictor can be absent from a resample)
            b = [R(w) for w in W]; fixed = np.where(np.isfinite(f), np.nan_to_num(l), np.nan)
            r[k].update(own_vote_removed={"agree": int(np.nansum(l)), "of": int(np.isfinite(l).sum()), "chance": mean(cl, one), "share": mean(l, one), "ci": ci([mean(l, w) for w in W])}, share=mean(f, one), ci_share=ci([mean(f, w) for w in W]), R=R(one), ci=ci(b), word=word(*ci(b)),
                        fixed_denominator={"share": mean(fixed, one), "ci": ci([mean(fixed, w) for w in W])}, consensus_lost=int((np.isfinite(f) & ~np.isfinite(l)).sum()))
    return r


def pools(A, p):
    """Genes of each locus: PoPS table S24 (500 kb window), matched by variant, plus every gene named by a predictor."""
    j = [c for c in p if p[c].astype(str).isin(set(A.rsid)).sum() > 100]; gcol = [c for c in p if p[c].astype(str).isin({"APOB", "LDLR", "PCSK9", "SORT1"}).sum() >= 3]
    if not j or not gcol:
        raise RuntimeError("S24 columns not found")
    g = p.assign(v=p[j[0]].ffill().astype(str)).groupby("v")[gcol[0]].agg(lambda s: set(s.astype(str))); return [g.get(v, set()) | set().union(*[r[k] for k in PRED]) for v, r in zip(A.rsid, A.to_dict("records"))]


def false_vote(A, pool, n=200):
    """What the published agreement would be for the eQTL predictor if it named random genes of the locus (own vote still counted)."""
    rng = np.random.default_rng(SEED + 9); o = []
    for _ in range(n):
        X = A.copy(); X["eqtl"] = [set(rng.choice(sorted(p), min(len(q), len(p)), replace=False)) if q else set() for q, p in zip(A.eqtl, pool)]; o.append(np.nanmean(agree(X, "eqtl", PRED)[0]))
    return {"mean": float(np.mean(o)), "range95": ci(o)}


def gate(x, A):
    a = {c: wap(x.y.to_numpy(bool), x[c].to_numpy(float), np.ones(len(x))) for c in (*GROUPS, "full")}; same = [set(t) == set(c) for t, c in zip(A.published, agree(A, "eqtl", PRED)[1])]; b = {k: (int(np.nansum(agree(A, k, PRED)[0])), int(np.isfinite(agree(A, k, PRED)[0]).sum())) for k in PRED}
    return {"A": {"loci": int(x["loc"].nunique()), "positives": int(x.y.sum()), "negatives": int((~x.y).sum()), "ap": a, "published": PUB_AP, "max_diff": max(abs(a[c] - PUB_AP[c]) for c in a), "same_order": sorted(GROUPS, key=lambda c: -a[c]) == sorted(GROUPS, key=lambda c: -PUB_AP[c]), "at_half": at_half(x)},
            "B": {"associations": len(A), "same_gene": int(sum(same)), "counts": b, "published": S30, "eqtl_equal": b["eqtl"] == S30["eqtl"], "different": [A.rsid[i] for i, s in enumerate(same) if not s][:20]}}


def selftest():
    from sklearn.metrics import average_precision_score as sk
    r = np.random.default_rng(0); y, s, w = r.random(400) < 0.1, np.round(r.random(400), 1), r.random(400); assert abs(wap(y, s, w) - sk(y, s, sample_weight=w)) < 1e-9
    q = reweight(y, w); assert abs((q * y).sum() / q.sum() - PREV) < 1e-9
    assert [word(*c) for c in ((0.7, 1.2), (0.7, 0.9), (1.1, 1.4), (0.2, 0.6), (0.3, 0.9), (0.5, 1.3))] == ["claim holds", "claim holds, somewhat smaller", "claim holds, larger", "shrinks by more than a third", "shrinks, size not settled", "undecided"]
    A = pd.DataFrame([{"rsid": "a", "chrom": "1", "pos": 1, "published": {"X"}, **{k: set() for k in PRED}, "nearest": {"X"}, "eqtl": {"X"}}, {"rsid": "b", "chrom": "1", "pos": 5_000_000, "published": {"Y"}, **{k: set() for k in PRED}, "nearest": {"Y"}, "pops": {"Y"}, "eqtl": {"Z"}, "mouse": {"Z", "Y"}}])
    f, l = agree(A, "eqtl", PRED)[0], agree(A, "eqtl", [p for p in PRED if p != "eqtl"])[0]; assert list(f) == [1, 0] and np.isnan(l[0]) and l[1] == 0; assert names("MRAS (AOR, TIB)", "ESYT3 (AOR); B*") == {"MRAS", "ESYT3", "B"}
    assert abs(chance(A, "eqtl", [{"X"}, {"Y"}], [{"X", "Q", "R", "S"}, {"Y", "Z"}])[0] - 0.25) < 1e-12; assert len(set(blocks(A))) == 2; print("selftest passed")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    G = gold(); x = published(G); A, p, _ = votes(); A = A.reset_index(drop=True); pool = pools(A, p)
    if "--counts" in sys.argv:
        L, z = new_labels(G); n = table(L, z); W, zw = new_labels(G, 1.0); o = {"new_leads_in_22.09": len(L), "with_label_scored": int(n["loc"].nunique()), "genes": int(n.unit.nunique()), "by_type": {t: {"leads": int(g["loc"].nunique()), "genes": int(g.unit.nunique()), "mean_coincidental_share": round(float(g.drop_duplicates("loc").share.mean()), 3)} for t, g in n.groupby("type")},
            "candidates_per_locus": round(len(n) / n["loc"].nunique(), 1), "same_study": int(L.same_study.sum()), "unfiltered_leads": len(W), "published_loci": int(x["loc"].nunique()), "published_genes": int(x.unit.nunique()), "aragam_eqtl_and_consensus": int(np.isfinite(agree(A, "eqtl", PRED)[0]).sum()), "aragam_units": int(len(set(blocks(A)))), "genes_per_locus_S24": float(np.median([len(q) for q in pool]))}
        L.to_parquet(OUT / "labels_mountjoy.parquet", index=False); json.dump(o, open(OUT / "counts.json", "w"), indent=1); return print(json.dumps(o, indent=1))
    g = gate(x, A); g["A"]["within_limit"] = {c: abs(g["A"]["ap"][c] - PUB_AP[c]) <= TOL for c in PUB_AP}; g["A"]["all_within_limit"] = all(g["A"]["within_limit"].values()); g["A"]["run"] = bool(g["A"]["within_limit"]["molecularQTL"] and g["A"]["within_limit"]["distance"] and g["A"]["same_order"]); g["B"]["passed"] = bool(g["B"]["eqtl_equal"] or (abs(g["B"]["counts"]["eqtl"][0] - 88) <= 2 and abs(g["B"]["counts"]["eqtl"][1] - 97) <= 2 and g["B"]["same_gene"] >= 0.95 * len(A)))
    json.dump(g, open(OUT / "gate.json", "w"), indent=1); print(json.dumps(g, indent=1))
    if "--gate" in sys.argv:
        return None
    h = hashlib.sha256((OUT / "labels_mountjoy.parquet").read_bytes()).hexdigest(); R = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "labels_sha256": h, "n_boot": NB, "seed": SEED, "prevalence": PREV}
    if g["A"]["run"]:
        c = [*GROUPS, "full", "without_QTL"]; F = pd.read_parquet(OUT / "labels_mountjoy.parquet"); z = otg({int(v.split("_")[1]) for v in F.lead}).merge(F[["lead", "study"]], on=["lead", "study"]); n = table(F, z); P = sample(x, c, SEED); N = sample(n, c, SEED + 1); a = {"primary": compare(N, P, c)}
        for c_ in GROUPS:
            if not g["A"]["within_limit"][c_]:
                a["primary"][c_]["word"] = "none: published value not reproduced within 0.05"
        cs = float(n.drop_duplicates("loc").share.mean()); q = a["primary"]["molecularQTL"]; a["coincidental_share_upper"] = cs; a["primary_if_upper_share"] = {"R": q["R"] / (1 - cs), "ci": [v / (1 - cs) for v in q["ci"]], "word": word(*[v / (1 - cs) for v in q["ci"]])}; a["at_half_new"] = at_half(n); a["size"] = {"loci": int(n["loc"].nunique()), "genes": int(n.unit.nunique())}
        a["value_of_adding_QTL"] = {k: {"est": e["full"] - e["without_QTL"], "ci": ci(b.full - b.without_QTL)} for k, (e, b) in (("published", P), ("new", N))}
        a["by_type"] = {t: compare(sample(n[n.type == t].reset_index(drop=True), GROUPS, SEED + 2, 2000), (P[0], P[1].iloc[:2000].reset_index(drop=True)), GROUPS) | {"loci": int((n.type == t).groupby(n["loc"]).any().sum())} for t in sorted(set(n.type))}
        once = lambda d: 1 / d.unit.map(d.drop_duplicates("loc").unit.value_counts()).to_numpy(float)  # noqa: E731
        a["gene_once"] = compare(sample(n, GROUPS, SEED + 3, 2000, once(n)), sample(x, GROUPS, SEED + 4, 2000, once(x)), GROUPS)
        for nm, kw in (("without_filter", {"tau": 1.0}), ("gold_genes_kept", {"drop_gold": False})):
            a[nm] = compare(sample(table(*new_labels(G, **kw)), GROUPS, SEED + 6, 2000), (P[0], P[1].iloc[:2000].reset_index(drop=True)), GROUPS)
        ob = x.cls.astype(str).str.contains("observational"); a["published_by_class"] = {k: {"loci": int(d["loc"].nunique()), **{c_: {"V": e[c_], "ci": ci(b[c_])} for c_ in GROUPS}} for k, d in (("functional observational", x[ob]), ("other classes", x[~ob])) for e, b in [sample(d.reset_index(drop=True), GROUPS, SEED + 7, 2000)]}
        R["A"] = a
    if g["B"]["passed"]:
        b = {"primary": claim_b(A, pool), "random_eqtl_vote": false_vote(A, pool)}; D = ["wes", "monogenic", "mouse"]; T = []
        for r in A.to_dict("records"):  # labels from rare variants, monogenic disease and mouse knock-outs only
            T.append(consensus(r, D, 1)[0])
        v = np.array([np.nan if not (q and t) else float(bool(q & t)) for q, t in zip(A.eqtl, T)]); c_ = chance(A, "eqtl", T, pool); W = list(boot(blocks(A), NB, SEED + 8)); m = lambda q, w: float((w * np.nan_to_num(q)).sum() / max((w * np.isfinite(q)).sum(), 1e-9))  # noqa: E731
        near = np.array([np.nan if not (q and t) else float(bool(nn & t)) for q, t, nn in zip(A.eqtl, T, A.nearest)]); b["direct_labels"] = {"of": int(np.isfinite(v).sum()), "eqtl": m(v, np.ones(len(A))), "ci": ci([m(v, w) for w in W]), "chance": m(c_, np.ones(len(A))), "nearest_same_loci": m(near, np.ones(len(A))), "ci_nearest": ci([m(near, w) for w in W])}
        R["B"] = b
    json.dump(R, open(OUT / "analysis.json", "w"), indent=1, default=float); print("written")


if __name__ == "__main__":
    main()
