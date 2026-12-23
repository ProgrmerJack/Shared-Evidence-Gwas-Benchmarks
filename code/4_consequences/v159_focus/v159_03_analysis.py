"""v159_03 — does FOCUS pick the encoding gene more often than the eQTL Mendelian-randomisation protocol and the nearest gene, at the same cis-pQTL assays?

Definitions fixed before any FOCUS output was seen:
  FOCUS pick = the candidate gene with the highest PIP in the assay's FOCUS output (candidates = the protein-coding genes with TSS within 500 kb of a lead of the
    assay, as for the MR protocol in v149; the null model is never picked; ties: larger |TWAS z|, then the smaller Ensembl id). FOCUS's gene ids lose their
    version suffix before matching.
  Silent = the null model has the highest PIP of all rows of the output, or no candidate gene has a model in the output, or FOCUS gave no output (region
    skipped: no outcome SNP with P < 5e-8, no overlapping weights). PRIMARY: silent assays take the nearest gene; SECONDARY: silent assays are left out.
  Comparators at the same assays: the nearest gene of the index signal; the MR protocol's one pick (v149_07: nominated gene with the smallest P_SMR); the
    single-gene GTEx colocalisation call of the index signal where there is one (v136 for Sun 2018, v138 for EPIC; F61's calls).
  Wrong = not the encoding gene; every encoding gene weight 1; 95% intervals from the gene-cluster bootstrap of v149 (5,000 draws, the same draws for both rules).
  Words: 'FOCUS errs less than <comparator>' (interval of FOCUS minus comparator below 0), 'errs more' (above 0), 'not distinguishable' (interval covers 0).
  Sets: PRIMARY = the 311 assays nominated by v149's primary rule, blood database. Secondary: the same with the liver-first database; all assays tested by SMR
    (MR protocol's pick there = its pick where it nominates, else the nearest gene: labelled so); assays whose encoding gene had a FOCUS model at the region
    (the analogue of "tested" in F77); by study.
Writes results/v159_focus/analysis.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v159_focus/.
  Inputs: results/v159_focus/focus_{nominated,tested,liver}.parquet, db_genes.parquet; results/v149_mr_protocol/{assays,cand,smr_eqtlgen,smr_gtex}.parquet,
  smr_genomewide_m.json; results/v136_real_errors/calls.parquet, results/v138_replication/calls.parquet.
  Run: code/4_consequences/v159_focus/v159_03_analysis.py (memory cap 5 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v149_mr_protocol")); from v149_02_counts import RULES, Boot, ci, load, nominate  # noqa: E402

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v159_focus"


def word(d, comp):
    lo, hi = d["ci95"]; return f"FOCUS errs less than {comp}" if hi < 0 else f"FOCUS errs more than {comp}" if lo > 0 else f"not distinguishable from {comp}"


def focus_picks(F, A, K):
    """One row per assay of A: FOCUS pick (or None), why silent, PIPs, whether the encoding gene had a model."""
    cand = K.groupby(["study", "assay"]).gene.apply(set).to_dict(); F = F.copy(); F["gene"] = F.ens_gene_id.astype(str).str.replace(r"\.\d+$", "", regex=True)
    F["az"] = F.twas_z_pop1.abs(); by = dict(tuple(F.groupby(["study", "assay"]))); o = []
    for r in A.itertuples(index=False):
        g = by.get((r.study, r.assay)); d = {"study": r.study, "assay": r.assay, "focus": None, "why": None, "pip": np.nan, "null_pip": np.nan, "pick_in_cs": False, "tie": False, "egene_model": False, "egene_pip": np.nan, "egene_in_cs": False, "n_models": 0}
        if g is None:
            d["why"] = "no FOCUS output"; o.append(d); continue
        nul = g[g.ens_gene_id == "NULL.MODEL"]; gg = g[g.ens_gene_id != "NULL.MODEL"]; d["n_models"] = len(gg); d["null_pip"] = float(nul.pips_pop1.iloc[0]) if len(nul) else np.nan
        e = gg[gg.gene == r.gene]
        if len(e):
            d.update({"egene_model": True, "egene_pip": float(e.pips_pop1.max()), "egene_in_cs": bool((e.in_cred_set_pop1 == 1).any())})
        c = gg[gg.gene.isin(cand.get((r.study, r.assay), set()))].sort_values(["pips_pop1", "az", "gene"], ascending=[False, False, True])
        if len(nul) and (len(gg) == 0 or d["null_pip"] >= gg.pips_pop1.max()):
            d["why"] = "null model has the highest PIP"
        elif len(c) == 0:
            d["why"] = "no candidate gene has a model"
        else:
            d.update({"focus": c.gene.iloc[0], "pip": float(c.pips_pop1.iloc[0]), "pick_in_cs": bool(c.in_cred_set_pop1.iloc[0] == 1), "tie": bool(len(c) > 1 and c.pips_pop1.iloc[1] == c.pips_pop1.iloc[0])})
        o.append(d)
    return pd.DataFrame(o)


def compare(B, P, a, b, la, lb):
    """Paired comparison of rule a against rule b at the rows of P (one per assay, columns egene, cluster, a, b)."""
    if len(P) == 0:
        return {"assays": 0}
    wa, wb = B.share(P.egene, P.cluster, P[a] != P.egene), B.share(P.egene, P.cluster, P[b] != P.egene); d = P[P[a] != P[b]]; dif = ci(wa - wb)
    return {"assays": len(P), "encoding_genes": int(P.egene.nunique()), "clusters": int(P.cluster.nunique()), f"W {la}": ci(wa), f"W {lb}": ci(wb), f"difference {la} - {lb}": dif,
            "assays where the two picks differ": len(d), f"of these: {la} right, {lb} wrong": int((d[a] == d.egene).sum()), f"of these: {lb} right, {la} wrong": int((d[b] == d.egene).sum()),
            "of these: both wrong": int(((d[a] != d.egene) & (d[b] != d.egene)).sum()), "word": word(dif, lb)}


def block(B, P, label):
    """All comparisons of one set. P has egene, cluster, near, mr (may be None), gtex (may be None), focus (None = silent)."""
    P = P.copy(); P["focus_f"] = P.focus.where(P.focus.notna(), P.near); S = P[P.focus.notna()]
    o = {"set": label, "assays": len(P), "FOCUS silent": int(P.focus.isna().sum()), "silent by reason": P.why.value_counts().to_dict(),
         "encoding gene had a FOCUS model at the region": int(P.egene_model.sum()), "encoding gene in the database": int(P.egene_in_db.sum()),
         "encoding gene in FOCUS's 90% credible set": int(P.egene_in_cs.sum()), "FOCUS pick in its 90% credible set": int(P.pick_in_cs.sum()),
         "FOCUS pick with PIP below the null model's (not silent: a non-candidate gene ranks above the null)": int((P.focus.notna() & (P.pip < P.null_pip)).sum()),
         "FOCUS pick tied in printed PIP (3 digits) with another candidate (broken by |TWAS z|)": int(P.tie.sum())}
    o["PRIMARY (silent -> nearest gene): FOCUS vs nearest gene"] = compare(B, P, "focus_f", "near", "FOCUS", "the nearest gene")
    o["SECONDARY (silent left out): FOCUS vs nearest gene"] = compare(B, S, "focus", "near", "FOCUS", "the nearest gene")
    if P.mr.notna().all():
        o["PRIMARY (silent -> nearest gene): FOCUS vs MR protocol's pick"] = compare(B, P, "focus_f", "mr", "FOCUS", "the MR protocol's pick")
        o["SECONDARY (silent left out): FOCUS vs MR protocol's pick"] = compare(B, S, "focus", "mr", "FOCUS", "the MR protocol's pick")
    else:
        Q = P.assign(mr_f=P.mr.where(P.mr.notna(), P.near))
        o["FOCUS (silent -> nearest) vs MR protocol's pick (no nomination -> nearest gene)"] = compare(B, Q, "focus_f", "mr_f", "FOCUS", "the MR protocol's pick (filled)")
    g = P[P.gtex.notna()]
    o["at assays with a single GTEx colocalisation call: FOCUS (silent -> nearest) vs GTEx call"] = compare(B, g, "focus_f", "gtex", "FOCUS", "the GTEx colocalisation call")
    o["at assays with a single GTEx colocalisation call: FOCUS (silent left out) vs GTEx call"] = compare(B, g[g.focus.notna()], "focus", "gtex", "FOCUS", "the GTEx colocalisation call")
    return o


def main():
    A, K, T, G, m = load(); B = Boot(A.cluster.unique()); N = nominate(T, m, next(iter(RULES)))
    mr = N.sort_values(["study", "assay", "p_SMR", "probe"]).groupby(["study", "assay"]).probe.first()  # v149_07's pick
    calls = pd.concat([pd.read_parquet(REPO / "results/v136_real_errors/calls.parquet"), pd.read_parquet(REPO / "results/v138_replication/calls.parquet")], ignore_index=True)
    gt = calls[(calls.source_e == "gtex") & calls.single].drop_duplicates("studyLocusId").set_index("studyLocusId").called
    D = pd.read_parquet(OUT / "db_genes.parquet"); tested = set(zip(T.study, T.assay)); nom = set(mr.index)
    A = A.assign(egene=A.gene, near=A.nearest_index, mr=[mr.get((s, a)) for s, a in zip(A.study, A.assay)], gtex=A.index_signal.map(gt))

    def prep(mode, keep):
        F = pd.read_parquet(OUT / f"focus_{mode}.parquet"); a = A[[(s, x) in keep for s, x in zip(A.study, A.assay)]].reset_index(drop=True)
        P = focus_picks(F, a, K).merge(a, on=["study", "assay"]); db = set(D.gene[D.db == ("blood_liver" if mode == "liver" else "blood")]); P["egene_in_db"] = P.egene.isin(db); return P

    Pn = prep("nominated", nom); o = {"PRIMARY: nominated assays, blood database": block(B, Pn, "assays nominated by the MR protocol (v149 primary rule); FOCUS with blood weights")}
    for st in ("Sun_2018", "EPIC"):
        o[f"study {st}"] = block(B, Pn[Pn.study == st], st)
    o["encoding gene had a FOCUS model at the region (analogue of 'tested')"] = block(B, Pn[Pn.egene_model], "nominated assays whose encoding gene had a FOCUS model")
    if (OUT / "focus_liver.parquet").exists():
        o["SECONDARY: nominated assays, liver-first database"] = block(B, prep("liver", nom), "nominated assays; FOCUS with liver weights first, blood as proxy")
    if (OUT / "focus_tested.parquet").exists():
        Pt = prep("tested", tested); o["SECONDARY: all assays tested by SMR, blood database"] = block(B, Pt, "all assays tested by SMR (MR pick only where it nominates)")
    json.dump(o, open(OUT / "analysis.json", "w"), indent=1, default=str); print(json.dumps(o, indent=1, default=str))


if __name__ == "__main__":
    main()
