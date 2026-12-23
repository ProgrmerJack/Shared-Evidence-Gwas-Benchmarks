"""v149_03 — Amendment 57, registered analysis: how often does the eQTL Mendelian-randomisation protocol of drug-target papers (eQTLGen instrument, SMR, HEIDI, "replication" in GTEx)
name a gene that does NOT encode the protein, at cis-pQTL signals whose gene is known (Sun 2018 SomaScan; EPIC-Norfolk Olink)?
P1 = share of nominated genes that are not the encoding gene (each encoding gene weight 1 over both studies; gene-cluster bootstrap, 5,000 draws).
P2 = D = 0.5 W_nom - W_rep + 0.5 W_near, i.e. the drop in the wrong share brought by GTEx replication minus half of the gap between the protocol and the nearest-gene rule at the
     index signal of the same assays. Words fixed in Amendment 57. Writes results/v149_mr_protocol/analysis.json;
--dry = rehearsal with random truth genes, written to data_cache/v149_mr_protocol/dry_analysis.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v149_mr_protocol/ (F74); amendments named in its code: Amendment 57.
  Inputs: results/v149_mr_protocol/{assays,signals,cand,smr_eqtlgen,smr_gtex}.parquet, smr_genomewide_m.json; Data/reference/ensg_to_symbol.tsv.
  Run: code/4_consequences/v149_mr_protocol/run_after.sh (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent)); from v149_02_counts import OUT, REPO, RULES, Boot, ci, load, nominate, replicated  # noqa: E402

PRIMARY = next(iter(RULES)); DRY = "--dry" in sys.argv


def w_p1(v):
    lo, hi = v["ci95"]; return "the protocol names the wrong gene often" if v["est"] >= 15 and lo >= 10 else "the protocol rarely names the wrong gene" if hi < 10 else "not settled"


def w_p2(d, gap):
    lo, hi = d["ci95"]; w = "replication does not protect (it closes less than half of the gap to the nearest-gene rule)" if hi < 0 else "replication protects (it closes at least half of the gap to the nearest-gene rule)" if lo > 0 else "undecided"
    return w + ("" if gap["ci95"][0] > 0 else "; NOTE: the gap itself is not shown (its interval reaches 0 or below)")


def w_cmp(d):
    lo, hi = d["ci95"]; return "wrong more often than the nearest gene" if lo > 0 else "wrong less often than the nearest gene" if hi < 0 else "not distinguishable from the nearest gene"


def block(B, N, A, G, near_all, S, rep=True):
    """All statistics of one set of nominations N (rows: study, assay, probe, egene, cluster, wrong)."""
    o = {"pairs": len(N), "assays": int(N.groupby(["study", "assay"]).ngroups), "encoding_genes": int(N.egene.nunique()), "clusters": int(N.cluster.nunique())}
    if not len(N):
        return o
    wn = B.share(N.egene, N.cluster, N.wrong); o["W_nom (P1)"] = ci(wn)
    a = N[["study", "assay"]].drop_duplicates().merge(A, on=["study", "assay"]); a["nw"] = a.nearest_index != a.gene; wq = B.share(a.gene, a.cluster, a.nw); o["W_near, index signal of the same assays"] = ci(wq)
    s = S[S.assay.isin(set(a.assay))].merge(a[["study", "assay"]], on=["study", "assay"]); s["nw"] = s.studyLocusId.map(near_all) != s.gene; o["W_near, all signals of the same assays"] = ci(B.share(s.gene, s.cluster, s.nw))
    o["gap W_nom - W_near"] = ci(wn - wq)
    if not rep:
        o["replication"] = "not run for this rule (GTEx runs cover the genes of the other rules only)"; return o
    r = replicated(N, G); o["replicated pairs"] = int(r.sum())
    if r.any():
        wr = B.share(N.egene[r], N.cluster[r], N.wrong[r]); o["W_rep"] = ci(wr); o["replication drop W_nom - W_rep"] = ci(wn - wr); d = ci(0.5 * wn - wr + 0.5 * wq); o["P2 D = 0.5 W_nom - W_rep + 0.5 W_near"] = d; o["P2 word"] = w_p2(d, o["gap W_nom - W_near"])
        ar = N[r][["study", "assay"]].drop_duplicates().merge(A, on=["study", "assay"]); wqr = B.share(ar.gene, ar.cluster, ar.nearest_index != ar.gene); o["W_near at assays with a replicated nomination"] = ci(wqr); o["W_rep - W_near there"] = ci(wr - wqr); o["replicated vs nearest gene"] = w_cmp(o["W_rep - W_near there"])
    for nm, k in (("strict replication (P < 0.05/49, same sign)", replicated(N, G, strict=True)), ("replication in GTEx whole blood only", replicated(N, G, tissue="Whole_Blood"))):
        o[f"W_rep, {nm}"] = ci(B.share(N.egene[k], N.cluster[k], N.wrong[k])) if k.any() else None; o[f"pairs, {nm}"] = int(k.sum())
    g = N.groupby(["study", "assay"]); aa = pd.DataFrame({"any_wrong": g.wrong.any(), "true_named": g.wrong.apply(lambda x: (~x).any()), "egene": g.egene.first(), "cluster": g.cluster.first()}).reset_index()
    o["assays where at least one wrong gene is nominated"] = ci(B.share(aa.egene, aa.cluster, aa.any_wrong)); o["assays where the encoding gene is nominated"] = ci(B.share(aa.egene, aa.cluster, aa.true_named)); o["wrong pairs"] = int(N.wrong.sum())
    return o


def main():
    A, K, T, G, m = load(); S = pd.read_parquet(OUT / "signals.parquet"); B = Boot(A.cluster.unique()); near_all = K[K["rank"] == 0].set_index("studyLocusId").gene
    if DRY:  # rehearsal: the encoding gene replaced by a random candidate of the index signal; written to data_cache only
        rng = np.random.default_rng(1); pick = K.groupby("studyLocusId").gene.apply(lambda g: g.iloc[rng.integers(len(g))]); A["gene"] = A.index_signal.map(pick); S["gene"] = S.study.str.cat(S.assay, "|").map(A.set_index(A.study.str.cat(A.assay, "|")).gene)
    ai = A.set_index(["study", "assay"]); para = set(K.study[K.para] + "|" + K.assay[K.para] + "|" + K.gene[K.para]); cod = S.set_index("studyLocusId").cod_true
    sym = pd.read_csv(REPO / "Data/reference/ensg_to_symbol.tsv", sep="\t").drop_duplicates("ensg").set_index("ensg").symbol

    def prep(N):
        N = N.copy(); N["egene"] = [ai.gene[(s, a)] for s, a in zip(N.study, N.assay)]; N["cluster"] = [ai.cluster[(s, a)] for s, a in zip(N.study, N.assay)]; N["wrong"] = N.probe != N.egene
        N["near"] = [ai.nearest_index[(s, a)] for s, a in zip(N.study, N.assay)]; N["idx"] = [ai.index_signal[(s, a)] for s, a in zip(N.study, N.assay)]; return N.reset_index(drop=True)
    R = {"registration": "Amendment 57", "m_genomewide": m, "bootstrap": "5,000 draws of gene clusters (blocks of leads within 1 Mb, joined by shared encoding genes); every encoding gene weight 1 within a set"}
    N = prep(nominate(T, m, PRIMARY)); P = block(B, N, A, G, near_all, S); P["P1 word"] = w_p1(P["W_nom (P1)"]); R["PRIMARY"] = P
    sec = {}
    q = N[N.probe != N.near]; sec["nominated gene is not the nearest gene of the index signal"] = {"pairs": len(q), "W": ci(B.share(q.egene, q.cluster, q.wrong)) if len(q) else None}
    q = N[N.probe == N.near]; sec["nominated gene is the nearest gene of the index signal"] = {"pairs": len(q), "W": ci(B.share(q.egene, q.cluster, q.wrong)) if len(q) else None}
    for st in ("Sun_2018", "EPIC"):
        sec[f"study {st}"] = block(B, N[N.study == st].reset_index(drop=True), A, G, near_all, S)
    k = N.idx.map(cod).le(0.01) & ~(N.study + "|" + N.assay + "|" + N.probe).isin(para); sec["strict truth: no altering variant in the encoding gene at the index signal, nominated gene not a paralogue"] = block(B, N[k].reset_index(drop=True), A, G, near_all, S)
    sec["Sun 2018, genes not in F57"] = block(B, N[(N.study == "Sun_2018") & ~N.egene.isin(set(S.gene[S.seen_F57]))].reset_index(drop=True), A, G, near_all, S)
    for rule in list(RULES)[1:]:
        sec[f"rule: {rule}"] = block(B, prep(nominate(T, m, rule)), A, G, near_all, S, rep=RULES[rule][0] != "nominal")
    R["SECONDARY"] = sec
    tested = T[["study", "assay", "probe"]].merge(A[["study", "assay", "gene"]], on=["study", "assay"]); tt = tested[tested.probe == tested.gene][["study", "assay"]].drop_duplicates()
    R["CONTEXT"] = {"assays tested by SMR": int(T.groupby(["study", "assay"]).ngroups), "assays whose encoding gene has an eQTLGen instrument there (P < 5e-8)": len(tt),
                    "nominated pairs whose gene symbol equals the encoding gene's symbol but whose Ensembl id differs": int(((N.probe.map(sym) == N.egene.map(sym)) & N.wrong & N.probe.map(sym).notna()).sum())}
    json.dump(R, open(REPO / "data_cache/v149_mr_protocol/dry_analysis.json" if DRY else OUT / "analysis.json", "w"), indent=1); p = R["PRIMARY"]
    print(json.dumps({k: p[k] for k in ("pairs", "assays", "encoding_genes", "W_nom (P1)", "P1 word", "W_near, index signal of the same assays", "gap W_nom - W_near", "W_rep", "replication drop W_nom - W_rep", "P2 D = 0.5 W_nom - W_rep + 0.5 W_near", "P2 word") if k in p}, indent=1))


if __name__ == "__main__":
    main()
