"""v149_07 — one gene per assay: the Mendelian-randomisation protocol's best gene against the nearest gene, at the same assays.

At every assay where the protocol nominates at least one gene (primary rule of v149), the protocol's pick is the nominated gene
with the smallest P_SMR (ties: smallest P_HEIDI-passing probe id, for a stable order) and the comparator is the gene nearest
the assay's index signal. Both name exactly one gene per assay, so the comparison has the same unit and the same follow-up
budget. Wrong = not the encoding gene. Each encoding gene has weight 1; intervals from the gene-cluster bootstrap of v149
(paired: the same draws for both rules). Also: the same at assays whose nomination replicates in GTEx (pick = best replicated
gene), and the disagreement table (assays where the two picks differ: which one is the encoding gene). Post hoc (after F79):
the same at assays whose encoding gene was tested by SMR, as in v149_06.
Writes results/v149_mr_protocol/one_pick.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v149_mr_protocol/ (F77).
  Inputs: results/v149_mr_protocol/{assays,cand,smr_eqtlgen,smr_gtex}.parquet, smr_genomewide_m.json.
  Run: code/4_consequences/v149_mr_protocol/v149_07_one_pick.py (memory cap 5 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent)); from v149_02_counts import OUT, RULES, Boot, ci, load, nominate, replicated  # noqa: E402


def word(d):
    lo, hi = d["ci95"]; return "the protocol's pick is wrong more often than the nearest gene" if lo > 0 else "the protocol's pick is wrong less often than the nearest gene" if hi < 0 else "not distinguishable from the nearest gene"


def compare(B, P, label):
    """P: one row per assay with egene, cluster, pick, near."""
    P = P.copy(); P["w_pick"] = P.pick != P.egene; P["w_near"] = P.near != P.egene
    wp, wn = B.share(P.egene, P.cluster, P.w_pick), B.share(P.egene, P.cluster, P.w_near)
    d = P[P.pick != P.near]
    o = {"set": label, "assays": len(P), "encoding_genes": int(P.egene.nunique()), "clusters": int(P.cluster.nunique()),
         "W pick (protocol's best gene)": ci(wp), "W nearest gene": ci(wn), "difference pick - nearest": ci(wp - wn),
         "assays where the two picks differ": len(d),
         "of these: protocol right, nearest wrong": int(((d.pick == d.egene) & (d.near != d.egene)).sum()),
         "of these: nearest right, protocol wrong": int(((d.near == d.egene) & (d.pick != d.egene)).sum()),
         "of these: both wrong": int(((d.pick != d.egene) & (d.near != d.egene)).sum())}
    if len(d):
        o["where they differ: W pick"] = ci(B.share(d.egene, d.cluster, d.pick != d.egene)); o["where they differ: W nearest"] = ci(B.share(d.egene, d.cluster, d.near != d.egene))
    o["word"] = word(o["difference pick - nearest"])
    return o


def main():
    A, K, T, G, m = load(); B = Boot(A.cluster.unique()); ai = A.set_index(["study", "assay"])
    N = nominate(T, m, next(iter(RULES))).reset_index(drop=True)
    N["rep"] = replicated(N, G)

    def picks(N):
        P = N.sort_values(["study", "assay", "p_SMR", "probe"]).groupby(["study", "assay"], as_index=False).first()[["study", "assay", "probe"]].rename(columns={"probe": "pick"})
        for c, k in (("egene", "gene"), ("cluster", "cluster"), ("near", "nearest_index")):
            P[c] = [ai[k][(s, a)] for s, a in zip(P.study, P.assay)]
        return P

    o = {"rule": next(iter(RULES)), "m_genomewide": m, "pick": "nominated gene with the smallest P_SMR at the assay",
         "ALL NOMINATED ASSAYS": compare(B, picks(N), "assays with at least one nomination"),
         "REPLICATED": compare(B, picks(N[N.rep]), "assays with at least one nomination replicated in GTEx; pick = best replicated gene")}
    for st in ("Sun_2018", "EPIC"):
        o[f"study {st}"] = compare(B, picks(N[N.study == st]), st)
    tested = T[["study", "assay", "probe"]].merge(A[["study", "assay", "gene"]], on=["study", "assay"])
    inst = set(map(tuple, tested[tested.probe == tested.gene][["study", "assay"]].drop_duplicates().values))  # as v149_06
    k = np.array([(s, a) in inst for s, a in zip(N.study, N.assay)])
    o["ENCODING GENE TESTED (post hoc, after F79)"] = compare(B, picks(N[k]), "assays whose encoding gene was tested by SMR (has an eQTLGen instrument there)")
    json.dump(o, open(OUT / "one_pick.json", "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
