"""v162_04 — one best gene of the Mendelian-randomisation protocol with 49 GTEx v8 tissues as exposure against the nearest gene, at disease and trait GWAS loci whose gene is known without QTL evidence.
The design (labels, nomination rule, tested, contrasts, secondary rows, words) is the one fixed in v162_03_forecast.py; forecast.json must exist. Picks and the contrast are v153_04's functions
(picks, one_pick; v149 Boot, 5,000 draws of clusters, each labelled gene weight 1 within a set), the protein assays use v149_07's compare.
Writes results/v162_disease_mr_gtex/{analysis.json, picks.parquet, nominations.parquet}; --dry = rehearsal with every label replaced by a random candidate, written to data_cache only. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v162_disease_mr_gtex/.
  Inputs: as v162_03; results/v162_disease_mr_gtex/forecast.json; results/v149_mr_protocol/one_pick.json; code of v153_04 and v149_07.
  Run: code/4_consequences/v162_disease_mr_gtex/run_build.sh analysis (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent)); from v162_03_forecast import OUT, REPO, V149_RES, heidi_share, load, nominate, protein  # noqa: E402
from v149_02_counts import Boot, ci  # noqa: E402
from v149_07_one_pick import compare  # noqa: E402
from v153_04_analysis import one_pick, picks  # noqa: E402

DRY = "--dry" in sys.argv; CACHE = REPO / "data_cache/v162_disease_mr_gtex"
A_, B_ = "(a) all loci with a nomination", "(b) loci whose labelled gene was tested"


def hw(o):
    lo, hi = o["difference pick - nearest"]["ci95"]; return round((hi - lo) / 2, 2)


def row(B, L, S, N, lab, keep=None):
    """Both contrasts for one label column and one set of nominated rows N (locus, gene, tissue); S = all SMR rows, for 'tested'."""
    q = L[L[lab].notna()]; q = q if keep is None else q[keep.reindex(q.index)]; n = N[N.id.isin(set(q.id))]; y = S.loc[S.id.isin(set(q.id)), ["id", "probe"]].drop_duplicates().merge(q[["id", lab]], on="id"); tested = set(y.id[y.probe == y[lab]])
    g = n.drop_duplicates(["id", "probe"]).merge(q[["id", lab, "cluster"]], on="id"); P = picks(n, q, lab); mn = n.groupby("id").p_SMR.transform("min"); tie = n[n.p_SMR == mn].groupby("id").probe.nunique()
    o = {"labelled loci": len(q), "loci with a tested candidate": int(S.id[S.id.isin(set(q.id))].nunique()), "loci whose labelled gene was tested": len(tested), "nominations (locus, gene)": len(g),
         "share of nominations that are not the labelled gene": ci(B.share(g[lab], g.cluster, g.probe != g[lab])), "mean coincidental share of the judged labels": round(float(q.loc[q.id.isin(set(n.id)), f"chance{lab[5:]}"].mean()), 3),
         "loci where two genes tie for the smallest P_SMR": int((tie > 1).sum()), A_: one_pick(B, P), B_: one_pick(B, P[P.id.isin(tested)])}
    for k in (A_, B_):
        o[k]["half-width"] = hw(o[k])
    return o, P.assign(tested=P.id.isin(tested))


def main():
    F = json.load(open(OUT / "forecast.json")); L, E, G, m = load(); B = Boot(np.sort(pd.read_parquet(REPO / "results/v153_disease_mr/loci.parquet", columns=["cluster"]).cluster.unique()))
    if DRY:  # rehearsal: every label replaced by a random candidate of its locus
        rng = np.random.default_rng(1)
        for lab in ("label_pooled", "label_primary", "label_metabolite", "label_mendelian", "label_burden"):
            k = L[lab].notna(); L.loc[k, lab] = [c[rng.integers(len(c))] for c in L.cand[k]]
    tg, te = 0.05 / m["gtex"], 0.05 / m["eqtlgen"]; N = nominate(G, tg); NE = nominate(E, te); U = pd.concat([E, G], ignore_index=True); NU = pd.concat([NE, N], ignore_index=True); lo = L.chance_pooled <= 0.10
    rows = {"PRIMARY: GTEx 49 tissues, pooled clean labels": (G, N, "label_pooled", None), "union of eQTLGen and GTEx nominations, pooled clean labels": (U, NU, "label_pooled", None),
            "GTEx, m per tissue, pooled clean labels": (G, nominate(G, 0.05 / G.tissue.map(m["per_tissue"])), "label_pooled", None), "GTEx, metabolite and Mendelian labels": (G, N, "label_primary", None), "GTEx, metabolite labels": (G, N, "label_metabolite", None),
            "GTEx, Mendelian labels": (G, N, "label_mendelian", None), "GTEx, burden labels": (G, N, "label_burden", None), "GTEx, pooled labels with coincidental share <= 0.10": (G, N, "label_pooled", lo),
            "GTEx, HEIDI not computed counted as passed, pooled clean labels": (G, nominate(G, tg, True), "label_pooled", None), "POST HOC: eQTLGen protocol of v153, pooled clean labels": (E, NE, "label_pooled", None)}
    R = {"m": {"GTEx, all tissues": m["gtex"], "eQTLGen": m["eqtlgen"]}, "design": "fixed in v162_03_forecast.py before any label was read; the eQTLGen row is post hoc (its outcomes had been seen)", "words": "v153_04 w_pick", "loci dropped from the pooled set (clean labels disagree)": L.attrs["dropped"]}; PK = []
    for nm, (S, n, lab, k) in rows.items():
        R[nm], P = row(B, L, S, n, lab, k); PK.append(P.assign(set=nm))
    p = R[next(iter(rows))]; ff = F["forecast, half-widths of pick minus nearest gene (points)"]; R["forecast against reached half-width (points)"] = {k: {"forecast": ff[k]["expected half-width"], "reached": p[k]["half-width"]} for k in (A_, B_)}
    R["HEIDI in GTEx lite, all loci run"] = heidi_share(G, tg); q = set(L.id[L.label_pooled.notna()]); R["HEIDI in GTEx lite, pooled clean loci"] = heidi_share(G[G.id.isin(q)], tg)
    # plasma-protein assays of v149, GTEx as exposure; truth = the encoding gene
    A, T = protein(); ai = A.set_index(["study", "assay"]); BP = Boot(A.cluster.unique()); n = nominate(T, tg); P = n.sort_values(["study", "assay", "p_SMR", "probe"]).drop_duplicates(["study", "assay"])[["study", "assay", "probe"]].rename(columns={"probe": "pick"})
    for c, k in (("egene", "gene"), ("cluster", "cluster"), ("near", "nearest_index")):
        P[c] = ai[k].reindex(pd.MultiIndex.from_frame(P[["study", "assay"]])).to_numpy()
    if DRY:
        P["egene"] = np.random.default_rng(2).permutation(P.egene)
    y = T[["study", "assay", "probe"]].drop_duplicates().merge(A[["study", "assay", "gene"]], on=["study", "assay"]); tested = set(map(tuple, y.loc[y.probe == y.gene, ["study", "assay"]].values)); k = np.array([t in tested for t in zip(P.study, P.assay)]); S7 = json.load(open(V149_RES / "one_pick.json"))
    R["PROTEIN ASSAYS (v149): GTEx 49 tissues, encoding gene as truth"] = {"assays with a tested candidate": int(T.groupby(["study", "assay"]).ngroups), "HEIDI": heidi_share(T, tg), "(a) all assays with a nomination": compare(BP, P, "GTEx, assays with a nomination"),
                                                                       "(b) assays whose encoding gene was tested": compare(BP, P[k], "GTEx, encoding gene tested in at least one tissue"),
                                                                       "stored for comparison, eQTLGen (F77)": {"all": S7["ALL NOMINATED ASSAYS"]["difference pick - nearest"], "encoding gene tested": S7["ENCODING GENE TESTED (post hoc, after F79)"]["difference pick - nearest"]}}
    if DRY:
        json.dump(R, open(CACHE / "dry_analysis.json", "w"), indent=1); print(json.dumps({k: v for k, v in R.items() if k.startswith(("PRIMARY", "POST"))}, indent=1)); return
    best = N.sort_values(["id", "probe", "p_SMR", "tissue"]).assign(n_tissues=lambda d: d.groupby(["id", "probe"]).tissue.transform("nunique")).drop_duplicates(["id", "probe"]).rename(columns={"tissue": "best_tissue"})
    best.merge(L[["id", "studyId", "chromosome", "label_pooled", "nearest", "cluster"]], on="id").to_parquet(OUT / "nominations.parquet", index=False)
    pd.concat(PK + [P.assign(set="PROTEIN ASSAYS", id=P.study + "|" + P.assay, lab=P.egene, nearest=P.near, tested=k)[["id", "pick", "lab", "nearest", "cluster", "tested", "set"]]], ignore_index=True).to_parquet(OUT / "picks.parquet", index=False)
    json.dump(R, open(OUT / "analysis.json", "w"), indent=1); print(json.dumps({k: v for k, v in R.items() if k.startswith(("PRIMARY", "POST", "forecast", "PROTEIN"))}, indent=1))


if __name__ == "__main__":
    main()
