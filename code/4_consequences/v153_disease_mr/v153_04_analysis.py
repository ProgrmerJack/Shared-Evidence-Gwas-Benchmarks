"""v153_04 — does the eQTL Mendelian-randomisation protocol of drug-target papers (eQTLGen instrument, SMR P < 0.05/m with m = 15,693 as v149, HEIDI P >= 0.01, protein-coding
candidate; "replication" = same sign and P < 0.05 in at least one of 49 GTEx v8 tissues) name the wrong gene at disease and trait GWAS loci whose gene is known from evidence that shares
nothing with eQTLs? Wrong = not the labelled gene of the locus.
PRIMARY truth: metabolite (enzyme or transporter) and Mendelian labels with coincidental share <= v129's tau; SECONDARY: burden labels (a large part of burden labels may be chance, F46/F50).
Statistics per set: P1 = share of nominations (locus, gene) that are not the labelled gene, each labelled gene weight 1, gene-cluster bootstrap of v149 (Boot, 5,000 draws);
nearest gene at the same loci (loci with a nomination); one gene per locus: the protocol's pick (smallest P_SMR, ties by probe id) against the nearest gene, paired draws;
the same for GTEx-replicated nominations; per label type. Words fixed before any signed outcome was computed:
  P1: "the protocol names the wrong gene often at disease loci" if estimate >= 15 and lower bound >= 10; "rarely" if upper bound < 10; else "not settled".
  one pick: "wrong more often than the nearest gene" if the interval of (pick - nearest) is above 0, "less often" if below, else "not distinguishable".
Writes results/v153_disease_mr/{analysis.json, nominations.parquet}; --dry = rehearsal with random labels, written to data_cache/v153_disease_mr/dry_analysis.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v153_disease_mr/.
  Inputs: results/v153_disease_mr/{loci,runs,smr_eqtlgen,smr_gtex}.parquet; results/v149_mr_protocol/smr_genomewide_m.json; Boot and ci of code/4_consequences/v149_mr_protocol/v149_02_counts.py.
  Run: code/4_consequences/v153_disease_mr/run_after.sh (memory cap 5 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v153_disease_mr"; DRY = "--dry" in sys.argv
sys.path.insert(0, str(REPO / "code/4_consequences/v149_mr_protocol")); from v149_02_counts import Boot, ci  # noqa: E402

SETS = {"PRIMARY: metabolite and Mendelian labels": "label_primary", "metabolite labels": "label_metabolite", "Mendelian labels": "label_mendelian",
        "SECONDARY: burden labels": "label_burden", "metabolite and Mendelian labels, no coincidence filter": "label_primary_all", "burden labels, no coincidence filter": "label_burden_all"}


def w_p1(v):
    lo, hi = v["ci95"]; return "the protocol names the wrong gene often at disease loci" if v["est"] >= 15 and lo >= 10 else "the protocol rarely names the wrong gene at disease loci" if hi < 10 else "not settled"


def w_pick(d):
    lo, hi = d["ci95"]; return "wrong more often than the nearest gene" if lo > 0 else "wrong less often than the nearest gene" if hi < 0 else "not distinguishable from the nearest gene"


def load():
    L = pd.read_parquet(OUT / "loci.parquet"); R = pd.read_parquet(OUT / "runs.parquet"); T = pd.read_parquet(OUT / "smr_eqtlgen.parquet"); G = pd.read_parquet(OUT / "smr_gtex.parquet")
    m = json.load(open(REPO / "results/v149_mr_protocol/smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]
    T["probe"] = T.probeID.str.split(".").str[0]; G["probe"] = G.probeID.str.split(".").str[0]
    run = set(zip(R.studyId, R.chromosome)); L["run"] = [(s, c) in run for s, c in zip(L.studyId, L.chromosome)]
    # SMR rows per locus: rows of the locus's (study, chromosome) run whose probe is a candidate of the locus
    x = L[L.run][["id", "studyId", "chromosome", "cand"]].explode("cand").rename(columns={"cand": "probe"}).dropna()
    S = x.merge(T, on=["studyId", "chromosome", "probe"]); return L, S, G, m


def replicated(N, G):
    g = G[G.p_SMR < 0.05][["studyId", "chromosome", "probe", "b_SMR"]].rename(columns={"b_SMR": "b_gtex"}); x = N[["studyId", "chromosome", "probe", "b_SMR"]].reset_index().merge(g, on=["studyId", "chromosome", "probe"])
    return N.index.isin(set(x["index"][np.sign(x.b_SMR) == np.sign(x.b_gtex)]))


def picks(N, L, lab):
    P = N.sort_values(["id", "p_SMR", "probe"]).drop_duplicates("id")[["id", "probe"]].rename(columns={"probe": "pick"}).merge(L[["id", lab, "nearest", "cluster"]], on="id"); return P.rename(columns={lab: "lab"})


def one_pick(B, P):
    wp, wn = B.share(P.lab, P.cluster, P.pick != P.lab), B.share(P.lab, P.cluster, P.nearest != P.lab); d = P[P.pick != P.nearest]
    o = {"loci": len(P), "labelled_genes": int(P.lab.nunique()), "clusters": int(P.cluster.nunique()), "W pick (protocol's best gene)": ci(wp), "W nearest gene": ci(wn), "difference pick - nearest": ci(wp - wn),
         "loci where the two picks differ": len(d), "of these: protocol right, nearest wrong": int(((d.pick == d.lab) & (d.nearest != d.lab)).sum()),
         "of these: nearest right, protocol wrong": int(((d.nearest == d.lab) & (d.pick != d.lab)).sum()), "of these: both wrong": int(((d.pick != d.lab) & (d.nearest != d.lab)).sum())}
    o["word"] = w_pick(o["difference pick - nearest"]); return o


def block(B, L, S, G, m, lab):
    q = L[L[lab].notna()]; s = S[S.id.isin(set(q.id))]
    o = {"labelled_loci": len(q), "loci_run": int(q.run.sum()), "loci_with_a_tested_candidate": int(s.id.nunique()), "labelled_genes_tested_at_their_locus": int((s.merge(q[["id", lab]], on="id").pipe(lambda d: d[d.probe == d[lab]])).id.nunique())}
    N = s[(s.p_SMR < 0.05 / m) & (s.p_HEIDI >= 0.01)].copy().reset_index(drop=True); N = N.merge(q[["id", lab, "nearest", "cluster"]], on="id"); N["wrong"] = N.probe != N[lab]
    o.update({"nominations": len(N), "loci_with_a_nomination": int(N.id.nunique()), "labelled_genes_judged": int(N[lab].nunique()), "clusters": int(N.cluster.nunique()), "wrong_nominations": int(N.wrong.sum())})
    if not len(N):
        return o, N
    wn = B.share(N[lab], N.cluster, N.wrong); o["W_nom (P1)"] = ci(wn); o["P1 word"] = w_p1(o["W_nom (P1)"])
    a = q[q.id.isin(set(N.id))]; wq = B.share(a[lab], a.cluster, a.nearest != a[lab]); o["W_near, same loci"] = ci(wq); o["gap W_nom - W_near"] = ci(wn - wq)
    o["mean coincidental share of the judged labels"] = round(float(a[f"chance{lab[5:]}"].mean()), 3)
    k = N.probe == N.nearest
    for nm, kk in (("nominated gene is the nearest gene", k), ("nominated gene is not the nearest gene", ~k)):
        o[f"W, {nm}"] = {"nominations": int(kk.sum()), **(ci(B.share(N[lab][kk], N.cluster[kk], N.wrong[kk])) if kk.any() else {})}
    r = replicated(N, G); N["rep"] = r; o["replicated nominations"] = int(r.sum())
    if r.any():
        wr = B.share(N[lab][r], N.cluster[r], N.wrong[r]); o["W_rep"] = ci(wr); o["replication drop W_nom - W_rep"] = ci(wn - wr)
        ar = q[q.id.isin(set(N.id[r]))]; wqr = B.share(ar[lab], ar.cluster, ar.nearest != ar[lab]); o["W_near at loci with a replicated nomination"] = ci(wqr); o["W_rep - W_near there"] = ci(wr - wqr)
    o["ONE PICK"] = one_pick(B, picks(N, L, lab))
    if r.any():
        o["ONE PICK, replicated"] = one_pick(B, picks(N[N.rep], L, lab))
    # where the labelled gene itself could be tested (has an instrument tested at the locus): the protocol had the chance to name it
    t = s.merge(q[["id", lab]], on="id"); can = set(t.id[t.probe == t[lab]]); k2 = N.id.isin(can)
    if k2.any():
        o["nominations at loci where the labelled gene was tested"] = {"nominations": int(k2.sum()), **ci(B.share(N[lab][k2], N.cluster[k2], N.wrong[k2]))}
        o["ONE PICK at loci where the labelled gene was tested"] = one_pick(B, picks(N[k2], L, lab))
    return o, N


def main():
    L, S, G, m = load()
    if DRY:  # rehearsal: every label replaced by a random candidate of its locus; written to data_cache only
        rng = np.random.default_rng(1)
        for lab in SETS.values():
            k = L[lab].notna(); L.loc[k, lab] = [c[rng.integers(len(c))] for c in L.cand[k]]
    B = Boot(np.sort(L.cluster.unique())); R = {"m_genomewide": m, "bootstrap": "v149 Boot: 5,000 draws of clusters (leads within 1 Mb, joined by shared labelled genes); each labelled gene weight 1 within a set",
                                                                    "nomination": "P_SMR < 0.05/m, P_HEIDI >= 0.01 (HEIDI not run = not passed), gene among the locus's protein-coding candidates (TSS within 500 kb)",
                                                                    "replication": "same sign of b_SMR and P_SMR < 0.05 in at least one of 49 GTEx v8 tissues (lite BESD, --heidi-off)"}
    keep = []
    for nm, lab in SETS.items():
        R[nm], N = block(B, L, S, G, m, lab); keep.append(N.assign(set=nm).rename(columns={lab: "label"})[["set", "id", "studyId", "chromosome", "probe", "label", "nearest", "cluster", "p_SMR", "p_HEIDI", "b_SMR", "wrong", "rep"]] if len(N) else pd.DataFrame())
    R["CONTEXT"] = {"loci_in_table": len(L), "loci_run": int(L.run.sum()), "smr_rows_at_candidates": len(S), "loci_with_a_tested_candidate": int(S.id.nunique()),
                    "nominations_any_locus_any_label": int(((S.p_SMR < 0.05 / m) & (S.p_HEIDI >= 0.01)).sum()), "loci_with_a_nomination_any_label": int(S[(S.p_SMR < 0.05 / m) & (S.p_HEIDI >= 0.01)].id.nunique())}
    if DRY:
        json.dump(R, open(REPO / "data_cache/v153_disease_mr/dry_analysis.json", "w"), indent=1); print(json.dumps(R, indent=1)[:3000]); return
    pd.concat([k for k in keep if len(k)], ignore_index=True).to_parquet(OUT / "nominations.parquet", index=False)
    json.dump(R, open(OUT / "analysis.json", "w"), indent=1); p = R[next(iter(SETS))]
    print(json.dumps({k: p.get(k) for k in ("nominations", "loci_with_a_nomination", "labelled_genes_judged", "W_nom (P1)", "P1 word", "W_near, same loci", "W_rep", "ONE PICK")}, indent=1))


if __name__ == "__main__":
    main()
