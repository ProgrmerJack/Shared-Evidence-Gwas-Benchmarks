"""v165_04 — does F88 replicate at loci of GWAS that entered Open Targets after release 25.12? The one best gene of the Mendelian-randomisation protocol (49 GTEx v8 tissues) against the nearest gene.
Design, sets, words and the reading of contrast (a) are fixed in v165_01_plan.py; forecast.json must exist. Nominations, counts and contrasts are the functions of v162_03, v162_04, v153_04 and v149 Boot, imported.
Writes results/v165_new_loci_mr/{analysis.json, picks.parquet, nominations.parquet}; --dry = rehearsal with every label replaced by a random candidate of its locus, written to data_cache only. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v165_new_loci_mr/.
  Inputs: results/v165_new_loci_mr/{loci,loci_union,runs,smr_gtex_disease,smr_eqtlgen}.parquet, forecast.json; results/v162_disease_mr_gtex/{smr_gtex_disease.parquet,m.json,analysis.json};
  results/v149_mr_protocol/smr_genomewide_m.json.
  Run: code/4_consequences/v165_new_loci_mr/run_build.sh analysis (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent)); from v165_01_plan import CACHE, LABELS, OUT, REPO  # noqa: E402
from v149_02_counts import Boot  # noqa: E402
from v162_03_forecast import KEEP, heidi_share, nominate  # noqa: E402
from v162_04_analysis import A_, B_, DRY, row  # noqa: E402

F88 = REPO / "results/v162_disease_mr_gtex"; D = "difference pick - nearest"; PRIMARY = "PRIMARY: new loci, GTEx 49 tissues, clean labels"; POOL = "DESCRIPTIVE: F88's loci and the new loci together, each gene counted once"


def at_candidates(L, T):
    """SMR rows of the locus's own run whose probe is one of its candidates (as v162_03.load)."""
    x = L[["id", "studyId", "chromosome", "cand"]].explode("cand").rename(columns={"cand": "probe"}).dropna(); return x.merge(T, on=["studyId", "chromosome", "probe"])[KEEP]


def gtex(folder):
    return pd.read_parquet(folder / "smr_gtex_disease.parquet").rename(columns={"probeID": "probe"})


def empty(L, S, N, lab, keep):
    """Counts of a set without a single nominated locus (no contrast exists), or None."""
    q = L[L[lab].notna()]; q = q if keep is None else q[keep.reindex(q.index)]; i = set(q.id); y = S.loc[S.id.isin(i), ["id", "probe"]].drop_duplicates().merge(q[["id", lab]], on="id")
    return None if N.id.isin(i).any() else {"labelled loci": len(q), "labelled genes": int(q[lab].nunique()), "loci with a tested candidate": int(y.id.nunique()), "loci whose labelled gene was tested": int(y.id[y.probe == y[lab]].nunique()), "no contrast": "no locus with a nomination"}


def reading(d, ref):
    lo, hi = d["ci95"]; return "replicates" if lo > 0 else "opposite sign" if hi < 0 else "null, F88's estimate excluded" if hi < ref else "undecided"


def main():
    F = json.load(open(OUT / "forecast.json")); S8 = json.load(open(F88 / "analysis.json"))["PRIMARY: GTEx 49 tissues, pooled clean labels"]; m = json.load(open(F88 / "m.json"))["m: of which with such a SNP in the LD reference"]
    me = json.load(open(REPO / "results/v149_mr_protocol/smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]; L = pd.read_parquet(OUT / "loci.parquet"); U = pd.read_parquet(OUT / "loci_union.parquet"); R = pd.read_parquet(OUT / "runs.parquet"); rs = set(zip(R.studyId, R.chromosome))
    B = Boot(np.sort(L.cluster.unique())); BU = Boot(np.sort(U.cluster.unique())); L = L[np.array([t in rs for t in zip(L.studyId, L.chromosome)]) & L.cand_probe.str.len().gt(0)].reset_index(drop=True); U = U[~U.new | U.id.isin(set(L.id))].reset_index(drop=True)
    if DRY:  # rehearsal: every label replaced by a random candidate of its locus; the same one in both tables
        rng = np.random.default_rng(1); r = {i: c[rng.integers(len(c))] for i, c in zip(U.id, U.cand)}
        for T in (L, U):
            for lab in LABELS + ["label_pooled"]:
                k = T[lab].notna(); T.loc[k, lab] = T.id[k].map(r)
    tg, te = 0.05 / m, 0.05 / me; G = at_candidates(L, gtex(OUT)); E = pd.read_parquet(OUT / "smr_eqtlgen.parquet"); E["probe"] = E.probeID.str.split(".").str[0]; E = at_candidates(L, E.assign(tissue="eQTLGen blood")); N, NE = nominate(G, tg), nominate(E, te)
    GU = pd.concat([G, at_candidates(U[~U.new], gtex(F88))], ignore_index=True); assert GU.id.isin(set(U.id)).all()
    rows = {PRIMARY: (G, N, "label_pooled", None), "KEY SECONDARY: loci whose gene was not judged in F88": (G, N, "label_pooled", L.new_F88), "KEY SECONDARY: loci whose gene had no label in v153": (G, N, "label_pooled", L.new_v153),
            "metabolite and Mendelian labels": (G, N, "label_primary", None), "burden labels": (G, N, "label_burden", None), "coincidental share <= 0.10": (G, N, "label_pooled", L.chance_pooled <= 0.10),
            "eQTLGen as exposure (v153's protocol)": (E, NE, "label_pooled", None), "union of eQTLGen and GTEx nominations": (pd.concat([E, G], ignore_index=True), pd.concat([NE, N], ignore_index=True), "label_pooled", None)}
    for p in F["publications left out one at a time"]:
        rows[f"without publication {p['pubmedId']}"] = (G, N, "label_pooled", L.pubmedId != p["pubmedId"])
    O = {"m": {"GTEx, all tissues": m, "eQTLGen": me}, "design": "fixed in v165_01_plan.py before any outcome was fetched", "funnel": {"frozen clean loci": F["labels"]["frozen clean loci"], "with a harmonised file": F["loci with a harmonised file"], "loci run": len(L), "genes": int(L.label_pooled.nunique()), "studies": int(L.studyId.nunique())}}; PK = []
    for nm, (S, n, lab, k) in rows.items():
        O[nm] = empty(L, S, n, lab, k)
        if O[nm]:
            continue
        O[nm], P = row(B, L, S, n, lab, k); PK.append(P.assign(set=nm))
    O[POOL], P = row(BU, U, GU, nominate(GU, tg), "label_pooled"); PK.append(P.assign(set=POOL)); p = O[PRIMARY]; f = F["sets (loci in the download plan)"]["PRIMARY, all clean loci"]["forecast"]; ref = S8[A_][D]["est"]
    O["READING OF (a)"] = reading(p[A_][D], ref); O["F88, stored"] = {k: {"difference": S8[k][D], "loci": S8[k]["loci"], "genes": S8[k]["labelled_genes"]} for k in (A_, B_)}; O["F88's estimate inside the new interval"] = {k: bool(p[k][D]["ci95"][0] <= S8[k][D]["est"] <= p[k][D]["ci95"][1]) for k in (A_, B_)}
    O["forecast against reached half-width (points)"] = {k: {"forecast": f[k]["expected half-width"], "reached": p[k]["half-width"], "genes expected": f[k]["expected genes judged"], "genes judged": p[k]["labelled_genes"]} for k in (A_, B_)}; O["HEIDI in GTEx lite"] = heidi_share(G, tg)
    P1 = PK[0].merge(L[["id", "pubmedId", "f88_same", "new_F88"]], on="id"); O["judged loci of (a) with an F88 locus of the same gene within 1 Mb"] = [int(P1.f88_same.sum()), len(P1)]; v = P1.pubmedId.value_counts(); O["judged loci of (a) by publication"] = {a: int(v[a]) for a in sorted(v.index, key=lambda a: (-v[a], a))}
    v = P1.lab.value_counts(); O["judged loci of (a), five genes with most loci"] = {a: int(v[a]) for a in sorted(v.index, key=lambda a: (-v[a], a))[:5]}
    if DRY:
        json.dump(O, open(CACHE / "dry_analysis.json", "w"), indent=1); print(json.dumps({k: [O[k][c]["word"] for c in (A_, B_)] for k in O if isinstance(O[k], dict) and A_ in O[k] and "labelled loci" in O[k]}, indent=1)); return
    best = N.sort_values(["id", "probe", "p_SMR", "tissue"]).assign(n_tissues=lambda d: d.groupby(["id", "probe"]).tissue.transform("nunique")).drop_duplicates(["id", "probe"]).rename(columns={"tissue": "best_tissue"})
    best.merge(L[["id", "studyId", "chromosome", "pubmedId", "label_pooled", "nearest", "cluster"]], on="id").to_parquet(OUT / "nominations.parquet", index=False); pd.concat(PK, ignore_index=True).to_parquet(OUT / "picks.parquet", index=False)
    json.dump(O, open(OUT / "analysis.json", "w"), indent=1); print(json.dumps(O, indent=1))


if __name__ == "__main__":
    main()
