"""v165_01 — design, label-free counts, download plan and forecast of a confirmatory test of F88 at loci of GWAS that entered Open Targets after release 25.12 (v164_00 labels, frozen).
No outcome statistic is read here and no pick exists yet; the network is used only to list the GWAS Catalog folders of the studies and to read file sizes.

Question: F88 (v162) found that the one best gene of the Mendelian-randomisation protocol of drug-target papers with the 49 GTEx v8 tissues as exposure is not the known gene more often than the nearest
gene is not: +11.7 [2.8, 20.3] points at disease and trait loci with a nomination, +10.0 [0.4, 19.1] where the known gene was tested. The eQTLGen outcome of those loci had been seen. Does it replicate at
loci of studies that no earlier stage used?
DESIGN, fixed before any outcome was fetched or any pick compared with a label:
  Loci and labels: results/v164_new_loci/loci.parquet (clean: coincidental share <= 0.25, one gene per locus), not changed. Columns by label type, the nearest gene (v153's rule: nearest gene body, ties by
    TSS distance, then gene id), coincidental shares and resampling clusters come from v153_00's loci(), run unchanged on v164's label rows (as in v153, clusters are formed over every labelled locus, with
    or without the coincidence filter).
  Everything else as F88's primary: outcome rows within 2.5 Mb of the lead; loci on chromosomes 1-22 with a candidate that has an eQTLGen probe (v153's condition for a run, kept in F88); exposure GTEx v8 lite,
    49 tissues; nomination = P_SMR < 0.05/m with m = 227,941, P_HEIDI >= 0.01 (not computed = not passed), protein-coding candidate; best gene = smallest P_SMR over genes and tissues (ties: gene id);
    tested = the labelled gene has an SMR result in at least one tissue. Functions of v153_01 to v153_04, v162_02 to v162_04 and Boot of v149 are imported, not copied.
  PRIMARY contrasts: share of loci whose best gene is not the labelled gene minus the same share for the nearest gene, each labelled gene weight 1, 5,000 draws of clusters: (a) all loci with a nomination;
    (b) loci whose labelled gene was tested. Words of v153_04 for each.
  Reading of (a): 'replicates' = 95% interval above 0; 'opposite sign' = interval below 0; 'null, F88's estimate excluded' = interval includes 0 and lies below 11.7; else 'undecided'. (b) has its own word.
  KEY SECONDARY, reported whatever they show: loci whose labelled gene was not judged in F88 (new_F88 of v164); loci whose labelled gene carried no label at all in v153 (no label column, with or without filter).
  OTHER SECONDARY: metabolite and Mendelian labels; burden labels; coincidental share <= 0.10; eQTLGen as exposure (v153's protocol, m = 15,693); union of eQTLGen and GTEx nominations; leaving out, one at a
    time, each of the five publications with the most loci that have statistics.
  DESCRIPTIVE ONLY: F88's loci and the new loci together, each gene counted once over both, clusters formed over both.
  No threshold, label or study is changed after an outcome is seen. The test is run whatever the forecast says.
Outcome files: GWAS Catalog harmonised files (list fetched 2026-12-18). Indexed files (.tbi) are read by byte range. Files without an index are streamed whole only for studies with a metabolite or Mendelian label or
  with a locus whose gene is new_F88: first those with a metabolite or Mendelian label, then by number of new_F88 loci, then smaller files first, while the total transfer stays below 25 GB. FinnGen is left out (form).
Forecast: F88's half-widths times sqrt(labelled genes at instrumented loci in F88 / here); instrumented = a candidate, for (b) the labelled gene, has a GTEx cis SNP at P < 5e-8 (v162 instruments.parquet).
Overlap with F88: share of the new loci with an F88 locus of the same gene within 1 Mb, and the publications and cohorts behind the loci: many studies may share participants with earlier GWAS.
Writes results/v165_new_loci_mr/{study_files,study_plan,loci,loci_union,publications}.parquet, forecast.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v165_new_loci_mr/.
  Inputs: results/v164_new_loci/{labels,loci}.parquet; results/v129_true_value/{panel.parquet,design.json}; results/v153_disease_mr/{loci,runs}.parquet; results/v162_disease_mr_gtex/{analysis.json,
  instruments.parquet}; Data/ot_26_12/study; Data/ot_25_12_study; Data/smr_disease_outcomes/harmonised_list.txt; the eQTLGen .epi unpacked by v149; GENCODE v38 (external root). Network as above, once (study_files.parquet).
  Run: code/4_consequences/v165_new_loci_mr/run_build.sh plan (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import glob
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v165_new_loci_mr"; CACHE = REPO / "data_cache/v165_new_loci_mr"; DS = REPO / "Data/smr_new_outcomes"; BUDGET = 25e9
V149 = REPO / "data_cache/v149_mr_protocol"; V149 = V149 if V149.exists() else (REPO / "Data").resolve().parent / "data_cache/v149_mr_protocol"  # scratch copy of the reproduction check: files beside the linked Data/
sys.path[:0] = [str(REPO / "code/4_consequences/v153_disease_mr"), str(REPO / "code/4_consequences/v149_mr_protocol"), str(REPO / "code/4_consequences/v162_disease_mr_gtex")]
AUTO = [str(i) for i in range(1, 23)]; FROZEN = REPO / "results/v164_new_loci/loci.parquet"
PANEL = ["id", "studyId", "chromosome", "pos", "lp", "cand", "pick_body", "trait_chance", "trait_labels", "gene", "type"]  # the panel columns v153_00.loci() reads
LABELS = ["label_primary", "label_metabolite", "label_mendelian", "label_burden"]


def v153_loci(panel):
    """v153_00.loci() unchanged, on another label panel (it reads <REPO>/results/v129_true_value/{panel.parquet,design.json})."""
    import v153_00_counts as C
    with tempfile.TemporaryDirectory() as d:
        s = Path(d) / "results/v129_true_value"; s.mkdir(parents=True); panel[PANEL].to_parquet(s / "panel.parquet", index=False); (s / "design.json").write_bytes((REPO / "results/v129_true_value/design.json").read_bytes())
        old, C.REPO = C.REPO, Path(d)
        try:
            return C.loci()
        finally:
            C.REPO = old


def pooled(L):
    """F88's pooled clean label (v162_03.load): metabolite or Mendelian label, else burden label; disagreement dropped."""
    both = L.label_primary.notna() & L.label_burden.notna() & (L.label_primary != L.label_burden); L["label_pooled"] = L.label_primary.where(L.label_primary.notna(), L.label_burden).where(~both)
    L["chance_pooled"] = L.chance_primary.where(L.label_primary.notna(), L.chance_burden).where(~both); return L


def study_info(folder, ids):
    t = ds.dataset(sorted(glob.glob(str(REPO / f"Data/{folder}/**/*.parquet"), recursive=True))).to_table(columns=["studyId", "pubmedId", "publicationFirstAuthor", "publicationDate", "cohorts", "ldPopulationStructure", "nSamples"]).to_pandas(); t = t[t.studyId.isin(ids)].drop_duplicates("studyId")
    t["cohorts"] = [",".join(sorted(c)) if c is not None and len(c) else "not given" for c in t.cohorts]; t["ancestry"] = ["+".join(sorted(x["ldPopulation"] for x in a)) if a is not None and len(a) else "not given" for a in t.ldPopulationStructure]
    return t.drop(columns="ldPopulationStructure")


def counts(q, inst):
    """Label-free counts of a set of labelled loci that can be run."""
    r = q[q.chromosome.isin(AUTO) & q.cand_probe.str.len().gt(0)]; k = r[[any(g in inst for g in c) for c in r.cand]]; b = r[r.label_pooled.isin(inst)]
    return {"labelled loci": len(q), "labelled genes": int(q.label_pooled.nunique()), "can be run (chromosome 1-22, a candidate with an eQTLGen probe)": len(r), "instrumented loci (a candidate has a GTEx instrument)": len(k),
            "labelled genes at instrumented loci": int(k.label_pooled.nunique()), "loci whose labelled gene has a GTEx instrument": len(b), "such labelled genes": int(b.label_pooled.nunique())}


def main():
    import v153_00_counts as C
    OUT.mkdir(parents=True, exist_ok=True); Z = pd.read_parquet(FROZEN); P = pd.read_parquet(REPO / "results/v164_new_loci/labels.parquet"); L, cnt = v153_loci(P); L = pooled(L); z = Z.set_index("id")
    L = L.merge(Z[["id", "pubmedId", "new_F63", "new_F88"]], on="id", how="inner").reset_index(drop=True); assert len(L) == len(Z) and (L.label_pooled == L.id.map(z.gene)).all()  # the frozen loci and labels, nothing else
    old = pd.read_parquet(REPO / "results/v153_disease_mr/loci.parquet"); had = set().union(*[set(old[c].dropna()) for c in old if c.startswith("label_")]); L["new_v153"] = ~L.label_pooled.isin(had)
    C.OUT = OUT; F = C.study_files(set(L.studyId)); L = L.merge(F[["studyId", "route", "size"]], on="studyId", how="left"); L["has_stats"] = L.route.isin(["tbi", "full"])
    epi = set(pd.read_csv(V149 / "eqtlgen" / C.EPI.name, sep=r"\s+", header=None, usecols=[1])[1]); L["cand_probe"] = L.cand.map(lambda c: [g for g in c if g in epi])
    L["strong"] = L.label_primary.notna()
    # download plan: every indexed study; whole files only for the studies named in the design, in its order, within the budget
    s = L[L.has_stats].groupby("studyId").agg(route=("route", "first"), size=("size", "first"), n_loci=("id", "size"), n_primary=("strong", "sum"), n_new_F88=("new_F88", "sum")).reset_index()
    s["est_bytes"] = np.where(s.route == "tbi", (s.n_loci * 2 * C.WIN / 3.1e9 * s["size"]).clip(upper=s["size"]) + 2e6, s["size"]); s["p0"] = s.n_primary > 0
    s = s.sort_values(["route", "p0", "n_new_F88", "size", "studyId"], ascending=[False, False, False, True, True]).drop(columns="p0").reset_index(drop=True); used, take, why = 0.0, [], []
    for r in s.itertuples():
        w = "fetch" if r.route == "tbi" else "no index, and no metabolite, Mendelian or new-gene locus" if not (r.n_primary or r.n_new_F88) else "fetch" if used + r.est_bytes <= BUDGET else "no index, beyond 25 GB"
        why.append(w); take.append(w == "fetch"); used += r.est_bytes if w == "fetch" else 0
    s["fetch"], s["plan"] = take, why; s.to_parquet(OUT / "study_plan.parquet", index=False); L["fetch"] = L.studyId.isin(set(s.studyId[s.fetch])); L.to_parquet(OUT / "loci.parquet", index=False)
    # both sets of loci together, for the descriptive row
    U, _ = v153_loci(pd.concat([pd.read_parquet(REPO / "results/v129_true_value/panel.parquet"), P], ignore_index=True)); U = pooled(U); U["new"] = U.id.isin(set(L.id)); runs = pd.read_parquet(REPO / "results/v153_disease_mr/runs.parquet"); rs = set(zip(runs.studyId, runs.chromosome))
    U = U[U.new | (~U.id.isin(set(P.id)) & U.label_pooled.notna() & np.array([t in rs for t in zip(U.studyId, U.chromosome)]))].reset_index(drop=True); U.to_parquet(OUT / "loci_union.parquet", index=False)
    # publications, cohorts, overlap with F88's loci
    I = study_info("ot_26_12/study", set(L.studyId)); pub = L.merge(I.drop(columns="pubmedId"), on="studyId", how="left"); O = U[~U.new]; Io = study_info("ot_25_12_study", set(O.studyId)); O = O.merge(Io, on="studyId", how="left")
    pb = pub.groupby("pubmedId").agg(first_author=("publicationFirstAuthor", "first"), date=("publicationDate", "first"), cohorts=("cohorts", "first"), ancestry=("ancestry", lambda a: "/".join(sorted(set(a.dropna())))), studies=("studyId", "nunique"), loci=("id", "size"), genes=("label_pooled", "nunique"),
                                     loci_with_statistics=("has_stats", "sum"), loci_in_plan=("fetch", "sum"), loci_new_F88=("new_F88", "sum")).reset_index().sort_values(["loci", "pubmedId"], ascending=[False, True]).reset_index(drop=True); pb.to_parquet(OUT / "publications.parquet", index=False)
    op = {k: g.pos.to_numpy() for k, g in O.groupby(["label_pooled", "chromosome"])}; L["f88_same"] = [(g, c) in op and bool((abs(op[(g, c)] - p) <= 1_000_000).any()) for g, c, p in zip(L.label_pooled, L.chromosome, L.pos)]; q = L[L.fetch]; pq = pub[pub.fetch]
    inst = set(pd.read_parquet(REPO / "results/v162_disease_mr_gtex/instruments.parquet", columns=["gene"]).gene); A = json.load(open(REPO / "results/v162_disease_mr_gtex/analysis.json"))["PRIMARY: GTEx 49 tissues, pooled clean labels"]
    O8 = U[~U.new].merge(old[["id", "cand_probe"]], on="id"); c8 = counts(O8, inst); top = L[L.fetch].pubmedId.value_counts().rename_axis("p").reset_index(name="n").sort_values(["n", "p"], ascending=[False, True]).head(5)
    sets = {"PRIMARY, all clean loci": q, "loci whose gene was not judged in F88": q[q.new_F88], "loci whose gene had no label in v153": q[q.new_v153], "metabolite and Mendelian labels": q[q.label_primary.notna()], "burden labels": q[q.label_burden.notna()], "coincidental share <= 0.10": q[q.chance_pooled <= 0.10]}; fc = {}
    for nm, x in sets.items():
        c = counts(x, inst); fc[nm] = c | {"forecast": {}}
        for k, key in (("(a) all loci with a nomination", "labelled genes at instrumented loci"), ("(b) loci whose labelled gene was tested", "such labelled genes")):
            hw = A[k]["half-width"] * np.sqrt(c8[key] / max(c[key], 1)); fc[nm]["forecast"][k] = {"F88 half-width": A[k]["half-width"], "F88 genes judged / at instrumented loci": [A[k]["labelled_genes"], c8[key]], "genes at instrumented loci here": c[key], "expected genes judged": round(A[k]["labelled_genes"] * c[key] / c8[key], 1),
                                                                                           "expected half-width": round(float(hw), 2), "ratio of F88's estimate to it": round(A[k]["difference pick - nearest"]["est"] / float(hw), 2)}
    R = {"written": "before any outcome was fetched; the test is run whatever this forecast says", "labels": {"frozen clean loci": len(L), "genes": int(L.label_pooled.nunique()), "nearest gene decided by the tie rule": int((L.nearest_ties > 1).sum())},
         "studies": {"all": int(L.studyId.nunique()), "by route": L.drop_duplicates("studyId").route.str.split(":").str[0].value_counts().to_dict(), "no harmonised file listed or FinnGen": int((~L.drop_duplicates("studyId").has_stats).sum()), "plan": s.plan.value_counts().to_dict(), "bytes expected": float(used), "budget": BUDGET},
         "loci with a harmonised file": int(L.has_stats.sum()), "genes with a harmonised file": int(L.label_pooled[L.has_stats].nunique()), "loci in the download plan": len(q), "sets (loci in the download plan)": fc, "F88 loci, same counts": c8,
         "publications left out one at a time": [{"pubmedId": a, "loci in plan": int(b)} for a, b in zip(top.p, top.n)],
         "overlap with F88's loci, loci in the plan": {"with an F88 locus of the same gene within 1 Mb": int(q.f88_same.sum()), "share": round(float(q.f88_same.mean()), 3), "publications also behind F88's loci": sorted(set(q.pubmedId) & set(O.pubmedId.dropna())), "studies in both": len(set(q.studyId) & set(O.studyId))},
         "cohorts of the loci in the plan": {"UK Biobank named": int(pq.cohorts.str.contains("UKB").sum()), "Estonian Biobank only": int((pq.cohorts == "EB").sum()), "loci": len(pq)}, "F88 loci with UK Biobank named": [int(O.cohorts.str.contains("UKB").sum()), len(O)], "ancestry of the loci in the plan (Open Targets LD populations)": pq.ancestry.value_counts().to_dict()}
    L.to_parquet(OUT / "loci.parquet", index=False); json.dump(R, open(OUT / "forecast.json", "w"), indent=1); print(json.dumps(R, indent=1)); print(pb.head(15).to_string())


if __name__ == "__main__":
    main()
