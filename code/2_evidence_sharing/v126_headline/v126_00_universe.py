"""v126_00 — loci and labels for Amendment 33 (no model pick is compared with a label). Universe: v112 loci whose lead study is neither UKB-only nor FinnGen R12.
Removed: loci within 500 kb of a UKB or FinnGen v102 locus of the same trait, and loci whose credible set shares a variant with ANY v102 credible set. Flags: UK Biobank
or FinnGen participants known, possible (cohorts unknown, 'multiple', 'other') or none. QTL labels by the v114 rule (h4 >= 0.8, cis within 1 Mb, union over tissues and studies).
Writes results/v126_headline/{universe.parquet, labels.parquet, variants.parquet, counts.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v124_crispr_labels, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_00_universe.py  (logged runtime 70 s, logs/v126/v126_00_universe.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_00_universe.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v126_headline"
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
import v113_lib as T  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import OT, OTL, pds  # noqa: E402

UK = re.compile(r"^\s*(UKB|UKBB|UK ?Biobank|FinnGen|UKBiobank)", re.I); VAGUE = {"multiple", "other", "nr", ""}
KINDS = {"pqtl": ["pqtl"], "eqtl": ["eqtl", "sceqtl"], "sqtl": ["sqtl", "tuqtl"]}


def variants(sls):
    """studyLocusId, chromosome, hash of the variant id, pip; streamed."""
    ids = pa.array(sorted(sls)); out = []
    for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))):
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "locus"], filter=pc.field("studyLocusId").isin(ids))
        if len(t):
            l = t["locus"].combine_chunks(); s = pc.list_flatten(l); out.append(pa.table({"studyLocusId": t["studyLocusId"].combine_chunks().take(pc.list_parent_indices(l)), "variantId": pc.struct_field(s, "variantId"), "pip": pc.fill_null(pc.struct_field(s, "posteriorProbability"), 0.0)}))
    return pa.concat_tables(out)


def qtl_calls(L):
    """v114_00 rule for the loci of L (studyLocusId, candidates)."""
    ids = pa.array(sorted(set(L.studyLocusId))); want = sum(KINDS.values(), []); parts = []
    for f in sorted(glob.glob(str(OTL / "colocalisation/*.parquet"))):
        parts.append(ds.dataset(f, format="parquet").to_table(columns=["leftStudyLocusId", "rightStudyLocusId", "rightStudyType"], filter=(pc.field("h4") >= 0.8) & pc.field("rightStudyType").isin(want) & pc.field("leftStudyLocusId").isin(ids)))
    m = pa.concat_tables(parts); q = ds.dataset(sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "studyId", "chromosome", "position"], filter=pc.field("studyLocusId").isin(pc.unique(m["rightStudyLocusId"]))).to_pandas()
    st = pds(OT / "study_25.12", ["studyId", "geneId", "projectId", "studyType"]).query("studyType != 'gwas'").drop_duplicates("studyId").set_index("studyId"); g = genes_pc().drop_duplicates("gene").set_index("gene")
    q["gene"] = q.studyId.map(st.geneId); q["proj"] = q.studyId.map(st.projectId); q = q[q.gene.isin(g.index)]; q = q[(q.chromosome.astype(str) == q.gene.map(g.chrom).astype(str)) & ((q.position - q.gene.map(g.tss)).abs() <= 1_000_000)]
    m = m.to_pandas().merge(q[["studyLocusId", "gene", "proj"]].rename(columns={"studyLocusId": "rightStudyLocusId"}), on="rightStudyLocusId")
    m["kind"] = m.rightStudyType.map({x: k for k, v in KINDS.items() for x in v}); m["gtex"] = (m.proj == "GTEx") & (m.rightStudyType == "eqtl"); m = m[(m.kind != "pqtl") | (m.proj == "UKB_PPP_EUR")]
    e = L[["studyLocusId", "candidates"]].drop_duplicates("studyLocusId").explode("candidates").rename(columns={"studyLocusId": "leftStudyLocusId", "candidates": "gene"}); m = m.merge(e, on=["leftStudyLocusId", "gene"])
    f = lambda x: x.groupby("leftStudyLocusId").gene.agg(lambda v: sorted(set(v)))  # noqa: E731
    return {**{f"{k}_coloc": f(m[m.kind == k]) for k in KINDS}, "eqtl_gtex": f(m[m.gtex])}


def main():
    OUT.mkdir(parents=True, exist_ok=True); L = pd.read_parquet(REPO / "results/v112/loci.parquet"); st = pds(OT / "study_25.12", ["studyId", "studyType", "cohorts", "pubmedId", "traitFromSource"]); st = st[st.studyType == "gwas"].drop_duplicates("studyId").set_index("studyId")
    C = {"v112_loci": int(len(L)), "other_cohort_loci": int((L.universe == "other").sum())}; O = L[L.universe == "other"].reset_index(drop=True); V = {u: pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["studyLocusId", "efo", "chrom", "pos"]) for u in ("UKB", "FinnGen")}; A = pd.concat(V.values())
    by = {k: np.sort(g.pos.to_numpy()) for k, g in A.groupby(["efo", A.chrom.astype(str)])}; near = np.array([(lambda a: a is not None and bool(np.abs(a - p).min() <= 500_000))(by.get((e, str(c)))) for e, c, p in zip(O.efo, O.chromosome, O.position)])
    old = pc.unique(variants(set(A.studyLocusId))["variantId"]); new = variants(set(O.studyLocusId)); hit = set(pc.unique(new.filter(pc.is_in(new["variantId"], old))["studyLocusId"]).to_pylist()); share = O.studyLocusId.isin(hit).to_numpy(); C.update(near_same_trait=int(near.sum()), shares_variant=int(share.sum()), removed_either=int((near | share).sum()))
    U = O.copy(); U["strict"] = ~near & ~share; co = U.studyId.map(st.cohorts).map(lambda x: [str(v) for v in x] if x is not None else []); U["biobank"] = ["known" if any(UK.match(v) for v in c) else "possible" if not c or any(v.strip().lower() in VAGUE for v in c) else "none" for c in co]; U["pubmedId"] = U.studyId.map(st.pubmedId); U["trait"] = U.studyId.map(st.traitFromSource)
    d = pds(OTL / "disease", ["id", "ancestors"] if "ancestors" in ds.dataset(sorted(glob.glob(str(OTL / "disease/*.parquet"))), format="parquet").schema.names else ["id", "parents"]).set_index("id"); col = d.columns[0]; anc = d[col].map(lambda x: set(x) if x is not None else set())
    isp = lambda e: e == "EFO_0004747" or "EFO_0004747" in anc.get(e, set()); ism = lambda e: e == "EFO_0004725" or "EFO_0004725" in anc.get(e, set())  # noqa: E731
    U["protein_trait"] = [isp(e) or bool(re.search(r"protein level|protein quantitative|^level of .* in blood|\(X\d+\.\d+\)", str(t), re.I)) for e, t in zip(U.efo, U.trait)]; U["metabolite_trait"] = [ism(e) for e in U.efo]; C["disease_column"] = col
    S_ = U[U.strict]; C["untouched"] = {"loci": int(len(S_)), "credible_sets": int(S_.studyLocusId.nunique()), "traits": int(S_.efo.nunique()), "studies": int(S_.studyId.nunique()), "biobank": S_.biobank.value_counts().to_dict(), "protein_trait": int(S_.protein_trait.sum()), "metabolite_trait": int(S_.metabolite_trait.sum())}; print(json.dumps(C), flush=True)
    q = qtl_calls(U); R = []
    for k, s in q.items():
        s = s[s.str.len() == 1].str[0]; x = U[U.studyLocusId.isin(s.index)]; R.append(x[["studyLocusId", "efo"]].assign(label=k, gene=x.studyLocusId.map(s)))
    for k, c in (("burden", "call_burden"), ("crispri_k562", "call_crispri"), ("coding_ind", "call_coding_ind")):
        x = U[U[c].str.len() == 1]; R.append(x[["studyLocusId", "efo"]].assign(label=k, gene=x[c].str[0]))
    n = pd.read_parquet(REPO / "results/v124_crispr_labels/labels.parquet"); x = n.merge(U[["studyLocusId", "efo"]], on=["studyLocusId", "efo"]); R.append(x[["studyLocusId", "efo", "gene"]].assign(label="crispri_new"))
    n = pd.read_parquet(REPO / "results/v125_qtl_new_labels/panel.parquet"); C["v125_sets"] = n.set.value_counts().to_dict(); n = n[n.set.isin(["protein", "metabolite"])]; x = n.merge(U[["studyLocusId", "efo"]].drop_duplicates("studyLocusId"), on="studyLocusId"); R.append(x[["studyLocusId", "efo", "gene"]].assign(label=x["set"])); C["protein_metabolite_kept_of"] = [int(len(x)), int(len(n))]
    R = pd.concat(R, ignore_index=True).merge(U.drop_duplicates(["studyLocusId", "efo"])[["studyLocusId", "efo", "chromosome", "position", "biobank", "strict", "protein_trait", "metabolite_trait", "pubmedId", "candidates", "nearest1", "nearest_body"]], on=["studyLocusId", "efo"], how="left", validate="many_to_one")
    R["in_candidates"] = [g in set(c) for g, c in zip(R.gene, R.candidates)]; U.to_parquet(OUT / "universe.parquet", index=False); R.to_parquet(OUT / "labels.parquet", index=False); cl = T.V.gene_clusters([sorted({g, *a, *b}) for g, a, b in zip(R.gene, R.nearest1, R.nearest_body)]); R["cl"] = cl; C["labels"] = {}
    R["label"] = R.label.replace({"crispri_k562": "crispri", "crispri_new": "crispri"}); R = R.drop_duplicates(["studyLocusId", "efo", "label", "gene"]); dup = R.groupby(["studyLocusId", "efo", "label"]).gene.transform("nunique"); C["rows_dropped_two_crispri_screens_disagree"] = int((dup > 1).sum()); R = R[dup == 1].reset_index(drop=True)
    R["use"] = ~(R.protein_trait & R.label.str.contains("coloc|gtex"))  # a pQTL, eQTL or sQTL label on a study of a protein's own level is left out (F39)
    R.to_parquet(OUT / "labels.parquet", index=False); k_ = R.studyLocusId + "|" + R.efo; sh = R.use & R.label.isin(["pqtl_coloc", "eqtl_coloc", "sqtl_coloc"]); ns = R.label.isin(["burden", "crispri", "metabolite"])
    for nm, m in (("strict_clean", R.strict & R.use & (R.biobank == "none")), ("strict", R.strict & R.use), ("wide_clean", R.use & (R.biobank == "none")), ("wide", R.use)):
        C["both_label_types_" + nm] = int(len(set(k_[m & sh]) & set(k_[m & ns])))
        C["labels"][nm] = {k: {"rows": int(len(g)), "genes": int(g.gene.nunique()), "clusters": int(g.cl.nunique()), "eff": round(float(len(g) ** 2 / (g.cl.value_counts() ** 2).sum()), 1), "not_candidate": int((~g.in_candidates).sum())} for k, g in R[m].groupby("label")}; print(nm, json.dumps(C["labels"][nm]), flush=True)
    json.dump(C, open(OUT / "counts.json", "w"), indent=1, default=int)


if __name__ == "__main__":
    main()
