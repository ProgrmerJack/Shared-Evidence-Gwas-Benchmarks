"""v136_00 — Amendment 44: cis-pQTL credible sets as loci with a known gene (the gene that encodes the protein), Open Targets 25.12. Counts and flags only: no colocalisation, no pick.
Loci: studyType pqtl, not flagged trans, lead within 1 Mb of the TSS of the encoding gene and that gene among the candidates (protein-coding, TSS within 500 kb of the lead, as in every panel of the project).
Flags: seen = gene among the 560 of the protein GWAS loci of v125 (post hoc result F57 is known there); cod_true / cod_other = a protein-altering variant of the encoding / of another candidate gene in the credible set
(epitope effects, or another gene acting on the protein); para = a human paralogue of the encoding gene among the candidates (cross-reaction). Also draws the loci of the feature gate (released GWAS rows).
Writes results/v136_real_errors/{loci,cand,var,vtc,gate_loci}.parquet, counts_loci.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v136_real_errors/ (F61, F62); amendments named in its code: Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/target, Data/ot_25_12/variant, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v136_real_errors/v136_00_loci.py  (logged runtime 3 min, logs/v136/v136_00_loci.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/30_v136/v136_00_loci.py
End of reproduction notes.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v136_real_errors"; sys.path[:0] = [str(REPO / p) for p in ("code/2_evidence_sharing/v108_v119_l2g_refits", "code/1_core/v100_v104_corrected_pipeline")]
import v113_lib as T  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402

OT = T.M.OT; CS = sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))); ALTER = {"SO_0001583", "SO_0001587", "SO_0001578", "SO_0002012", "SO_0001589", "SO_0001821", "SO_0001822", "SO_0001818", "SO_0001574", "SO_0001575"}  # missense, stop gained, stop lost, start lost, frameshift, inframe insertion / deletion, protein altering, splice acceptor / donor
NGATE = 1500


def sets(flt, cols):
    return pd.concat([ds.dataset(f, format="parquet").to_table(columns=cols, filter=flt).to_pandas() for f in CS], ignore_index=True)


def variants(ids):
    o = []; ids = pa.array(sorted(ids))
    for f in CS:
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "locus"], filter=pc.field("studyLocusId").isin(ids))
        if len(t):
            l = t["locus"].combine_chunks(); s = pc.list_flatten(l); o.append(pa.table({"studyLocusId": t["studyLocusId"].combine_chunks().take(pc.list_parent_indices(l)), "variantId": pc.struct_field(s, "variantId"), "pip": pc.fill_null(pc.struct_field(s, "posteriorProbability"), 0.0)}))
    return pa.concat_tables(o).to_pandas()


def consequences(vs):
    """variant x gene: distances, score, biotype, consequence ids, for the variants needed."""
    o = []; vs = pa.array(sorted(vs))
    for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/variant/*.parquet"))):
        for b in ds.dataset(f, format="parquet").to_batches(columns=["variantId", "transcriptConsequences"], filter=pc.field("variantId").isin(vs), batch_size=20000):
            if b.num_rows:
                l = b.column("transcriptConsequences"); s = l.flatten(); g = lambda k: pc.struct_field(s, k); cons = g("variantFunctionalConsequenceIds"); o.append(pa.table({"variantId": b.column("variantId").take(pc.list_parent_indices(l)), "gene": g("targetId"), "dtss": g("distanceFromTss"), "dfoot": g("distanceFromFootprint"), "score": g("consequenceScore"), "biotype": g("biotype"), "aa": pc.is_valid(g("aminoAcidChange")), "cons": pc.binary_join(pc.cast(cons, pa.list_(pa.string())), "|")}))
    return pa.concat_tables(o).to_pandas()


def main():
    g = genes_pc().drop_duplicates("gene").set_index("gene"); st = ds.dataset(sorted(glob.glob(str(OT / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "studyType", "projectId", "geneId", "traitFromSource"], filter=pc.field("studyType") == "pqtl").to_pandas().drop_duplicates("studyId").set_index("studyId")
    L = sets(pc.field("studyType") == "pqtl", ["studyLocusId", "studyId", "variantId", "chromosome", "position", "confidence", "isTransQtl", "credibleSetlog10BF", "pValueMantissa", "pValueExponent"]); C = {"pqtl_sets": len(L)}; L = L[L.isTransQtl.ne(True)]; L["gene"] = L.studyId.map(st.geneId); L["source"] = L.studyId.map(st.projectId); L["assay"] = L.studyId.map(st.traitFromSource); C["not_trans"] = len(L); L = L[L.gene.isin(g.index)]; C["gene_protein_coding"] = len(L)
    L["chromosome"] = L.chromosome.astype(str); L = L[(L.chromosome == L.gene.map(g.chrom).astype(str)) & ((L.position - L.gene.map(g.tss)).abs() <= 1_000_000) & (L.chromosome != "X")].reset_index(drop=True); C["cis_1Mb_autosomes"] = len(L); by = {c: x.reset_index().sort_values("tss") for c, x in g.groupby("chrom")}; cand = []
    for r in L.itertuples(index=False):
        x = by[r.chromosome]; t = x.tss.to_numpy(); x = x.iloc[np.searchsorted(t, r.position - 500_000):np.searchsorted(t, r.position + 500_000, side="right")]; a, b = x.start.to_numpy(), x.end.to_numpy(); d = np.where((a <= r.position) & (r.position <= b), 0, np.minimum(np.abs(a - r.position), np.abs(b - r.position))); cand.append(pd.DataFrame({"studyLocusId": r.studyLocusId, "gene": x.gene.to_numpy(), "dbody": d, "dtss": np.abs(x.tss.to_numpy() - r.position)}))
    K = pd.concat(cand, ignore_index=True).sort_values(["studyLocusId", "dbody", "dtss", "gene"]); K["rank"] = K.groupby("studyLocusId").cumcount(); ok = set(K.studyLocusId + "|" + K.gene); L = L[(L.studyLocusId + "|" + L.gene).isin(ok)].reset_index(drop=True); C["encoding_gene_is_candidate"] = len(L); K = K[K.studyLocusId.isin(set(L.studyLocusId))].sort_values(["studyLocusId", "gene"]).reset_index(drop=True)
    rng = np.random.default_rng(44); F = sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))); ids = np.unique(np.concatenate([ds.dataset(f, format="parquet").to_table(columns=["studyLocusId"])["studyLocusId"].to_numpy() for f in F[:3]])); gt = set(rng.choice(ids, NGATE, replace=False)); GL = sets(pc.field("studyLocusId").isin(pa.array(sorted(gt))), ["studyLocusId", "variantId", "chromosome", "position", "confidence"]); GL.to_parquet(OUT / "gate_loci.parquet", index=False)
    V = variants(set(L.studyLocusId) | gt); W = consequences(set(V.variantId) | set(L.variantId) | set(GL.variantId)); W.to_parquet(OUT / "vtc.parquet", index=False); V.to_parquet(OUT / "var.parquet", index=False); C["variant_rows"], C["variants_without_annotation"] = len(V), int((~V.variantId.drop_duplicates().isin(set(W.variantId))).sum())
    alt = W[[any(a in ALTER for a in str(c).split("|")) for c in W.cons]][["variantId", "gene"]].drop_duplicates(); m = V[V.studyLocusId.isin(set(L.studyLocusId))].merge(alt, on="variantId"); m = m.groupby(["studyLocusId", "gene"]).pip.sum().rename("pip_alter").reset_index(); K = K.merge(m, on=["studyLocusId", "gene"], how="left").fillna({"pip_alter": 0.0}); tr = dict(zip(L.studyLocusId, L.gene)); K["truth"] = K.gene == K.studyLocusId.map(tr)
    P = {}
    for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/target/*.parquet"))):
        for r in ds.dataset(f, format="parquet").to_table(columns=["id", "homologues"], filter=pc.field("biotype") == "protein_coding").to_pylist():
            P[r["id"]] = {h["targetGeneId"] for h in r["homologues"] or [] if h["speciesId"] == "9606" and "paralog" in h["homologyType"]}
    K["para"] = [a in P.get(tr[s], ()) for s, a in zip(K.studyLocusId, K.gene)]; seen = set(pd.read_parquet(REPO / "results/v125_qtl_new_labels/panel.parquet").query("set == 'protein'").gene); a = K[K.truth].set_index("studyLocusId"); o = K[~K.truth].groupby("studyLocusId"); L["cod_true"] = L.studyLocusId.map(a.pip_alter); L["cod_other"] = L.studyLocusId.map(o.pip_alter.max()).fillna(0); L["para"] = L.studyLocusId.map(o.para.any()).fillna(False).astype(bool); L["rank_true"] = L.studyLocusId.map(a["rank"]); L["n_cand"] = L.studyLocusId.map(K.groupby("studyLocusId").size()); L["seen"] = L.gene.isin(seen)
    # one locus per gene: its strongest signal (largest Bayes factor); UKB-PPP if the gene has one there, else Sun 2018
    o_ = L.assign(p=(L.source != "UKB_PPP_EUR").astype(int)).sort_values(["p", "credibleSetlog10BF", "studyLocusId"], ascending=[True, False, True]).drop_duplicates("gene").studyLocusId; L["first"] = L.studyLocusId.isin(set(o_)); pos = L.sort_values(["chromosome", "position"]); L["block"] = ((pos.chromosome != pos.chromosome.shift()) | (pos.position - pos.position.shift() > 1_000_000)).cumsum().reindex(L.index)  # loci closer than 1 Mb form one block for the bootstrap
    L.to_parquet(OUT / "loci.parquet", index=False); K.to_parquet(OUT / "cand.parquet", index=False)
    for (s, k), q in L.groupby(["source", "seen"]):
        C[f"{s}, gene {'seen' if k else 'new'}"] = {"sets": len(q), "genes": int(q.gene.nunique()), "nearest_is_true_pct": round(100 * float((q.rank_true == 0).mean()), 1), "altering_variant_in_true_gene_pct": round(100 * float((q.cod_true > .01).mean()), 1), "in_another_candidate_pct": round(100 * float((q.cod_other > .01).mean()), 1), "paralogue_among_candidates_pct": round(100 * float(q.para.mean()), 1)}
    for k in (False, True):
        q = L[L["first"] & (L.seen == k)]; C[f"ONE LOCUS PER GENE, gene {'seen' if k else 'new'}"] = {"loci": len(q), "from_ukb_ppp": int((q.source == "UKB_PPP_EUR").sum()), "blocks": int(q.block.nunique()), "nearest_is_true_pct": round(100 * float((q.rank_true == 0).mean()), 1), "altering_variant_in_true_gene_pct": round(100 * float((q.cod_true > .01).mean()), 1), "in_another_candidate_pct": round(100 * float((q.cod_other > .01).mean()), 1), "paralogue_among_candidates_pct": round(100 * float(q.para.mean()), 1)}
    C["confidence"] = L.confidence.value_counts().to_dict(); json.dump(C, open(OUT / "counts_loci.json", "w"), indent=1); print(json.dumps(C, indent=1))


if __name__ == "__main__":
    main()
