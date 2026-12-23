"""v140_01 — L2G 26.12: feature rows for the label loci of Amendment 48 and the published training table as arrays. Nothing is fitted or scored. Run with .venv_xgb341.
Label loci: filtered BURDEN, CRISPRI, METAB, MENDEL rows and QTL-built rows of v132, and CODING_OWN rows of v127 (a coding variant of the locus lies in the named gene), carried to 26.12 by study, lead variant and fine-mapping method (v119, v126).
Writes results/v140_coding_sharing/{l2g26.npz,l2g26_units.parquet,l2g26_train.npz}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v140_coding_sharing/ (F64); amendments named in its code: Amendment 48, Amendment 39, Amendment 35.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v114_l2g_matrix, v117_swap, v119_external, v121_where_which, v122_second_method, v124_crispr_labels, v125_qtl_new_labels, v127_selection_cost, v129_true_value, v132_training_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12/variant and 5 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v140_coding_sharing/v140_01_l2g26_data.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/33_v140/v140_01_l2g26_data.py
End of reproduction notes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v140_coding_sharing"; sys.path[:0] = [str(REPO / p) for p in ("code/2_evidence_sharing/v108_v119_l2g_refits", "code/1_core/v100_v104_corrected_pipeline", "code/1_core/v105_v117_frozen_label_tests", "code/4_consequences/v132_training_cost")]
import v119_lib as B  # noqa: E402
from v101_01_coverage import OT, pds  # noqa: E402
from v102_lib import gene_clusters  # noqa: E402

P = pd.read_parquet(REPO / "results/v132_training_cost/rows.parquet"); P = P[P.type.isin(["BURDEN", "CRISPRI", "METAB", "MENDEL", "EQTL", "SQTL", "PQTL"])]; C = pd.read_parquet(REPO / "results/v127_selection_cost/rows.parquet"); C = C[C.type == "CODING_OWN"]; P = pd.concat([P, C], ignore_index=True)[["studyLocusId", "chromosome", "position", "gene", "type", "cands", "body", "d_called", "rank", "coding_in_set"]]; print(P.groupby("type").agg(r=("gene", "size"), g=("gene", "nunique"), coding=("coding_in_set", "mean")).round(2))
m = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "variantId", "finemappingMethod"], pc.field("studyLocusId").isin(sorted(set(P.studyLocusId)))); m["mk"] = B.method_key(m.finemappingMethod); n = B.credible26(["id", "studyId", "leadVariantId", "fineMappingMethod"], pc.field("studyId").isin(sorted(set(m.studyId)))); n["mk"] = B.method_key(n.fineMappingMethod); n = n.rename(columns={"leadVariantId": "variantId"}); n = n[~n.duplicated(["studyId", "variantId", "mk"], keep=False)]; m = m.merge(n[["studyId", "variantId", "mk", "id"]], on=["studyId", "variantId", "mk"], how="inner", validate="one_to_one"); P = P.merge(m[["studyLocusId", "id"]], on="studyLocusId", how="inner"); print("rows carried to 26.12", P.type.value_counts().to_dict(), flush=True)
F = B.feature_matrix(set(P.id)); u = P.drop_duplicates("studyLocusId"); M = pd.read_parquet(REPO / "results/v132_training_cost/master.parquet", columns=["studyLocusId", "gene", "dbody", "dtss"])
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
g = genes_pc().drop_duplicates("gene").set_index("gene"); e = u[["studyLocusId", "id", "position", "cands"]].explode("cands").rename(columns={"cands": "geneId", "id": "credibleSetId"}); h = g.loc[e.geneId]; a, b, q = h.start.to_numpy(), h.end.to_numpy(), e.position.to_numpy(); e["tb"] = np.where((a <= q) & (q <= b), 0, np.minimum(abs(a - q), abs(b - q))) * 1e8 + abs(h.tss.to_numpy() - q)
F = F.merge(e[["studyLocusId", "credibleSetId", "geneId", "tb"]], on=["credibleSetId", "geneId"], how="inner").sort_values(["studyLocusId", "geneId"]).reset_index(drop=True); sl, start, k = np.unique(F.studyLocusId.to_numpy(str), return_index=True, return_counts=True); P = P[P.studyLocusId.isin(set(sl))].reset_index(drop=True); ix = pd.Index(F.studyLocusId + "|" + F.geneId); P["hit"] = ix.get_indexer(P.studyLocusId + "|" + P.gene); P = P[P.hit >= 0].reset_index(drop=True); P["cl"] = gene_clusters([sorted({x, *y}) for x, y in zip(P.gene, P.body)])
t = P[P.type.isin(["BURDEN", "CRISPRI", "METAB", "MENDEL"])].drop_duplicates(["type", "gene"]).chromosome.value_counts(); load = np.zeros(8); gm = {str(c): 0 for c in [*range(1, 23), "X", "Y"]}
for c, z in sorted(t.items(), key=lambda x: (-x[1], x[0])):
    i = int(load.argmin()); gm[str(c)] = i; load[i] += z
P["group"] = P.chromosome.astype(str).map(gm); P["u"] = P.groupby(["type", "gene"], sort=True).ngroup(); U = P.groupby("u").agg(type=("type", "first"), gene=("gene", "first"), group=("group", "first"), n=("gene", "size"), cl=("cl", "first")).reset_index(drop=True); U.to_parquet(OUT / "l2g26_units.parquet", index=False)
np.savez_compressed(OUT / "l2g26.npz", X=F[B.FEATS].to_numpy(np.float32), gene=F.geneId.to_numpy("U15"), tb=F.tb.to_numpy(float), sl=sl, start=start, n=k, feats=np.array(B.FEATS), r_locus=pd.Index(sl).get_indexer(P.studyLocusId), r_hit=P.hit.to_numpy(), r_u=P.u.to_numpy(), r_coding=P.coding_in_set.to_numpy(bool)); P.assign(x=1).groupby(["type", "coding_in_set"]).agg(loci=("x", "sum"), genes=("gene", "nunique")).to_csv(sys.stdout)
d, _ = B.splits(); ch = B.credible26(["id", "chromosome"], pc.field("id").isin(sorted(set(d.credibleSetId)))).set_index("id").chromosome.astype(str); d["group"] = d.credibleSetId.map(ch).map(gm); w = B.unit_weights(d); d = d.assign(w=w).sort_values(["credibleSetId", "geneId"]).reset_index(drop=True); s, st, kk = np.unique(d.credibleSetId.to_numpy(str), return_index=True, return_counts=True)
v = ds = None
import pyarrow.dataset as pads  # noqa: E402
sys.path.insert(0, str(REPO / "code/4_consequences/v127_selection_cost")); import v127_01_build as V1  # noqa: E402
cv = pads.dataset(str(B.D26 / "credible_set/00000000.parquet")); lc = "locus" if "locus" in cv.schema.names else None; print("26.12 credible-set columns", cv.schema.names)
np.savez_compressed(OUT / "l2g26_train.npz", X=d[B.FEATS].to_numpy(np.float32), y=d.goldStandardSet.to_numpy(np.int8), w=d.w.to_numpy(), group=d.group.fillna(-1).to_numpy(int), sl=s, start=st, n=kk, gene=d.geneId.to_numpy("U15"), vepmax=np.maximum.reduceat(d.vepMaximum.to_numpy(), st)); print("training loci", len(s))
