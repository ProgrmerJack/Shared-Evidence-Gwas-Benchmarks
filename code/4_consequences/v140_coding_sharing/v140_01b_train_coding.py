"""v140_01b — which published L2G 26.12 training loci hold a coding variant (rule of v101: a coding consequence for any gene). The 26.12 credible sets come without their variants, so each is matched to 25.12 by study, lead variant and method; without a match, VEP maximum >= 0.66 (missense) decides.
Writes results/v140_coding_sharing/l2g26_train_coding.npz.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v140_coding_sharing/ (F64); amendments named in its code: Amendment 48, Amendment 39, Amendment 35.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v114_l2g_matrix, v117_swap, v121_where_which, v122_second_method, v124_crispr_labels, v125_qtl_new_labels, v127_selection_cost, v129_true_value.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12/variant and 4 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v140_coding_sharing/v140_01b_train_coding.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/33_v140/v140_01b_train_coding.py
End of reproduction notes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v140_coding_sharing"; sys.path[:0] = [str(REPO / p) for p in ("code/4_consequences/v127_selection_cost", "code/1_core/v100_v104_corrected_pipeline")]
import v127_01_build as A  # noqa: E402
from v101_01_coverage import OT, pds  # noqa: E402

z = np.load(OUT / "l2g26_train.npz", allow_pickle=False); key = lambda s: s.astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True)  # noqa: E731
n = ds.dataset(str(REPO / "Data/ot_26_12/credible_set/00000000.parquet")).to_table(columns=["id", "chromosome", "studyId", "leadVariantId", "fineMappingMethod"], filter=pc.field("id").isin(z["sl"].tolist())).to_pandas().set_index("id").loc[z["sl"]].reset_index(); n["mk"] = key(n.fineMappingMethod)
m = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "variantId", "finemappingMethod"], pc.field("studyId").isin(sorted(set(n.studyId)))); m["mk"] = key(m.finemappingMethod); m = m.drop_duplicates(["studyId", "variantId", "mk"]); n = n.merge(m.rename(columns={"variantId": "leadVariantId"})[["studyId", "leadVariantId", "mk", "studyLocusId"]], on=["studyId", "leadVariantId", "mk"], how="left", validate="many_to_one")
V = A.B.read_sets(set(n.studyLocusId.dropna())); cod = A.coding_variants(set(V.variantId)); f = V.assign(c=V.variantId.isin(cod)).groupby("studyLocusId").c.any(); n["coding"] = n.studyLocusId.map(f); miss = n.coding.isna().to_numpy(); hi = z["vepmax"] >= .66; print("training loci", len(n), "matched", int((~miss).sum()), "| coding among matched", round(float(n.coding[~miss].astype(bool).mean()), 3), "| agreement of the VEP rule with the variant rule", round(float((n.coding[~miss].astype(bool).to_numpy() == hi[~miss]).mean()), 3))
np.savez_compressed(OUT / "l2g26_train_coding.npz", coding=np.where(miss, hi, n.coding.fillna(False).astype(bool)), chrom=n.chromosome.astype(str).to_numpy("U2"), matched=~miss)
