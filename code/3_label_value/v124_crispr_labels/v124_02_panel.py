"""v124_02 - fixes the label panel of Amendment 31 and prints COUNTS ONLY (no pick is compared with a label). Writes results/v124_crispr_labels/{labels.parquet, counts.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v124_crispr_labels/ (F40); amendments named in its code: Amendment 31, Amendment 32.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v124_crispr_labels/v124_02_panel.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/21_v124/v124_02_panel.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v124_lib as X  # noqa: E402
from v107_01_matched import contam_set  # noqa: E402
from v112_03_analysis import gold  # noqa: E402

PK = ["nearest1", "nearest_body"]


def main():
    K = X.loci(); L = pd.read_parquet(X.OUT / "links.parquet"); L = L[L.coding]; pr = ~L.dataset.isin(X.OUT_OF_PRIMARY); gs, gl = gold(); ex = contam_set() | gs
    P = X.new_rows(K, L[pr & ~L.promoter]); P["excluded_gene"] = P.gene.isin(ex); P["cluster"] = X.clusters(P, PK); c = lambda r: X.size(r, X.clusters(r, PK)) if len(r) else {"rows": 0}  # noqa: E731
    res = {"PRIMARY": c(P), "primary_without_genes_known_to_L2G": c(P[~P.excluded_gene]), "primary_relevant_trait": c(P[P.relevant]), "primary_UKB": c(P[P.universe == "UKB"]), "primary_FinnGen": c(P[P.universe == "FinnGen"]), "primary_other_cohorts": c(P[P.universe == "other"]),
           "screen": {}, "with_promoters": c(X.new_rows(K, L[pr])), "all_screens": c(X.new_rows(K, L[~L.promoter])),
           "gene_also_labelled_by_burden_or_K562": int(P.gene.isin({g for s in ("call_burden", "call_crispri", "call_crispri_ho") for v in K[s] for g in v}).sum())}
    for s in sorted(L.dataset.unique()):
        q = L[(L.dataset == s) & ~L.promoter]; r = X.new_rows(K, q); res["screen"][s] = {**c(r), "rows_before_removing_known_loci": len(X.new_rows(K, q, keep_known=True)), "rows_relevant_trait": int(r.relevant.sum()), "in_primary": s not in X.OUT_OF_PRIMARY}
    for nm, ex_ in (("old_K562_all_genes", False), ("old_K562_without_genes_known_to_L2G", True)):
        r = K[(K.call_crispri.str.len() == 1) & (K.l2g_top.str.len() > 0)].copy(); r["gene"] = r.call_crispri.str[0]; res[nm] = c(r[~r.gene.isin(ex)] if ex_ else r)
    n = P.candidates.str.len(); res["candidates_per_locus_median"] = float(n.median())
    M = pd.read_parquet(X.OUT / "map.parquet"); m = M[M.studyLocusId.isin(P.studyLocusId)]; res["max_pip_of_variant_in_element_median"] = float(m.groupby("studyLocusId").pip.max().median())
    P.drop(columns=["l2g_top", "call_burden", "call_crispri", "call_crispri_ho"]).to_parquet(X.OUT / "labels.parquet", index=False); json.dump(res, open(X.OUT / "counts.json", "w"), indent=1); print(json.dumps(res))


if __name__ == "__main__":
    main()
