#!/usr/bin/env bash
R=<audit copy of the repository>; export NEWBIO_ROOT=$NEWBIO_ROOT OMP_NUM_THREADS=6
S=$R/repo/scripts
for s in v52_08_clean_abc_ablation v54_03_ot_gene_collapsed v54_04_predeclared_omnibus v62_primary_rescue_biology v63_eqtl_augmentation v64_shap_mechanism v65_sting_seq_replication v66_class_eqtl_enrichment v67_mpra_variant_validation v69_chembl_temporal_holdout v70_onek1k_celltype; do
  $R/bin/run_sandboxed.sh L2_$s $S/04_biology python $s.py
done
for s in v51b_03_drug_matched v51b_06_ot_gold; do $R/bin/run_sandboxed.sh L2_$s $S/09_legacy python $s.py; done
