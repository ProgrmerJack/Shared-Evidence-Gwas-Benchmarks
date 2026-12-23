# `results/` — organized by purpose

Result outputs are grouped into thematic subfolders mirroring [`../scripts/README.md`](../scripts/README.md).
**★ = backs a manuscript number.** Scripts resolve these paths automatically via a leaf→group
map, so I/O stays correct after grouping. The exact number→script→output map is in
[`../REPRODUCE.md`](../REPRODUCE.md).

| Folder | Contents |
|---|---|
| **`00_intermediates/`** | shared/derived inputs read by load-bearing scripts: `benchmark/` (scored benchmark tables), `revision_v3/` (`benchmark_with_abc.tsv`, `benchmark_with_l2g_2025.tsv`, `ot_gold_standard_benchmark.tsv`), `augmentation/`, `comparison/`, `validation/`, `revision*/`. `flames_scores/` and `shap_values/` are large (**git-excluded**). |
| **`01_leakage_core/`** ★ | `v61_pivot/` (primary 63.5/47.8), `v60_unified_audit/`, `v76_loo/`, `v54_reuse_strat/`, `v59_per_method/` |
| **`02_benchmarks/`** ★ | `v48_analyses/` (ENCODE E2G), `v50_non_heme/` (T2D+CAD), `v56_zeroshot/`, `v58_real_e2g/`, `v68_logo_bench/`, `v80_flames_native/` |
| **`03_biology/`** ★/○ | `v52_strengthen/` (six-axis, clean ABC), `v55_external/`, `v62_primary_biology/`, `v63_eqtl_augmentation/`, `v64_shap/`, `v65_sting_replication/`, `v66_class_eqtl/`, `v67_mpra/`, `v69_chembl_temporal/`, `v70_onek1k/` |
| **`09_legacy/`** ◇ | exploratory passes, provenance only: `v28`–`v53` analyses, `v51b_matched/`, `v53_corrections/`, and loose legacy TSVs |

`data_index.md` is the cross-asset data catalogue. The mechanism-pillar outputs are vendored
under `../newbio/results/`.
