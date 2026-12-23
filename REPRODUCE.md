# REPRODUCE

How each result in FINDINGS.md is made, how to rerun it, and how the rerun is compared with the stored files.

## The map

`reproduce/manifest.yaml` lists, for every results folder, the code folder, the folders of earlier results and the raw inputs named in the code, and the ordered
steps. Each step gives its command, environment variables, interpreter, the log of the run that produced the stored
files, the logged runtime and its provenance: `log header` (the command line recorded in the log), `run script` (the
step line of the stage's shell script) or `not found in logs` (run without arguments, assumed). Where the stored files
came from an environment variable or a rerun chain, the manifest says so in `note`.

`reproduce/original_sha256.tsv` gives, for every moved file, its former path and its sha256 before and after the
reorganisation of 2026-12-18. Scripts that write their own sha256 into an output now record a
different value; the check ignores that field.

## Check mode

`python -m reproduce check <finding|stage|all>` copies code/, docs/, audit/, config/ and results/ to a scratch folder
(`work_dir` in config/paths.yaml; a copy-on-write copy where the file system allows it), links Data/, runs the stage's
check steps there under the memory cap, and compares every file the steps rewrote with the stored file. JSON, tables and
arrays: numbers within relative 1e-6 or absolute 1e-9, other values identical; Markdown and text: the sequence of
numbers, after removing paths of the code. Not compared: fields that record the run (script hashes, timings, dates),
figure files (they embed a creation time). A stage passes when every step exits as recorded and every rewritten file
passes. Check steps start from the deposited intermediates; `--all-steps` also reruns the steps that read raw inputs.

## Result of the last check (v100 to v148: 2026-12-18; v149 to v177: 2026-12-23; memory cap 5 GB per step)

| Finding | Results folder | Code | Check | Files | Time | Peak memory |
|---|---|---|---|---|---|---|
| F17 | v100_corrected | 1_core/v100_v104_corrected_pipeline, 1_core/v105_v117_frozen_label_tests | not checked | - | logged 19 min | - |
| F12, F15, F16, F18, F23, F26, F27 | v100_crispri_fix | 1_core/v100_v104_corrected_pipeline, 1_core/v105_v117_frozen_label_tests | PASS | 35/37 | 30 min | 1.5 GB |
| F11 | v101_counts | 1_core/v100_v104_corrected_pipeline | not checked | - | logged 5 min | - |
| F10, F11, F25, F29, F30 | v102 | 1_core/v100_v104_corrected_pipeline | PASS (with V102_WORKERS=2, see below) | 4/4 | 3 min | 7.3 GB |
| - | v103_ms | 1_core/v100_v104_corrected_pipeline | not checked | - | logged 109 s | - |
| F19, F20 | v104 | 1_core/v100_v104_corrected_pipeline | not checked | - | logged 23 min | - |
| F21 | v105 | 1_core/v105_v117_frozen_label_tests | not checked | - | logged 3 min | - |
| F22, F24 | v106 | 1_core/v105_v117_frozen_label_tests | not checked | - | logged 2.5 h | - |
| F6, F7, F10 | v107 | 1_core/v105_v117_frozen_label_tests | PASS | 3/3 | 102 s | 0.7 GB |
| F2, F6, F13 | v108 | 1_core/v105_v117_frozen_label_tests | not checked | - | logged 6 min | - |
| F3 | v108_l2g_retrain | 2_evidence_sharing/v108_v119_l2g_refits | not checked | - | logged 6 min | - |
| - | v109_crispri_fix | 1_core/v105_v117_frozen_label_tests | not checked | - | - | - |
| F5, F6 | v112 | 1_core/v112_independent_labels | PASS | 4/4 | 3 min | 3.3 GB |
| - | v113_burden_fix | 1_core/v105_v117_frozen_label_tests | not checked | - | logged 7 min | - |
| F8 | v113_l2g_drug | 2_evidence_sharing/v108_v119_l2g_refits | not checked | - | logged 37 min | - |
| F1, F4, F28 | v114_l2g_matrix | 2_evidence_sharing/v108_v119_l2g_refits | not checked | - | logged 25 min | - |
| F2, F7, F22 | v115_freeze | 1_core/v105_v117_frozen_label_tests | not checked | - | logged 3 min | - |
| F9 | v116_rs_confirm | 1_core/v105_v117_frozen_label_tests | PASS | 4/4 | 101 s | 1.6 GB |
| F24 | v117_pops | 1_core/v105_v117_frozen_label_tests | not checked | - | logged 1 s | - |
| F33, F34, F35 | v117_swap | 2_evidence_sharing/v117_v118_swap, 6_remedies/v135_remedy | not checked | - | logged 51 min | - |
| F1 | v118_matrix_inference | 2_evidence_sharing/v117_v118_swap | not checked | - | logged 45 min | - |
| F31, F32 | v119_external | 2_evidence_sharing/v108_v119_l2g_refits | not checked | - | logged 2.3 h | - |
| F36 | v120_ot2026 | 5_published_claims/v120_ot2026 | not checked | - | logged 3 min | - |
| F37, F38 | v121_where_which | 3_label_value/v121_where_which | PASS | 5/5 | 6 min | 4.6 GB |
| F41 | v122_second_method | 2_evidence_sharing/v122_second_method | PASS | 3/3 | 4 min | 5.0 GB |
| F42 | v123_swap_2612 | 2_evidence_sharing/v123_swap_2612 | not checked | - | logged 77 min | - |
| F40 | v124_crispr_labels | 3_label_value/v124_crispr_labels | not checked | - | - | - |
| F38, F39, F43 | v125_qtl_new_labels | 3_label_value/v125_qtl_new_labels, 3_label_value/v130_coincidence_audit | not checked | - | logged 35 min | - |
| F46, F47 | v126_headline | 2_evidence_sharing/v126_headline | PASS | 3/3 | 7 min | 5.0 GB |
| F49, F51 | v127_selection_cost | 4_consequences/v127_selection_cost | not checked | - | - | - |
| F44 | v128_third_method | 2_evidence_sharing/v128_third_method | not checked | - | - | - |
| F45 | v129_true_value | 3_label_value/v129_true_value | PASS | 2/2 | 4 min | 3.2 GB |
| F50 | v130_coincidence_audit | 3_label_value/v130_coincidence_audit | not checked | - | logged 3 min | - |
| F48, F54, F57 | v131_false_evidence | 4_consequences/v131_false_evidence | PASS | 2/2 | 16 min | 5.0 GB |
| F59, F60 | v132_training_cost | 4_consequences/v132_training_cost | not checked | - | - | - |
| F52 | v133_flames_mechanism | 4_consequences/v133_flames_mechanism | not checked | - | - | - |
| F53 | v134_downstream | 4_consequences/v134_downstream | not checked | - | logged 47 min | - |
| F55, F56 | v135_remedy | 6_remedies/v135_remedy | not checked | - | - | - |
| F61, F62 | v136_real_errors | 4_consequences/v136_real_errors | PASS | 3/3 | 8 min | 5.0 GB |
| F58 | v137_published_evidence | 5_published_claims/v137_published_evidence | PASS | 3/3 | 79 s | 0.7 GB |
| F65 | v138_replication | 4_consequences/v138_replication | PASS | 6/6 | 19 min | 5.0 GB |
| F63 | v139_gwas_same_loci | 4_consequences/v139_gwas_same_loci | PASS | 2/2 | 3 min | 5.0 GB |
| F64 | v140_coding_sharing | 4_consequences/v140_coding_sharing | not checked | - | - | - |
| F69 | v141_released_l2g | 4_consequences/v141_released_l2g | not checked | - | logged 20 min | - |
| F66 | v142_published_claims | 5_published_claims/v142_published_claims | PASS | 3/3 | 21 s | 3.0 GB |
| F68 | v143_caldera_mechanism | 6_remedies/v143_caldera_mechanism | not checked | - | - | - |
| F67 | v144_no_biology_check | 5_published_claims/v144_no_biology_check | PASS | 4/4 | 18 s | 1.2 GB |
| F73 | v145_masking_remedy | 6_remedies/v145_masking_remedy | PASS | 2/2 | 37 min | 0.5 GB |
| F70 | v146_known_truth_benchmark | 6_remedies/v146_known_truth_benchmark | PASS | 2/2 | 38 s | 0.8 GB |
| F71 | v147_calibration | 6_remedies/v147_calibration | PASS | 2/2 | 81 s | 3.9 GB |
| F72 | v148_benchmark_extended | 6_remedies/v148_benchmark_extended | PASS | 2/2 | 98 s | 0.9 GB |
| F74, F77 | v149_mr_protocol | 4_consequences/v149_mr_protocol | PASS | 5/5 | 62 s | 2.1 GB |
| F75 | v150_pegasus_dose | 4_consequences/v150_pegasus_dose | PASS | 2/2 | 2 s | 0.0 GB |
| F76 | v151_outcome_exposure | 4_consequences/v151_outcome_exposure | PASS | 2/2 | 4 s | 0.5 GB |
| F78 | v152_second_source | 4_consequences/v152_second_source | PASS | 4/4 | 72 s | 1.0 GB |
| F79 | v153_disease_mr | 4_consequences/v153_disease_mr | PASS | 4/4 | 12 s | 0.4 GB |
| F80 | v154_wrong_winner | 4_consequences/v154_wrong_winner | PASS | 4/4 | 60 s | 0.9 GB |
| F81 | v155_error_classes | 4_consequences/v155_error_classes | PASS | 5/5 | 25 s | 1.2 GB |
| F82 | v156_secreted | 4_consequences/v156_secreted | PASS | 4/4 | 19 s | 0.9 GB |
| F83 | v157_eqtl_scale | 4_consequences/v157_eqtl_scale | PASS | 6/6 | 50 s | 1.5 GB |
| F84 | v158_error_map | 4_consequences/v158_error_map | PASS | 8/8 | 2 min | 3.1 GB |
| F86 | v159_focus | 4_consequences/v159_focus | PASS | 4/4 | 14 s | 0.3 GB |
| F85 | v161_class_c_ld | 4_consequences/v161_class_c_ld | PASS | 6/6 | 92 s | 5.0 GB |
| F88 | v162_disease_mr_gtex | 4_consequences/v162_disease_mr_gtex | PASS | 6/6 | 7 min | 2.1 GB |
| F87 | v163_gwas_rank | 4_consequences/v163_gwas_rank | PASS | 2/2 | 45 s | 0.2 GB |
| F90 | v164_new_loci | 4_consequences/v164_new_loci | PASS | 7/7 | 7 min | 5.0 GB |
| F93 | v165_new_loci_mr | 4_consequences/v165_new_loci_mr | PASS | 10/10 | 64 s | 2.1 GB |
| F89 | v166_cases | 4_consequences/v166_cases | PASS | 3/3 | 8 s | 1.0 GB |
| F95 | v167_paper_screen | 4_consequences/v167_paper_screen | PASS | 10/10 | 2 min | 1.2 GB |
| F91 | v168_why_differ | 4_consequences/v168_why_differ | PASS | 2/2 | 14 s | 0.2 GB |
| F92, F94, F96 | v169_several_calls | 4_consequences/v169_several_calls | PASS | 6/6 | 4 min | 4.9 GB |
| F95 | v170_second_reading | 4_consequences/v170_second_reading | PASS | 1/1 | 2 s | 0.1 GB |
| F97 | v171_agreement | 4_consequences/v171_agreement | PASS | 3/3 | 11 s | 1.0 GB |
| F98 | v172_cs2g_all_loci | 4_consequences/v172_cs2g_all_loci | PASS | 1/1 | 22 s | 0.3 GB |
| F99 | v173_mr_steps | 4_consequences/v173_mr_steps | PASS | 2/2 | 6 s | 0.6 GB |
| - | v174_label_panel | panel | PASS | 7/7 | 7 s | 0.9 GB |
| F100 | v175_two_benchmarks | 4_consequences/v175_two_benchmarks | PASS | 1/1 | 4 s | 0.3 GB |
| F101, F102, F103, F104 | v176_wrong_calls | 4_consequences/v176_wrong_calls | PASS | 2/2 | 69 s | 1.3 GB |
| F105 | v177_donor_groups | 4_consequences/v177_donor_groups | PASS | 1/1 | 23 s | 1.0 GB |
| F14 | ng_v4_ms | 7_manuscript/ng_v4 | PASS | 1/1 | 2 s | 0.1 GB |
| - | ng_v5_ms | 7_manuscript/ng_v5 | not checked | - | - | - |

- v102: v102_03_B.py starts 8 worker processes and was killed at the 5 GB cap (the logged runs used 14 GB). With two workers, `FLAMES_STEP_CAPS=1 V102_WORKERS=2 python -m reproduce check v102`, it passes in a 7.3 GB peak. The worker count does not change the result: the bootstrap draws are made in the parent process and returned in order.

Seven steps reached the 5 GB cap and finished (v126_06, v131_05, v138_05, v139_03, v161_01, v164_01, v164_04: memory peak 5.0 GB), so they ran under memory pressure; their outputs passed.

Stages marked 'not checked' were not rerun: their analysis steps are long (logged time in the table) or start from
raw inputs. They can be run with `python -m reproduce run <stage> --all-steps` after `reproduce/fetch_data.py download`.

## Time and memory

Logged runtime of all 474 steps: 25.1 h; 190 steps have no recorded runtime, among them the longest model runs
(v132, v135, v140, v143, v145). Memory was not recorded in the logs; the check above gives the peak of each checked stage.
The step v102_03_B starts eight worker processes and needs more than 5 GB (the logged runs used 14 GB; 7.3 GB with V102_WORKERS=2).

## Data

`reproduce/data_sources.yaml` lists every input with origin, licence, the stages whose code names it, and every file
with size and sha256. Route `bundle`: in the Zenodo deposit; `fetch`: `reproduce/fetch_data.py` downloads it from the
official location and checks the sha256 (sources that come out of an archive carry a manual note); `exclude`: not read
by any step of code/. See ZENODO_MANIFEST.md for sizes and licences.

## Former locations

| Former folder | Now |
|---|---|
| `scripts/lib` | `code/lib` |
| `scripts/10_corrected` | `code/1_core/v100_v104_corrected_pipeline` |
| `scripts/11_v105` | `code/1_core/v105_v117_frozen_label_tests` |
| `scripts/12_v108` | `code/2_evidence_sharing/v108_v119_l2g_refits` |
| `scripts/14_v112` | `code/1_core/v112_independent_labels` |
| `scripts/16_v117` | `code/2_evidence_sharing/v117_v118_swap` |
| `scripts/17_v120` | `code/5_published_claims/v120_ot2026` |
| `scripts/18_v121` | `code/3_label_value/v121_where_which` |
| `scripts/18_v122` | `code/2_evidence_sharing/v122_second_method` |
| `scripts/18_v123` | `code/2_evidence_sharing/v123_swap_2612` |
| `scripts/19_v125` | `code/3_label_value/v125_qtl_new_labels` |
| `scripts/21_v124` | `code/3_label_value/v124_crispr_labels` |
| `scripts/22_ng_v5` | `code/7_manuscript/ng_v5` |
| `scripts/13_ng_v3` | `code/7_manuscript/ng_v3` |
| `scripts/15_ng_v4` | `code/7_manuscript/ng_v4` |
| `scripts/23_v126` | `code/2_evidence_sharing/v126_headline` |
| `scripts/23_v127` | `code/4_consequences/v127_selection_cost` |
| `scripts/23_v128` | `code/2_evidence_sharing/v128_third_method` |
| `scripts/24_v129` | `code/3_label_value/v129_true_value` |
| `scripts/25_v130` | `code/3_label_value/v130_coincidence_audit` |
| `scripts/26_v131` | `code/4_consequences/v131_false_evidence` |
| `scripts/27_v132` | `code/4_consequences/v132_training_cost` |
| `scripts/27_v133` | `code/4_consequences/v133_flames_mechanism` |
| `scripts/27_v134` | `code/4_consequences/v134_downstream` |
| `scripts/28_v135` | `code/6_remedies/v135_remedy` |
| `scripts/30_v136` | `code/4_consequences/v136_real_errors` |
| `scripts/31_v137` | `code/5_published_claims/v137_published_evidence` |
| `scripts/32_v138` | `code/4_consequences/v138_replication` |
| `scripts/32_v139` | `code/4_consequences/v139_gwas_same_loci` |
| `scripts/33_v140` | `code/4_consequences/v140_coding_sharing` |
| `scripts/33_v142` | `code/5_published_claims/v142_published_claims` |
| `scripts/34_v141` | `code/4_consequences/v141_released_l2g` |
| `scripts/34_v143` | `code/6_remedies/v143_caldera_mechanism` |
| `scripts/34_v144` | `code/5_published_claims/v144_no_biology_check` |
| `scripts/35_v145` | `code/6_remedies/v145_masking_remedy` |
| `scripts/35_v146` | `code/6_remedies/v146_known_truth_benchmark` |
| `scripts/35_v147` | `code/6_remedies/v147_calibration` |
| `scripts/36_v148` | `code/6_remedies/v148_benchmark_extended` |
| `scripts/01_leakage_core` | `archive/pre_audit_scripts/01_leakage_core` |
| `scripts/02_benchmarks` | `archive/pre_audit_scripts/02_benchmarks` |
| `scripts/03_mechanism` | `archive/pre_audit_scripts/03_mechanism` |
| `scripts/04_biology` | `archive/pre_audit_scripts/04_biology` |
| `scripts/05_tooling` | `archive/pre_audit_scripts/05_tooling` |
| `scripts/06_negative_tests` | `archive/pre_audit_scripts/06_negative_tests` |
| `scripts/09_legacy` | `archive/pre_audit_scripts/09_legacy` |
| `scripts/37_ng_v6`, `scripts/38_nc_v1` (manuscript build, left in place while the manuscript is written) | copied to `code/7_manuscript/ng_v6` and `code/7_manuscript/nc_v1` in the export |

`scripts/` keeps one link per former folder so that paths in the logs and the second-implementation code under
results/*/review/ still resolve. The run wrappers moved from scripts/10_corrected/ to code/lib/.
