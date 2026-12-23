#!/usr/bin/env bash
R=<audit copy of the repository>; export NEWBIO_ROOT=$NEWBIO_ROOT OMP_NUM_THREADS=8
S=$R/repo/scripts
$R/bin/run_sandboxed.sh L2_v48 $S/02_benchmarks python v48_logo_94trait.py
$R/bin/run_sandboxed.sh L2_v48b $S/02_benchmarks python v48b_loto.py
$R/bin/run_sandboxed.sh L2_v50_01 $S/02_benchmarks python v50_non_heme_01_build_truth.py
$R/bin/run_sandboxed.sh L2_v50_02 $S/02_benchmarks python v50_non_heme_02_feature_eval.py
$R/bin/run_sandboxed.sh L2_v51_01 $S/09_legacy python v51_01_pooled_non_heme.py
$R/bin/run_sandboxed.sh L2_v58 $S/02_benchmarks python v58_real_features_e2g.py
$R/bin/run_sandboxed.sh L2_v90 $S/06_negative_tests python v90_trackB_model_search.py
$R/bin/run_sandboxed.sh L2_v91 $S/06_negative_tests python v91_e2g_genuine_advantage.py
$R/bin/run_sandboxed.sh L2_v92 $S/06_negative_tests python v92_maxpower_leakageclean.py
$R/bin/run_sandboxed.sh L2_v93 $S/03_mechanism python v93_audit_tf_enrichment_limb.py
$R/bin/run_sandboxed.sh L2_v95 $S/03_mechanism python v95_benchmark_ascertainment.py
$R/bin/run_sandboxed.sh L2_v96 $S/03_mechanism python v96_method_failure_on_constrained_TF.py
$R/bin/run_sandboxed.sh L2_v68 $S/02_benchmarks python v68_logo_bench_resource.py
