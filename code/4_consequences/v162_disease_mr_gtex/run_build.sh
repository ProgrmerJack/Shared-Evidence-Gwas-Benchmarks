#!/usr/bin/env bash
# v162: GTEx-wide number of tests and per-chromosome files, SMR runs, label-free forecast, analysis, separate recomputation, summary. Every step under a 5 GB memory cap with 1 GB swap (a live
# process shares this machine). Needs the unpacked GTEx, LD and SMR files of v149 (code/4_consequences/v149_mr_protocol/run_build.sh unpack) and the outcome files of v149 and v153 in data_cache/.
# Usage: run_build.sh [step ...]
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2
export RUN_LOG_DIR=logs/v162 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
H=code/4_consequences/v162_disease_mr_gtex
cap() { systemd-run --user --scope --quiet -p MemoryMax=5G -p MemorySwapMax=1G nice -n 10 code/lib/run_logged.sh "$@"; }
# long steps run as a user service, so a closed session does not kill them; one output per outcome file is kept, so a rerun resumes
svc() { systemd-run --user --wait --collect --quiet --unit="v162-$1" --working-directory="$PWD" -p MemoryMax=5G -p MemorySwapMax=1G -p Nice=10 -E RUN_LOG_DIR=logs/v162 -E OMP_NUM_THREADS=1 -E OPENBLAS_NUM_THREADS=1 code/lib/run_logged.sh "$@"; }
[ -x data_cache/v149_mr_protocol/smr_bin/smr-1.4.3-linux-x86_64/smr ] || code/4_consequences/v149_mr_protocol/run_build.sh unpack || exit 1
steps="${*:-prepare disease protein selfcheck forecast analysis verify summary}"
for s in $steps; do
  case $s in
    prepare) cap v162_01_prepare .venv/bin/python -I $H/v162_01_prepare.py ;;
    disease|protein|selfcheck) svc v162_02_$s .venv/bin/python -I $H/v162_02_smr.py $s ;;
    forecast) cap v162_03_forecast .venv/bin/python -I $H/v162_03_forecast.py ;;
    dry) cap v162_04_dry .venv/bin/python -I $H/v162_04_analysis.py --dry ;;
    analysis) cap v162_04_analysis .venv/bin/python -I $H/v162_04_analysis.py ;;
    verify) cap v162_05_verify .venv/bin/python -I $H/v162_05_verify.py ;;
    summary) cap v162_06_summary .venv/bin/python -I $H/v162_06_summary.py ;;
  esac || { echo "step $s failed"; exit 1; }
done
