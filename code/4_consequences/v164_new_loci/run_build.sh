#!/usr/bin/env bash
# v164: usage run_build.sh [step ...]; steps in order: labels calls counts forecast fit analysis verify summary. Each step under a 5 GB memory cap with 1 GB swap; at most four threads.
# 'labels' (v164_00, frozen) is not part of the default run.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2
export RUN_LOG_DIR=logs/v164 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
H=code/4_consequences/v164_new_loci
cap() { systemd-run --user --scope --quiet -p MemoryMax=5G -p MemorySwapMax=1G nice -n 10 code/lib/run_logged.sh "$@"; }
for s in ${*:-calls counts forecast fit analysis verify summary}; do
  case $s in
    labels) systemd-run --user --scope --quiet -p MemoryMax=6G nice -n 10 code/lib/run_logged.sh v164_00_labels .venv/bin/python -P $H/v164_00_labels.py ;;
    calls|counts|forecast) cap "v164_01_$s" .venv/bin/python -P $H/v164_01_build.py "$s" ;;
    fit) cap v164_02_fit .venv_xgb341/bin/python -P $H/v164_02_fit.py ;;
    analysis) cap v164_03_analysis .venv/bin/python -P $H/v164_03_analysis.py ;;
    verify) cap v164_04_verify .venv_xgb341/bin/python -P $H/v164_04_verify.py ;;
    summary) cap v164_05_summary .venv/bin/python -P $H/v164_05_summary.py ;;
    *) echo "unknown step $s"; exit 2 ;;
  esac || { echo "step $s failed"; exit 1; }
done
