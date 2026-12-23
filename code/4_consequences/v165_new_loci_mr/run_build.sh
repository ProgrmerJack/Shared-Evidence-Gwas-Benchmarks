#!/usr/bin/env bash
# v165: plan and forecast, outcome fetch, outcome files, SMR runs, analysis, separate recomputation, summary. Every step under a 5 GB memory cap with 1 GB swap (a live process shares this machine).
# Needs the unpacked eQTLGen, GTEx, LD and SMR files of v149 (code/4_consequences/v149_mr_protocol/run_build.sh unpack) and the per-chromosome files of v162_01 (v162 run_build.sh prepare).
# Usage: run_build.sh [step ...]. To stop: kill this script first, then its service (FAILURES.md 2026-12-19).
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2
export RUN_LOG_DIR=logs/v165 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
H=code/4_consequences/v165_new_loci_mr; PY=".venv/bin/python -P -B"
cap() { systemd-run --user --scope --quiet -p MemoryMax=5G -p MemorySwapMax=1G nice -n 10 code/lib/run_logged.sh "$@"; }
# long steps run as a user service, so a closed session does not kill them; one output per study or run is kept, so a rerun resumes
svc() { systemd-run --user --wait --collect --quiet --unit="v165-$1" --working-directory="$PWD" -p MemoryMax=5G -p MemorySwapMax=1G -p Nice=10 -E RUN_LOG_DIR=logs/v165 -E OMP_NUM_THREADS=1 -E OPENBLAS_NUM_THREADS=1 code/lib/run_logged.sh "$@"; }
steps="${*:-plan fetch ma gtex eqtlgen selfcheck dry analysis verify summary provenance}"
for s in $steps; do
  case $s in
    plan) cap v165_01_plan $PY $H/v165_01_plan.py ;;
    fetch) svc v165_02_fetch $PY $H/v165_02_fetch.py ;;
    provenance) cap v165_02_provenance $PY $H/v165_02_fetch.py provenance ;;
    ma) cap v165_03_ma $PY $H/v165_03_smr.py ma ;;
    gtex|eqtlgen|selfcheck) svc v165_03_$s $PY $H/v165_03_smr.py $s ;;
    dry) cap v165_04_dry $PY $H/v165_04_analysis.py --dry ;;
    analysis) cap v165_04_analysis $PY $H/v165_04_analysis.py ;;
    verify) cap v165_05_verify $PY $H/v165_05_verify.py ;;
    summary) cap v165_06_summary $PY $H/v165_06_summary.py ;;
    *) echo "unknown step $s"; false ;;
  esac || { echo "step $s failed"; exit 1; }
done
