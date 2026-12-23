#!/usr/bin/env bash
# v153, label-free part: SMR probe list, counts and forecast, outcome fetch, outcome files, SMR runs. Every step under a 5 GB memory cap with 1 GB swap (a live process shares this
# machine). Needs the unpacked eQTLGen, GTEx, LD and SMR files of v149 (code/4_consequences/v149_mr_protocol/run_build.sh unpack). Usage: run_build.sh [step ...]
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2
export RUN_LOG_DIR=logs/v153 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
H=code/4_consequences/v153_disease_mr
cap() { systemd-run --user --scope --quiet -p MemoryMax=5G -p MemorySwapMax=1G nice -n 10 code/lib/run_logged.sh "$@"; }
# long steps run as a user service, so a closed session does not kill them; one output per study / run is kept, so a rerun resumes
svc() { systemd-run --user --wait --collect --quiet --unit="v153-$1" --working-directory="$PWD" -p MemoryMax=5G -p MemorySwapMax=1G -p Nice=10 -E RUN_LOG_DIR=logs/v153 -E OMP_NUM_THREADS=1 -E OPENBLAS_NUM_THREADS=1 code/lib/run_logged.sh "$@"; }
[ -x data_cache/v149_mr_protocol/smr_bin/smr-1.4.3-linux-x86_64/smr ] || code/4_consequences/v149_mr_protocol/run_build.sh unpack || exit 1
steps="${*:-probes counts pilot selfcheck fetch ma eqtlgen gtex provenance}"
for s in $steps; do
  case $s in
    probes) cap v153_03_probes .venv/bin/python -I $H/v153_03_smr.py probes ;;
    counts) cap v153_00_counts .venv/bin/python -I $H/v153_00_counts.py ;;
    pilot) cap v153_00_pilot_select .venv/bin/python -I $H/v153_00_pilot.py select && svc v153_01_fetch_pilot .venv/bin/python -I $H/v153_01_fetch.py --studies results/v153_disease_mr/pilot_studies.txt \
             && cap v153_02_ma_pilot .venv/bin/python -I $H/v153_02_ma.py && svc v153_03_eqtlgen_pilot .venv/bin/python -I $H/v153_03_smr.py eqtlgen && cap v153_00_pilot_rate .venv/bin/python -I $H/v153_00_pilot.py rate ;;
    selfcheck) cap v153_01_selfcheck .venv/bin/python -I $H/v153_01_fetch.py --selfcheck "${SELFCHECK_STUDY:-GCST90265607}" ;;
    fetch) svc v153_01_fetch .venv/bin/python -I $H/v153_01_fetch.py --full-only-clean-primary ;;
    ma) cap v153_02_ma .venv/bin/python -I $H/v153_02_ma.py ;;
    eqtlgen|gtex) svc v153_03_$s .venv/bin/python -I $H/v153_03_smr.py $s ;;
    provenance) cap v153_07_provenance .venv/bin/python -I $H/v153_07_provenance.py ;;
  esac || { echo "step $s failed"; exit 1; }
done
