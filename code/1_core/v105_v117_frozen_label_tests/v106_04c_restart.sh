#!/usr/bin/env bash
# Amendment 23: restart of the P1 PoPS driver to its original cap (2026-12-13T10:31:18Z). Waits until the L2G retraining rerun (v108) has
# finished and >= 14 GB is available. Memory limit 14 GB (cgroup), lowest OOM priority (oom_score_adj 1000) and nice 15, so this job is
# the one stopped if memory runs short. Run as a normal background shell; it is not restarted after a low-memory stop.
set -u
cd "$(dirname "$(readlink -f "$0")")/../../.."
export P1_DEADLINE=$(date -u -d 2026-12-13T10:31:18Z +%s) OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RUN_LOG_DIR=logs/v100
quiet=0
while [ $quiet -lt 6 ]; do
  [ "$(date +%s)" -ge "$P1_DEADLINE" ] && { echo "cap reached before start"; exit 0; }
  if ps -eo args | grep -E "^[^ ]*python[^ ]* code/2_evidence_sharing/v108_v119_l2g_refits/" > /dev/null || [ ! -f logs/v108/v108_01_retrain_frozen.exit ] \
     || [ "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -lt 14680064 ]; then quiet=0; else quiet=$((quiet+1)); fi
  sleep 20
done
echo "start $(date -u +%FT%TZ), MemAvailable $(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo) GiB"
exec systemd-run --user --scope --quiet -p MemoryMax=14G -p MemoryHigh=12G -p MemorySwapMax=4G choom -n 1000 -- nice -n 15 \
  code/lib/run_logged.sh v106_04b_driver3 .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v106_04b_driver.py
