#!/usr/bin/env bash
# Usage: code/lib/run_heavy.sh <name> <command...>
# Refuses to start if MemAvailable < 6 GB; runs the command via run_logged.sh inside a systemd user scope with
# MemoryMax=14G / MemoryHigh=12G (override: RUN_MEM_MAX, RUN_MEM_HIGH), nice 10, one BLAS thread per process.
set -u
REPO="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"
avail_kb=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
if [ "$avail_kb" -lt $((6*1024*1024)) ]; then
  echo "[run_heavy] MemAvailable ${avail_kb} kB < 6 GB: not starting $1"; exit 75
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec systemd-run --user --scope --quiet -p MemoryMax="${RUN_MEM_MAX:-14G}" -p MemoryHigh="${RUN_MEM_HIGH:-12G}" nice -n 10 "$REPO/code/lib/run_logged.sh" "$@"
