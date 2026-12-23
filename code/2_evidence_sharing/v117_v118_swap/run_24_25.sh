#!/usr/bin/env bash
# Amendments 24 and 25, serial, 6 GB memory cap, each step waits for >= 6.5 GB available. Stops at the first failure.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2
export RUN_MEM_MAX=6G RUN_MEM_HIGH=5500M; P=.venv/bin/python; S=code/2_evidence_sharing/v117_v118_swap; SC=${DRY_SCRATCH:?set DRY_SCRATCH}
w(){ until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge 6500 ]; do sleep 20; done; }
st(){ d=$1; n=$2; shift 2; w; rm -f "logs/$d/$n.exit"; RUN_LOG_DIR=logs/$d code/lib/run_heavy.sh "$n" "$@" >/dev/null 2>&1; e=$(cat "logs/$d/$n.exit" 2>/dev/null || echo none); echo "$(date -u +%T) $d/$n exit $e"; [ "$e" = 0 ]; }
[ "${SKIP_SWAP:-0}" = 1 ] || st v117 v117_02_swap $P $S/v117_02_swap.py || exit 1
export V117_DRY_OUT=$SC/v117dry V118_DRY_OUT=$SC/v118dry V114_DRY_OUT=$SC/v114dry
st v118 v118_01_dry $P $S/v118_01_inference.py --dry || exit 1
st v118 v118_01_inference $P $S/v118_01_inference.py || exit 1
echo "chain finished"
