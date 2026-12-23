#!/usr/bin/env bash
# Note 38b: L2G picks with position-calibrated decoys (no label is compared with a pick). Serial, 5 GB cap.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2; export RUN_LOG_DIR=logs/v131 RUN_MEM_MAX=5G RUN_MEM_HIGH=4700M; S=code/4_consequences/v131_false_evidence/v131_08_calibrated.py
st(){ n=$1; shift; until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge 6500 ]; do sleep 20; done; rm -f "logs/v131/$n.exit"; code/lib/run_heavy.sh "$n" "$@" >/dev/null 2>&1; e=$(cat "logs/v131/$n.exit" 2>/dev/null || echo none); echo "$(date -u +%T) $n exit $e"; [ "$e" = 0 ] || exit 1; }
st v131_08_l2g25 .venv/bin/python $S l2g25; st v131_08_l2g26 .venv_xgb341/bin/python $S l2g26; echo "calibrated scores finished"
