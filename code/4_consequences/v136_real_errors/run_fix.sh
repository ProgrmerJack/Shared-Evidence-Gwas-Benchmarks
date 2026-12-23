#!/usr/bin/env bash
# Amendment 44: one -inf in the feature table fixed (log of 0); features, L2G picks, analyses and the separate recomputation again.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2; export RUN_LOG_DIR=logs/v136 RUN_MEM_MAX=5G RUN_MEM_HIGH=4700M; S=code/4_consequences/v136_real_errors
st(){ n=$1; shift; until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge 6500 ]; do sleep 15; done; rm -f logs/v136/$n.exit; code/lib/run_heavy.sh $n .venv/bin/python "$@" >/dev/null 2>&1; e=$(cat logs/v136/$n.exit 2>/dev/null || echo none); echo "$(date -u +%T) $n exit $e"; [ "$e" = 0 ]; }
st v136_01_features $S/v136_01_features.py && st v136_02_l2g $S/v136_02_picks.py l2g && st v136_05_analysis $S/v136_05_analysis.py && st v136_07_corrected $S/v136_07_corrected.py && st v136_06_verify $S/v136_06_verify.py; echo "chain finished"
