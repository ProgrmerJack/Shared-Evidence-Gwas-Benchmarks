#!/usr/bin/env bash
# Amendment 38, scoring steps (no label is compared with a pick). Serial; each waits for >= 6.5 GB available; 5 GB cap; stops at the first failure.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2; export RUN_LOG_DIR=logs/v131 RUN_MEM_MAX=5G RUN_MEM_HIGH=4700M; S=code/4_consequences/v131_false_evidence
st(){ n=$1; shift; until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge 6500 ]; do sleep 20; done; rm -f "logs/v131/$n.exit"; code/lib/run_heavy.sh "$n" "$@" >/dev/null 2>&1; e=$(cat "logs/v131/$n.exit" 2>/dev/null || echo none); echo "$(date -u +%T) $n exit $e"; [ "$e" = 0 ] || exit 1; }
st v131_01_l2g25 .venv/bin/python $S/v131_01_l2g25.py; st v131_02_l2g2612 .venv_xgb341/bin/python $S/v131_02_l2g2612.py; echo "scores finished"
