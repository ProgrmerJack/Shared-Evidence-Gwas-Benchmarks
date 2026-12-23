#!/usr/bin/env bash
# waits for the FLAMES picks (secondary), then the analysis and its separate recomputation.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2; export RUN_LOG_DIR=logs/v136 RUN_MEM_MAX=5G RUN_MEM_HIGH=4700M; until [ -f logs/v136/v136_04_flames.exit ]; do sleep 15; done; echo "flames exit $(cat logs/v136/v136_04_flames.exit)"
for n in v136_05_analysis v136_06_verify; do until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge 6500 ]; do sleep 15; done; rm -f logs/v136/$n.exit; code/lib/run_heavy.sh $n .venv/bin/python code/4_consequences/v136_real_errors/$n.py >/dev/null 2>&1; echo "$(date -u +%T) $n exit $(cat logs/v136/$n.exit 2>/dev/null || echo none)"; done; echo "chain finished"
