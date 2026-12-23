#!/usr/bin/env bash
# the analysis, then the separate recomputation.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2; export RUN_LOG_DIR=logs/v138 RUN_MEM_MAX=5G RUN_MEM_HIGH=4700M
for n in v138_04_analysis v138_05_verify; do until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge 6500 ]; do sleep 15; done; rm -f logs/v138/$n.exit; code/lib/run_heavy.sh $n .venv/bin/python code/4_consequences/v138_replication/$n.py >/dev/null 2>&1; echo "$(date -u +%T) $n exit $(cat logs/v138/$n.exit 2>/dev/null || echo none)"; done; echo "chain finished"
