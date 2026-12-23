#!/usr/bin/env bash
# Amendment 44, label side: loci, then colocalisation and features with their gate. Stops at the first failure.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2; export RUN_LOG_DIR=logs/v136 RUN_MEM_MAX=5G RUN_MEM_HIGH=4700M
for n in v136_00_loci v136_01_features; do until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge 6500 ]; do sleep 15; done; rm -f logs/v136/$n.exit; code/lib/run_heavy.sh $n .venv/bin/python code/4_consequences/v136_real_errors/$n.py >/dev/null 2>&1; e=$(cat logs/v136/$n.exit 2>/dev/null || echo none); echo "$(date -u +%T) $n exit $e"; [ "$e" = 0 ] || exit 1; done
