#!/usr/bin/env bash
# the analysis, the separate recomputation and the summary. Memory cap 5 GB, swap 1 GB.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2; export RUN_LOG_DIR=logs/v149 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in v149_03_analysis v149_04_verify v149_05_summary; do
  systemd-run --user --scope --quiet -p MemoryMax=5G -p MemorySwapMax=1G nice -n 10 code/lib/run_logged.sh $n .venv/bin/python -I code/4_consequences/v149_mr_protocol/$n.py >/dev/null 2>&1
  echo "$(date -u +%T) $n exit $(cat logs/v149/$n.exit 2>/dev/null || echo none)"
done
