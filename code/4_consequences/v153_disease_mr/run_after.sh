#!/usr/bin/env bash
# v153: analysis, separate recomputation and summary. Memory cap 5 GB, swap 1 GB.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2; export RUN_LOG_DIR=logs/v153 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in v153_04_analysis v153_05_verify v153_06_summary; do
  systemd-run --user --scope --quiet -p MemoryMax=5G -p MemorySwapMax=1G nice -n 10 code/lib/run_logged.sh $n .venv/bin/python -I code/4_consequences/v153_disease_mr/$n.py >/dev/null 2>&1
  echo "$(date -u +%T) $n exit $(cat logs/v153/$n.exit 2>/dev/null || echo none)"
done
