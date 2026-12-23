#!/usr/bin/env bash
# v163: usage run_build.sh [cs2g|analysis|verify|all]; each step under a 5 GB memory cap
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../.."
run() { systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G -q .venv/bin/python -P "code/4_consequences/v163_gwas_rank/$1" "${@:2}" 2>&1 | tee "logs/v163/${1%.py}${2:+_$2}.log"; }
case "${1:-all}" in
  cs2g) run v163_01_rank.py cs2g ;; analysis) run v163_01_rank.py analysis ;; verify) run v163_02_verify.py ;;
  all) run v163_01_rank.py cs2g; run v163_01_rank.py analysis; run v163_02_verify.py ;;
esac
