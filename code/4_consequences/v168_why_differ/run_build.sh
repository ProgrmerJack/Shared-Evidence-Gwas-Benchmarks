#!/usr/bin/env bash
# v168: usage run_build.sh map|fit26|fit25|analysis [...]; each step under a 5 GB memory cap
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../.."
for s in "$@"; do
  py=.venv; [[ $s == fit26 ]] && py=.venv_xgb341
  f=v168_01_grid.py; a=$s; [[ $s == analysis ]] && f=v168_02_compare.py && a=
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G -q $py/bin/python -P code/4_consequences/v168_why_differ/$f $a > logs/v168/$s.log 2>&1
done
