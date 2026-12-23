#!/usr/bin/env bash
# v169: usage run_build.sh build|fit26|fit25|analysis [...]; each step under a 5 GB memory cap
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../.."
for s in "$@"; do
  py=.venv; [[ $s == fit26 ]] && py=.venv_xgb341
  f=v169_01_test.py; a=$s; [[ $s == analysis ]] && f=v169_02_analysis.py && a=
  systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G -q $py/bin/python -P code/4_consequences/v169_several_calls/$f $a > logs/v169/$s.log 2>&1
done
