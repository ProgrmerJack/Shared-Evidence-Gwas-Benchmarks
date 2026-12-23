#!/usr/bin/env bash
# v169 ladder: fits (xgboost 3.4.1) and analysis, 5 GB memory cap
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../.."
C=(systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G -q)
"${C[@]}" .venv_xgb341/bin/python -P code/4_consequences/v169_several_calls/v169_04_ladder.py fit > logs/v169/ladder_fit.log 2>&1
"${C[@]}" .venv/bin/python -P code/4_consequences/v169_several_calls/v169_04_ladder.py analysis > logs/v169/ladder.log 2>&1
