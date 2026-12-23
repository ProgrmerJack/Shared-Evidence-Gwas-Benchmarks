#!/bin/bash
# Fits of Amendment 42, one memory-capped job each; the script's own exit code is the last line of its log.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 1
run() { systemd-run --user --scope -q -p MemoryMax="$1" --setenv=OMP_NUM_THREADS=1 nice -n 5 .venv/bin/python -I "${@:3}" > "logs/v135/$2.log" 2>&1; echo "exit $?" >> "logs/v135/$2.log"; }
run 5G fit_l2g code/6_remedies/v135_remedy/v135_01_fit.py l2g &
run 4G cs2g code/6_remedies/v135_remedy/v135_02_cs2g.py &
run 4G fit_flames code/6_remedies/v135_remedy/v135_01_fit.py flames &
wait
