#!/usr/bin/env bash
# Amendment 39: the models of the family in parallel lanes (same commands as run.sh). Usage: lane.sh <procs> <model>...
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 V132_PROC=$1; shift; S=code/4_consequences/v132_training_cost
step() { n=$1; shift; systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=1G .venv/bin/python -I "$@" > "logs/$n.log" 2>&1; echo $? > "logs/$n.exit"; }
for k in "$@"; do case $k in greedy) step v132_05_greedy $S/v132_05_greedy.py ;; picks) step v132_06_picks $S/v132_06_picks.py ;; verify) step v132_07_train $S/v132_07_verify.py train ;; *) step v132_03_$k $S/v132_03_train.py $k ;; esac; done
