#!/usr/bin/env bash
# Amendment 39, registered runs. Logs and exit codes in logs/.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 V132_PROC=${V132_PROC:-9}; S=code/4_consequences/v132_training_cost
step() { n=$1; shift; systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=1G .venv/bin/python -I "$@" > "logs/$n.log" 2>&1; echo $? > "logs/$n.exit"; }
step v132_04_cs2g $S/v132_04_choose.py cs2g select; step v132_04_l2g $S/v132_04_choose.py l2g select; step v132_03_xgb $S/v132_03_train.py xgb
for k in logit flames; do step v132_03_$k $S/v132_03_train.py $k; done; step v132_05_greedy $S/v132_05_greedy.py; for k in mlp forest; do step v132_03_$k $S/v132_03_train.py $k; done
