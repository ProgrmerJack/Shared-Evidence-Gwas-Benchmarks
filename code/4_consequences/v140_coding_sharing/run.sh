#!/usr/bin/env bash
# Amendment 48, registered runs.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; S=code/4_consequences/v140_coding_sharing
step() { n=$1; shift; V140_PROC=$P systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=1G .venv_xgb341/bin/python -I "$@" > "logs/$n.log" 2>&1; echo $? > "logs/$n.exit"; }
P=10 step v140_02_caldera $S/v140_02_train.py caldera
P=10 step v140_02_flames $S/v140_02_train.py flames
P=10 step v140_02_l2g26 $S/v140_02_train.py l2g26
