#!/usr/bin/env bash
# Note 34c: v127 with ties broken by the distance to the gene body. $1 = l2g or cs2g
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 V127_TIE=body; S=code/4_consequences/v127_selection_cost
step() { n=$1; shift; systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=1G .venv/bin/python -I "$@" > "logs/$n.log" 2>&1; echo $? > "logs/$n.exit"; }
V127_SET= step v127_02_$1_tie $S/v127_02_credit.py $1
V127_SET=tie step v127_03_$1_tie $S/v127_03_select.py $1
V127_SET=filtered step v127_02_$1_filtered_tie $S/v127_02_credit.py $1
V127_SET=filtered/tie step v127_03_$1_filtered_tie $S/v127_03_select.py $1
