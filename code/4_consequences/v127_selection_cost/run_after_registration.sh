#!/usr/bin/env bash
# Steps after the registered runs of v127_03. Two lanes; every step leaves logs/<name>.log and its own exit code in logs/<name>.exit.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
step() { n=$1; shift; systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=1G .venv/bin/python -I "$@" > "logs/$n.log" 2>&1; echo $? > "logs/$n.exit"; }
S=code/4_consequences/v127_selection_cost
case $1 in
A) export V127_SET=filtered
   until grep -q "identical" logs/v127_01_filtered.log || ! pgrep -f "v127_01_build.py --filtered" > /dev/null; do sleep 3; done
   step v127_02_cs2g_filtered $S/v127_02_credit.py cs2g; step v127_02_l2g_filtered $S/v127_02_credit.py l2g
   step v127_03_l2g_filtered $S/v127_03_select.py l2g; step v127_03_cs2g_filtered $S/v127_03_select.py cs2g
   step v127_04_l2g_filtered $S/v127_04_verify.py l2g; step v127_04_cs2g_filtered $S/v127_04_verify.py cs2g ;;
B) step v127_05 $S/v127_05_posthoc.py; step v127_07 $S/v127_07_training_labels.py; step v127_04_cs2g $S/v127_04_verify.py cs2g; step v127_04_greedy $S/v127_04_verify.py greedy ;;
esac
