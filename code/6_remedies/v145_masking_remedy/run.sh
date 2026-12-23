#!/bin/bash
# Amendment 53 main runs, one after another, each under its own memory cap.
cd "$(dirname "$(readlink -f "$0")")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 V145_PROC=10
R="systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=1G"
for a in "xgb main 400" "xgb truth 400" "logit main 200" "logit truth 200"; do set -- $a
  $R .venv/bin/python -I code/6_remedies/v145_masking_remedy/v145_01_mask.py $1 $2 --nb $3 > logs/v145_$2_$1.log 2>&1; echo $? > logs/v145_$2_$1.exit
done
echo done > logs/v145_run.done
