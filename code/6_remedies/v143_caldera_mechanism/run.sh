#!/bin/bash
# Amendment 51 main runs, one after another, each under its own memory cap.
cd "$(dirname "$(readlink -f "$0")")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R="systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=1G"
$R .venv/bin/python -I code/6_remedies/v143_caldera_mechanism/v143_01_caldera.py theta 1000 > logs/v143_caldera_theta.log 2>&1; echo $? > logs/v143_caldera_theta.exit
$R .venv/bin/python -I code/6_remedies/v143_caldera_mechanism/v143_01_caldera.py run 5 1000 > logs/v143_caldera_run.log 2>&1; echo $? > logs/v143_caldera_run.exit
$R .venv/bin/python -I code/6_remedies/v143_caldera_mechanism/v143_01_caldera.py curve > logs/v143_caldera_curve.log 2>&1; echo $? > logs/v143_caldera_curve.exit
V143_NB=1000 V143_PROC=10 $R .venv/bin/python -I code/6_remedies/v143_caldera_mechanism/v143_02_sep.py xgb > logs/v143_sep_xgb.log 2>&1; echo $? > logs/v143_sep_xgb.exit
V143_NB=1000 V143_PROC=10 $R .venv/bin/python -I code/6_remedies/v143_caldera_mechanism/v143_02_sep.py logit > logs/v143_sep_logit.log 2>&1; echo $? > logs/v143_sep_logit.exit
echo done > logs/v143_run.done
