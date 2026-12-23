#!/usr/bin/env bash
# Amendment 18 rerun: v100 FinnGen analyses with CRISPRi decreases only, into results/v100_crispri_fix/. Waits for >= 6 GiB
# MemAvailable before every step; stops if /home has < 12 GB free. Logs: logs/A18/.
set -u
cd "$(dirname "$(readlink -f "$0")")/../../.."; export RUN_LOG_DIR=logs/A18; mkdir -p logs/A18; : > logs/A18/chain.txt
S1=code/1_core/v100_v104_corrected_pipeline; CTRL="${A18_CONTROL_DIR:?set A18_CONTROL_DIR to a scratch folder}"
step() {
  while [ "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -lt 6291456 ]; do sleep 20; done
  [ "$(df --output=avail -k /home | tail -1)" -lt 12582912 ] && { echo "disk floor: stopped before $1" >> logs/A18/chain.txt; exit 1; }
  local n="$1"; shift; local m; m=$(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo)
  $S1/run_heavy.sh "$n" .venv/bin/python "$@" > /dev/null 2>&1; local rc=$?
  echo "$(date -u +%H:%M:%S) $n exit $rc (MemAvailable at start $m GiB)" >> logs/A18/chain.txt
  [ $rc -ne 0 ] && { echo "stopped at $n" >> logs/A18/chain.txt; exit 1; }
}
V100_OUT="$CTRL" step control_old_labels $S1/v100_01_oof.py --seeds 50 --workers 4 --only finngen__L2G_int
export V100_CRISPRI_FIX=1
N=results/v100_crispri_fix; mkdir -p $N/oof
for j in e2g__XGB22 e2g_unique__XGB22 flames__native; do cp -p results/v100_corrected/oof/$j.npz results/v100_corrected/oof/$j.json $N/oof/; done
cp -p results/v100_corrected/a7_flames_causalcall.json $N/
step v100_01_oof $S1/v100_01_oof.py --seeds 50 --workers 4 --only finngen__L2G_int finngen__ABC_int finngen__cS2G_int finngen__logistic_L2G finngen__ABC_int100 finngen_unique__ABC_int100
step v100_02_stats $S1/v100_02_stats.py
step v100_04_deployment $S1/v100_04_deployment.py
step v100_06_benchmark_descriptions $S1/v100_06_benchmark_descriptions.py
step v100_07_summary $S1/v100_07_summary.py
step v100_08_figure $S1/v100_08_figure.py
step v102_05_C $S1/v102_05_C.py
step v101_02_discordant_counts $S1/v101_02_discordant_counts.py
step v100_10_b1_counts $S1/v100_10_b1_benchmarks.py --counts
step v100_11_b1prime_counts $S1/v100_11_b1prime_counts.py
echo "chain complete" >> logs/A18/chain.txt
