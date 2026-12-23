#!/usr/bin/env bash
# Amendment 20 rerun chain: every output that uses call_burden, unchanged code and seeds. Before every step it waits until
# MemAvailable >= 6 GB and stops if /home has < 12 GB free. Logs and exit codes: logs/A20/.
set -u
cd "$(dirname "$(readlink -f "$0")")/../../.."; export RUN_LOG_DIR=logs/A20; mkdir -p logs/A20; : > logs/A20/chain.txt
S1=code/1_core/v100_v104_corrected_pipeline; S2=code/1_core/v105_v117_frozen_label_tests
step() {
  while [ "$(awk '/MemAvailable/{print $2}' /proc/meminfo)" -lt 6291456 ]; do sleep 20; done
  [ "$(df --output=avail -k /home | tail -1)" -lt 12582912 ] && { echo "disk floor: stopped before $1" >> logs/A20/chain.txt; exit 1; }
  local n="$1"; shift
  local m; m=$(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo)
  $S1/run_heavy.sh "$n" .venv/bin/python "$@" > /dev/null 2>&1; local rc=$?
  echo "$(date -u +%H:%M:%S) $n exit $rc (MemAvailable at start $m GiB)" >> logs/A20/chain.txt
  case "$n" in *verify*) ;; *) [ $rc -ne 0 ] && { echo "stopped at $n" >> logs/A20/chain.txt; exit 1; } ;; esac
}
step v102_03_B $S1/v102_03_B.py
step v102_04_A $S1/v102_04_A.py
step v102_06_verify_B $S1/v102_06_verify_B.py
step v102_07_summary $S1/v102_07_summary.py
step v104_03 $S1/v104_03_e1_accuracy.py
step v104_04 $S1/v104_04_e1_rs.py
step v104_06 $S1/v104_06_e2.py
step v104_07_verify $S1/v104_07_verify.py
step v104_08 $S1/v104_08_summary.py
step v105_01 $S2/v105_01_disc_accuracy.py
step v105_03 $S2/v105_03_p2.py
step v105_04_verify $S2/v105_04_verify_p2.py
step v105_05 $S2/v105_05_summary.py
step v106_00 $S2/v106_00_p3_counts.py
step v106_03 $S2/v106_03_p3.py
step v106_06_verify $S2/v106_06_verify.py
step v107_01 $S2/v107_01_matched.py
step v107_02 $S2/v107_02_gamma.py
step v107_03_verify $S2/v107_03_verify.py
step v108_00 $S2/v108_00_counts.py
step v108_01 $S2/v108_01_analyses.py
step v108_02_verify $S2/v108_02_verify.py
export RUN_LOG_DIR=logs/A20; S4=code/1_core/v112_independent_labels
step v112_01 $S4/v112_01_build.py
step v112_02 $S4/v112_02_mouse_gate.py
step v112_03_counts $S4/v112_03_analysis.py --counts-only
step v112_03 $S4/v112_03_analysis.py
step v112_04_verify $S4/v112_04_verify.py
step v112_05 $S4/v112_05_summary.py
echo "chain complete" >> logs/A20/chain.txt
