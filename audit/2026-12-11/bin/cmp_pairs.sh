#!/usr/bin/env bash
# Usage: cmp_pairs.sh <logname> "<deposited_rel>|<rerun_rel>" ...   (deposited rel to Flames-Analysis/, rerun rel to Flames-repro/repo/)
R=<audit copy of the repository>; LOG="$R/logs/$1.log"; shift; : > "$LOG"
for p in "$@"; do d="${p%%|*}"; n="${p##*|}"; echo "== $d  vs  $n" >> "$LOG"
  "$R/.venv/bin/python" "$R/audit/compare_outputs.py" "$d" "$R/repo/$n" >> "$LOG" 2>&1; echo "exit=$?" >> "$LOG"; done
grep -E "^==|compared|MISMATCH|exit=|Error" "$LOG" | head -80
