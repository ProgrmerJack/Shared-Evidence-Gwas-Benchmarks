#!/bin/bash
# Separate recomputations of Amendment 42, one after the other; each log ends with the script's own exit code.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 1
for x in verify:v135_06_verify verify_cal:v135_05_verify_calibration; do systemd-run --user --scope -q -p MemoryMax=5G .venv/bin/python -I "code/6_remedies/v135_remedy/${x#*:}.py" > "logs/v135/${x%%:*}.log" 2>&1; echo "exit $?" >> "logs/v135/${x%%:*}.log"; done
