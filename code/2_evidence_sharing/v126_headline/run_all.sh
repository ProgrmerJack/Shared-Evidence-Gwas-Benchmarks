#!/usr/bin/env bash
# headline, verification, reach, 26.12. Serial; each step waits for >= 6.5 GB available; 5 GB cap. Goes on after a failed check, and says so.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2; export RUN_LOG_DIR=logs/v126 RUN_MEM_MAX=5G RUN_MEM_HIGH=4700M; S=code/2_evidence_sharing/v126_headline; P=.venv/bin/python; X=.venv_xgb341/bin/python; bad=0
w(){ until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge 6500 ]; do sleep 20; done; }
st(){ n=$1; shift; w; rm -f "logs/v126/$n.exit"; code/lib/run_heavy.sh "$n" "$@" >/dev/null 2>&1; e=$(cat "logs/v126/$n.exit" 2>/dev/null || echo none); echo "$(date -u +%T) $n exit $e"; [ "$e" = 0 ] || bad=1; }
st v126_03_headline $P $S/v126_03_headline.py; st v126_06_verify $P $S/v126_06_verify.py; st v126_04_reach $P $S/v126_04_reach.py; st v126_05_fit $X $S/v126_05_l2g2612.py --fit; st v126_05_score $X $S/v126_05_l2g2612.py
echo "chain finished, problems: $bad"; exit $bad
