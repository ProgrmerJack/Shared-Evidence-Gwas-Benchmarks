#!/usr/bin/env bash
# Registered order after LABELS FROZEN: matrix (v114), drug labels (v113), A16 rerun (v108). Serial; every heavy step waits for >= 6.5 GB.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2
PY=.venv/bin/python; S=code/2_evidence_sharing/v108_v119_l2g_refits; H=code/lib/run_heavy.sh; L=code/lib/run_logged.sh
w(){ until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge 6500 ]; do sleep 20; done; }
st(){ d=$1; n=$2; shift 2; w; rm -f "logs/$d/$n.exit"; RUN_LOG_DIR=logs/$d $H "$n" "$@" >/dev/null 2>&1; e=$(cat "logs/$d/$n.exit" 2>/dev/null || echo none); echo "$(date -u +%T) $d/$n exit $e"; [ "$e" = 0 ]; }
rp(){ d=$1; n=$2; shift 2; RUN_LOG_DIR=logs/$d $L "$n" "$@" >/dev/null 2>&1; echo "$(date -u +%T) $d/$n exit $(cat "logs/$d/$n.exit")"; }
st v114 v114_01_matrix $PY $S/v114_01_matrix.py && { st v114 v114_03_verify $PY $S/v113_02_verify.py --exp matrix; rp v114 v114_summary $PY $S/v113_03_summary.py --exp matrix; }
st v113 v113_01_drug $PY $S/v113_01_drug.py && { st v113 v113_02_verify $PY $S/v113_02_verify.py --exp drug; rp v113 v113_summary $PY $S/v113_03_summary.py --exp drug; }
st v108 v108_01_retrain_frozen $PY $S/v108_01_retrain.py && { st v108 v108_03_verify_frozen $PY $S/v108_03_verify.py; rp v108 v108_02_summary_frozen $PY $S/v108_02_summary.py; rp v108 v108_old_vs_new $PY $S/v113_03_summary.py --exp a16; }
echo "chain finished"
