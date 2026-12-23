#!/usr/bin/env bash
# Usage: [MIN_MB=6000] [CAP=5G] run.sh <name> <script> [args] -- waits for MIN_MB free memory, memory cap, log and exit code in logs/v123/
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2
mkdir -p logs/v123; n=$1; shift; rm -f "logs/v123/$n.exit"
until [ "$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)" -ge "${MIN_MB:-6000}" ]; do sleep 20; done
{ echo "# cmd: $*"; date -u +"# start %FT%TZ"; systemd-run --user --scope -q -p MemoryMax="${CAP:-5G}" nice -n 10 .venv_xgb341/bin/python -I "$@"; e=$?; echo $e > "logs/v123/$n.exit"; date -u +"# end %FT%TZ exit $e"; } > "logs/v123/$n.log" 2>&1
exit "$(cat "logs/v123/$n.exit")"
