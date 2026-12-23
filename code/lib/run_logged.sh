#!/usr/bin/env bash
# Usage: code/lib/run_logged.sh <name> <command...>
# Runs the command from the repo root, tees stdout+stderr to ${RUN_LOG_DIR:-logs/v100}/<name>.log and writes the
# command's own exit status (not the pipe's) to <log dir>/<name>.exit. Exits with that status.
set -u
REPO="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"
name="$1"; shift
LD="$REPO/${RUN_LOG_DIR:-logs/v100}"
mkdir -p "$LD"
log="$LD/$name.log"; ex="$LD/$name.exit"
cd "$REPO"
{
  echo "# cmd: $*"; echo "# start: $(date -u +%Y-%m-%dT%H:%M:%SZ)  host: $(uname -srm)"
  export PYTHONHASHSEED=0 OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
  "$@"; rc=$?
  echo "$rc" > "$ex"
  echo "# end: $(date -u +%Y-%m-%dT%H:%M:%SZ)  exit: $rc"
} 2>&1 | tee "$log"
exit "$(cat "$ex")"
