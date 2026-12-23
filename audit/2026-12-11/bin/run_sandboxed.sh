#!/usr/bin/env bash
# Usage: run_sandboxed.sh <logname> <workdir> <cmd...>
# Runs <cmd> with the whole filesystem read-only except <audit copy of the repository> (bwrap).
# stdout+stderr -> logs/<logname>.log ; exit code -> logs/<logname>.exit (no pipes involved).
set -u
LOGNAME_="$1"; shift; WD="$1"; shift
R=<audit copy of the repository>
LOG="$R/logs/$LOGNAME_.log"; EXITF="$R/logs/$LOGNAME_.exit"
{
  echo "# date: $(date -Is)"; echo "# cwd: $WD"; echo "# cmd: $*"
  echo "# NEWBIO_ROOT=${NEWBIO_ROOT:-<unset>} REGBENCH_ROOT=${REGBENCH_ROOT:-<unset>}"
  echo "# OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}"
} > "$LOG"
START=$(date +%s)
bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp \
      --bind "$R" "$R" --chdir "$WD" \
      --setenv HOME "$R/home" --setenv MPLBACKEND Agg \
      --setenv OMP_NUM_THREADS "${OMP_NUM_THREADS:-4}" --setenv OPENBLAS_NUM_THREADS "${OMP_NUM_THREADS:-4}" \
      --setenv MKL_NUM_THREADS "${OMP_NUM_THREADS:-4}" --setenv PYTHONHASHSEED 0 \
      --setenv PATH "$R/.venv/bin:/usr/bin:/bin" \
      ${NEWBIO_ROOT:+--setenv NEWBIO_ROOT "$NEWBIO_ROOT"} ${REGBENCH_ROOT:+--setenv REGBENCH_ROOT "$REGBENCH_ROOT"} \
      "$@" >> "$LOG" 2>&1
RC=$?
END=$(date +%s)
echo "$RC" > "$EXITF"
echo "# exit=$RC wall_s=$((END-START))" >> "$LOG"
echo "[$LOGNAME_] exit=$RC wall_s=$((END-START))"
