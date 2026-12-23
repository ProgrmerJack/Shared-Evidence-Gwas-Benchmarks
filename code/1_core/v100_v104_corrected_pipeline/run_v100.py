#!/usr/bin/env python
"""Run the corrected (v100) pipeline end to end; stop at the first failing step (analysis notes, A8).
Each step is logged to logs/v100/<step>.log with its own exit status in logs/v100/<step>.exit.

    .venv/bin/python code/1_core/v100_v104_corrected_pipeline/run_v100.py            # tests + all steps
    .venv/bin/python code/1_core/v100_v104_corrected_pipeline/run_v100.py --from v100_02_stats

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Former path: scripts/10_corrected/run_v100.py
End of reproduction notes.
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PY = sys.executable
RUN = str(REPO / "code/lib/run_logged.sh")
STEPS = [
    ("test_splits", [PY, "code/lib/tests/test_splits.py"]),
    ("test_evalstats", [PY, "code/lib/tests/test_evalstats.py"]),
    ("v100_01_oof", [PY, "code/1_core/v100_v104_corrected_pipeline/v100_01_oof.py", "--seeds", "50", "--workers", "20"]),
    ("v100_02_stats", [PY, "code/1_core/v100_v104_corrected_pipeline/v100_02_stats.py"]),
    ("v100_04_deployment", [PY, "code/1_core/v100_v104_corrected_pipeline/v100_04_deployment.py"]),
    ("v100_05_flames_causalcall", [PY, "code/1_core/v100_v104_corrected_pipeline/v100_05_flames_causalcall.py"]),
    ("v100_06_benchmark_descriptions", [PY, "code/1_core/v100_v104_corrected_pipeline/v100_06_benchmark_descriptions.py"]),
    ("v100_07_summary", [PY, "code/1_core/v100_v104_corrected_pipeline/v100_07_summary.py"]),
    ("v100_08_figure", [PY, "code/1_core/v100_v104_corrected_pipeline/v100_08_figure.py"]),
]


def main():
    start = sys.argv[sys.argv.index("--from") + 1] if "--from" in sys.argv else None
    names = [n for n, _ in STEPS]
    if start is not None and start not in names:
        sys.exit(f"unknown step {start}; steps: {names}")
    active = start is None
    for name, cmd in STEPS:
        active = active or name == start
        if not active:
            continue
        print(f"[run_v100] {name}", flush=True)
        rc = subprocess.run([RUN, name, *cmd], cwd=REPO).returncode
        if rc != 0:
            print(f"[run_v100] FAILED at {name} (exit {rc}); see logs/v100/{name}.log", flush=True)
            sys.exit(rc)
    print("[run_v100] all steps exited 0")


if __name__ == "__main__":
    main()
