"""v106_04b — P1 driver (Amendment 10 operating rules): validation EFOs first, then registered rank order; batches of 4:
stage A (stream + MAGMA, 4 parallel, low memory) then stage B (PoPS, one at a time: ~11.5 GB RSS each). Stops at the
wall-time deadline (P1_DEADLINE, epoch seconds; else 24 h from start) or when the disk floor is reached; writes
results/v106/p1_driver_log.json. Amendment 23: PoPS runs are started one trait at a time, only with >= 14 GB available and before the
deadline; if one is killed (low memory) the driver stops and starts nothing else.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v106/ (F22, F24); amendments named in its code: Amendment 10, Amendment 13, Amendment 9, Amendment 11.
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v106_04b_driver.py  (log logs/v100/v106_04b_driver3.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v106_04b_driver.py
End of reproduction notes.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
RUN = REPO / "code/1_core/v105_v117_frozen_label_tests/v106_04_pops_run.py"
DEADLINE = float(os.environ.get("P1_DEADLINE", time.time() + float(os.environ.get("P1_HOURS", "24")) * 3600))
POPS_GB = 14
BATCH = 4


def status(efo):
    f = REPO / "results/v106/pops" / efo / "run.json"
    return json.load(open(f)).get("status") if f.exists() else None


def avail_gb():
    return next(int(x.split()[1]) for x in open("/proc/meminfo") if x.startswith("MemAvailable")) / 1024 ** 2


def wait_memory():
    """True once POPS_GB is available, False if the deadline passes first."""
    while time.time() < DEADLINE:
        if avail_gb() >= POPS_GB:
            return True
        time.sleep(20)
    return False


def killed(efo, rc):
    f = REPO / "results/v106/pops" / efo / "run.json"; st = str(json.load(open(f)).get("status")) if f.exists() else ""
    return st != "ok" and ("SIGKILL" in st or "SIGTERM" in st or rc != 0)


def main():
    S = pd.read_csv(REPO / "results/v106/p1_selection_v2.tsv", sep="\t")
    S = S[S.url.notna()]
    order = list(S[S.validation].efo) + [e for e in S.sort_values("rank").efo if e not in set(S[S.validation].efo)]
    todo = [e for e in order if status(e) not in ("ok", "skipped_not_genomewide")]
    log = {"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "batches": []}
    py = str(REPO / ".venv/bin/python")
    while todo and time.time() < DEADLINE:
        if shutil.disk_usage("/home").free < 13 * 1024 ** 3:
            log["stopped"] = "disk floor"; break
        batch, todo = todo[:BATCH], todo[BATCH:]
        t0 = time.time()
        subprocess.run([py, str(RUN), str(BATCH), "1"] + batch, env=dict(os.environ, P1_MAGMA_ONLY="1"), check=False)
        for e in batch:
            if not wait_memory():
                break
            p = subprocess.run([py, str(RUN), "1", "8", e], env=dict(os.environ, P1_MAGMA_ONLY="0"), check=False)
            if killed(e, p.returncode):
                log["stopped"] = f"PoPS run killed at {e} (low memory): not restarted"; break
        log["batches"].append({"efos": batch, "status": {e: status(e) for e in batch}, "minutes": round((time.time() - t0) / 60, 1),
                               "free_gb": round(shutil.disk_usage("/home").free / 1e9, 1)})
        json.dump(log, open(REPO / "results/v106/p1_driver_log.json", "w"), indent=1)
        print(json.dumps(log["batches"][-1]), flush=True)
        if "stopped" in log:
            print(log["stopped"], flush=True); break
    log["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()); log["remaining"] = len(todo)
    json.dump(log, open(REPO / "results/v106/p1_driver_log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
