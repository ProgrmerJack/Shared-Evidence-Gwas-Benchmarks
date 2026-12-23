"""Run or check the analyses behind each result.

  python -m reproduce list                      stages, findings and logged runtimes
  python -m reproduce show F61                  the steps of the stage(s) behind a finding (or a stage name)
  python -m reproduce run F61 [--all-steps]     run the stage in place; writes results/<stage>/ (overwrites stored files)
  python -m reproduce check F61 [--all-steps] [--keep]
                                                run in a scratch copy and compare every regenerated file with the stored one
  python -m reproduce check all [--max-minutes N]

TARGET is a finding (F61), a stage (v136_real_errors) or "all". By default run and check use the steps listed under
`check` in reproduce/manifest.yaml: the steps that start from deposited intermediates in results/. --all-steps runs every
step of the stage, including those that read the raw inputs in Data/. Each step runs under the memory cap of
config/paths.yaml (systemd-run, if present). Exit status: 0 when every compared file passes."""
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import ABS, REL, compare  # noqa: E402

CFG = yaml.safe_load(open(REPO / "config/paths.yaml"))
MAN = yaml.safe_load(open(REPO / "reproduce/manifest.yaml"))
STAGES = MAN["stages"]


def targets(t):
    if t == "all":
        return list(STAGES)
    if t in STAGES:
        return [t]
    hit = [s for s, v in STAGES.items() if t in (v.get("findings") or [])]
    if not hit:
        sys.exit(f"unknown target {t}: not a finding listed in the manifest nor a stage name")
    return hit


def steps_of(stage, all_steps):
    st = [s for s in STAGES[stage]["steps"] if s.get("kind") != "module"]
    if all_steps:
        return st
    chk = STAGES[stage].get("check") or {}
    want = chk.get("steps")
    if not want:
        return []
    return [st[i] for i in want]


def py(step, root):
    rel = CFG["python_xgb341"] if step.get("python") == ".venv_xgb341" else CFG["python"]
    return str(REPO / rel)


def env_for(step):
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    e.setdefault("NEWBIO_ROOT", str((REPO / CFG["external_root"]).resolve()))
    e.update({"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    e.update({k: str(v) for k, v in (step.get("env") or {}).items()})
    return e


def run_step(step, root, log):
    if step.get("shell"):
        cmd = ["bash", "-c", step["shell"]]
    else:
        cmd = [py(step, root), "-s", step["script"], *[str(a) for a in step.get("args") or []]]
    unit = None
    if shutil.which("systemd-run") and os.environ.get("FLAMES_NO_CAP") != "1":
        unit = f"flames-step-{os.getpid()}-{int(time.time() * 1000)}"
        cap = step.get("memory_max") if os.environ.get("FLAMES_STEP_CAPS") == "1" else None
        cmd = ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}", "-p", f"MemoryMax={cap or CFG['memory_max']}", "-p", "MemorySwapMax=1G", *cmd]
    t0 = time.time()
    with open(log, "w") as fh:
        fh.write("# cmd: " + " ".join(cmd) + "\n"); fh.flush()
        rc = subprocess.call(cmd, cwd=root, env=env_for(step), stdout=fh, stderr=subprocess.STDOUT)
    peak = None
    if unit:  # memory peak of the whole step (all worker processes), as systemd logs it when the scope stops
        time.sleep(1.5)
        j = subprocess.run(["journalctl", "--user", "-u", f"{unit}.scope", "-o", "cat", "--no-pager"], capture_output=True, text=True).stdout
        m = re.search(r"([0-9.]+)([KMGT])B? memory peak", j) or re.search(r"([0-9.]+)([KMGT]) memory peak", j)
        if m:
            peak = float(m.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 ** 2}[m.group(2)]
        if "oom-kill" in j:
            peak = -1.0
    if peak is None:  # fallback: largest resident set of any finished child process, in MB
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    return rc, time.time() - t0, peak


def workspace(stage):
    base = Path(os.path.expanduser(os.environ.get("FLAMES_WORK_DIR", CFG["work_dir"]))) / stage
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    shutil.copytree(REPO / "code", base / "code", ignore=shutil.ignore_patterns("__pycache__"))
    for d in ("docs", "audit", "config"):
        shutil.copytree(REPO / d, base / d, symlinks=True)
    (base / "Data").symlink_to(REPO / CFG["data_dir"])
    (base / "logs").mkdir()
    need = {stage, *(STAGES[stage].get("upstream_static") or []), *(STAGES[stage].get("upstream_extra") or [])}
    names = {p.name for p in (REPO / CFG["results_dir"]).iterdir() if p.is_dir()}
    for d in STAGES[stage].get("code") or []:  # any results folder named in the stage's code (over-inclusive on purpose)
        for f in (REPO / d).glob("*.py"):
            need |= names & set(re.findall(r"[A-Za-z0-9_]+", f.read_text(errors="replace")))
    (base / "results").mkdir()
    probe = subprocess.run(["cp", "--reflink=always", str(REPO / "config/paths.yaml"), str(base / ".reflink_probe")], capture_output=True)
    if probe.returncode == 0:  # copy-on-write file system: a full copy of results/ costs no space
        (base / ".reflink_probe").unlink(); (base / "results").rmdir()
        subprocess.run(["cp", "-a", "--reflink=always", str(REPO / CFG["results_dir"]), str(base / "results")], check=True)
        need = set()
    for d in sorted(need):
        src = REPO / CFG["results_dir"] / d
        if src.exists():
            subprocess.run(["cp", "-a", "--reflink=auto", str(src), str(base / "results" / d)], check=True)
    return base


def snapshot(folder):
    return {p: p.stat().st_mtime_ns for p in folder.rglob("*") if p.is_file()} if folder.exists() else {}


def do(stage, mode, all_steps, keep, max_minutes):
    S = STAGES[stage]; steps = steps_of(stage, all_steps)
    if not steps:
        print(f"{stage}: no check steps defined in the manifest (use --all-steps to run every step)"); return None
    logged = sum(s.get("runtime_s") or 0 for s in steps)
    if max_minutes and logged > 60 * max_minutes:
        print(f"{stage}: SKIPPED, logged runtime {logged / 60:.0f} min exceeds --max-minutes {max_minutes}"); return None
    root = workspace(stage) if mode == "check" else REPO
    out = root / CFG["results_dir"] / stage; before = snapshot(out); report = {"stage": stage, "steps": [], "files": []}
    print(f"== {stage} ({mode}, {len(steps)} steps, logged runtime {logged / 60:.1f} min) in {root}")
    for i, s in enumerate(steps):
        log = root / "logs" / f"{stage}__{i:02d}_{Path(s.get('script', 'shell')).stem}.log"; log.parent.mkdir(exist_ok=True)
        rc, sec, mb = run_step(s, root, log)
        report["steps"].append({"script": s.get("script", s.get("shell")), "args": s.get("args"), "exit": rc, "seconds": round(sec, 1), "memory_peak_mb": round(mb), "oom_killed": mb == -1.0})
        print(f"   step {i}: {s.get('script', 'shell').split('/')[-1]} {' '.join(map(str, s.get('args') or []))}  exit {rc}  {sec:.0f} s  " + ("killed at the memory cap" if mb == -1.0 else f"memory peak {mb:.0f} MB"))
        if rc != s.get("expected_exit", 0):
            print(f"   FAILED: see {log}"); break
    if mode == "check":
        after = snapshot(out); changed = sorted(p for p, m in after.items() if before.get(p) != m)
        for p in changed:
            rel = p.relative_to(out); status, why = compare(p, REPO / CFG["results_dir"] / stage / rel)
            report["files"].append({"file": str(rel), "status": status, "detail": why})
            print(f"   {status} {rel}" + (f"  [{why}]" if why else ""))
        ok = all(r["exit"] == s.get("expected_exit", 0) for r, s in zip(report["steps"], steps)) and len(report["steps"]) == len(steps) and report["files"] and all(f["status"] in ("PASS", "SKIP") for f in report["files"])
        report["verdict"] = "PASS" if ok else "FAIL"
        print(f"   {stage}: {report['verdict']} ({sum(f['status'] == 'PASS' for f in report['files'])}/{len(report['files'])} files within tolerance rel {REL:g}, abs {ABS:g}; {sum(f['status'] == 'SKIP' for f in report['files'])} figures not compared)")
        json.dump(report, open(root / "check_report.json", "w"), indent=1)
        if not keep and ok:
            shutil.rmtree(root)
        return report
    return report


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__); return 0
    cmd = argv[0]
    if cmd == "list":
        for k, v in STAGES.items():
            t = sum(s.get("runtime_s") or 0 for s in v["steps"])
            print(f"{k:32s} {','.join(v.get('findings') or []):24s} {len(v['steps']):3d} steps  logged {t / 60:6.1f} min  check steps: {len((v.get('check') or {}).get('steps') or [])}")
        return 0
    if len(argv) < 2:
        print(__doc__); return 2
    all_steps, keep = "--all-steps" in argv, "--keep" in argv
    mm = float(argv[argv.index("--max-minutes") + 1]) if "--max-minutes" in argv else None
    if cmd == "show":
        for s in targets(argv[1]):
            print(yaml.safe_dump({s: STAGES[s]}, sort_keys=False, width=140))
        return 0
    if cmd in ("run", "check"):
        reps = [do(s, cmd, all_steps, keep, mm) for s in targets(argv[1])]
        if cmd == "check":
            done = [r for r in reps if r]
            print(f"\n{sum(r['verdict'] == 'PASS' for r in done)} of {len(done)} checked stages PASS; {len(reps) - len(done)} not checked")
            return 0 if done and all(r["verdict"] == "PASS" for r in done) else 1
        return 0
    print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
