"""Stage the Zenodo deposit under zenodo_staging/upload/ (nothing is uploaded here; see code/publishing/zenodo_upload.py).

  .venv/bin/python code/publishing/build_zenodo_staging.py [--export ../GitHub/shared-evidence-gwas-benchmarks] [--code-only] [--keep-data]

Parts (unpack all archives in the repository root):
  results.tar.gz               results/ as deposited: every cited result, the intermediates the analysis steps start from, and
                               the frozen label files whose sha256 are in audit/
  data_redistributable.tar.gz  the inputs of reproduce/data_sources.yaml with route 'bundle' (Data/... and external_inputs/...),
                               plus the PROVENANCE.txt of every 'fetch' source
  code.zip                     the public code repository (built by build_github_export.py)
  SHA256SUMS.txt, ZENODO_MANIFEST.md, data_sources.yaml
Refuses to start if staging would leave less than 15 GB free on the disk. Scans every staged text file for secrets and e-mail
addresses and prints the findings.

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
End of reproduction notes.
"""
import hashlib
import os
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "zenodo_staging/upload"
CFG = yaml.safe_load(open(REPO / "config/paths.yaml"))
SRC = yaml.safe_load(open(REPO / "reproduce/data_sources.yaml"))["sources"]
EXPORT = Path(sys.argv[sys.argv.index("--export") + 1]).resolve() if "--export" in sys.argv else REPO.parent / "GitHub/shared-evidence-gwas-benchmarks"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_github_export import AUTHOR_EMAIL, EMAIL, HOME, NOT_PUBLIC, PATHS, PRIVATE_RESULTS, SECRET, TEXT_SUFFIX, THIRD_PARTY_TEXT, TMP, public_text  # noqa: E402
import io  # noqa: E402


def clean_text(s):
    """The working machine's absolute paths and scratch folders replaced, as in the code export."""
    for a, b in PATHS:
        s = s.replace(a, b)
    return TMP.sub("<scratch folder>", s)


def provenance_bytes(p):
    """A PROVENANCE.txt note written by this project, as deposited: machine paths replaced. data_sources.yaml records the
    sha256 of this deposited copy."""
    return public_text(clean_text(p.read_text(errors="strict"))).encode()


def add(t, p, name):
    """Add a file. Text files get the working machine's absolute paths replaced (as in the code export) and e-mail addresses
    other than the author's replaced (not in code, where '@' is an operator). Returns True if the archived copy differs."""
    if p.stat().st_size < 50 * 2 ** 20 and p.suffix not in (".npz", ".parquet", ".gz", ".zip", ".xlsx", ".npy", ".bed", ".db", ".pdf", ".sav", ".rds", ".png"):
        try:
            s = p.read_text(errors="strict")
        except Exception:
            s = None
        if s is not None:
            s2 = clean_text(s)
            if name.startswith("results/") and p.suffix in TEXT_SUFFIX:  # same wording as the code export, so reruns still match
                s2 = public_text(s2)
            if p.suffix not in (".py", ".sh"):
                s2 = EMAIL.sub(lambda m: m.group(0) if m.group(0) == AUTHOR_EMAIL else "<e-mail removed>", s2)
            if s2 != s:
                b = s2.encode(); ti = t.gettarinfo(str(p), arcname=name); ti.size = len(b); t.addfile(ti, io.BytesIO(b)); return True
    t.add(p, arcname=name, recursive=False); return False

EXT = Path(os.environ.get("NEWBIO_ROOT", (REPO / CFG["external_root"]).resolve())) / "data/external"


def members():
    """(source path on disk, name in the archive) for the data part."""
    out = []
    for s in SRC:
        base = EXT / s["path"].split(":", 1)[1] if s["path"].startswith("external:") else REPO / s["path"]
        arc = ("external_inputs/data/external/" + s["path"].split(":", 1)[1]) if s["path"].startswith("external:") else s["path"]
        for f in s["files"]:
            if s["route"] == "bundle" or f["rel"] == "PROVENANCE.txt":
                p = base if base.is_file() else base / f["rel"]
                out.append((p, arc if base.is_file() else f"{arc}/{f['rel']}", f["sha256"]))
    return out


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def scan(paths):
    """Findings in the files as they are on disk; paths and e-mail addresses are replaced in the archived copies (see add)."""
    hits = []
    for p, name in paths:
        if p.stat().st_size > 20 * 2 ** 20 or p.suffix in (".npz", ".parquet", ".gz", ".zip", ".xlsx", ".npy", ".bed", ".db", ".pdf", ".sav", ".rds"):
            continue
        try:
            t = p.read_text(errors="strict")
        except Exception:
            continue
        for r in SECRET:
            for m in r.finditer(t):
                hits.append(f"SECRET? {name}: {m.group(0)[:12]}...")
        for m in HOME.finditer(t):
            hits.append(f"HOME PATH {name}")
        for m in EMAIL.finditer(t):
            if m.group(0) != AUTHOR_EMAIL:
                hits.append(f"EMAIL {name} (replaced in the archive if under results/): {m.group(0)}")
    return hits


# left out of code.zip, as in the .gitignore of the public repository: the manuscript and its build (not public yet), background notes, logs; the manifest is a file of its own in the deposit
NOT_IN_DEPOSIT = ("manuscript/", "code/7_manuscript/", "ZENODO_MANIFEST.md", "docs/research/", "audit/2026-12-11/logs/")


def main():
    res = [(p, str(p.relative_to(REPO))) for p in sorted((REPO / "results").rglob("*")) if p.is_file() and "__pycache__" not in p.parts
           and not any(x in "/" + str(p.relative_to(REPO)) for x in THIRD_PARTY_TEXT) and str(p.relative_to(REPO)) not in PRIVATE_RESULTS and not str(p.relative_to(REPO)).startswith(NOT_PUBLIC)]
    dat = members()
    need = sum(p.stat().st_size for p, _ in res) + sum(p.stat().st_size for p, _, _ in dat)
    free = shutil.disk_usage(REPO).free
    print(f"to stage: results {sum(p.stat().st_size for p, _ in res) / 1e9:.2f} GB ({len(res)} files), data {sum(p.stat().st_size for p, _, _ in dat) / 1e9:.2f} GB ({len(dat)} files); free {free / 1e9:.1f} GB")
    if free - need < 15e9:
        sys.exit("STOP: staging would leave less than 15 GB free")
    bad = [(n, s) for p, n, s in dat if (hashlib.sha256(provenance_bytes(p)).hexdigest() if p.name == "PROVENANCE.txt" else sha256(p)) != s]
    if bad:
        sys.exit(f"STOP: {len(bad)} data files differ from reproduce/data_sources.yaml, e.g. {bad[:3]}")
    hits = scan(res) + scan([(p, n) for p, n, _ in dat])
    OUT.mkdir(parents=True, exist_ok=True)
    if "--code-only" not in sys.argv:  # --code-only: rebuild code.zip and the checksums, keep the two archives
        with tarfile.open(OUT / "results.tar.gz", "w:gz", compresslevel=6) as t:
            red = [n for p, n in res if add(t, p, n)]
        print(f"machine paths or e-mail addresses replaced in {len(red)} result files")
        if "--keep-data" in sys.argv:  # inputs unchanged since the last build: a new build would differ in its time stamp only and would have to be uploaded again
            dat = []
        with tarfile.open(OUT / "data_redistributable.tar.gz", "w:gz", compresslevel=6) if dat else open(os.devnull) as t:
            for p, n, _ in dat:  # unchanged, so that every file keeps the sha256 listed in data_sources.yaml
                if p.name == "PROVENANCE.txt":  # project notes: machine paths replaced (data_sources.yaml lists this copy's sha256)
                    b = provenance_bytes(p); ti = t.gettarinfo(str(p), arcname=n); ti.size = len(b); t.addfile(ti, io.BytesIO(b))
                else:
                    t.add(p, arcname=n, recursive=False)
    if EXPORT.is_dir():
        with zipfile.ZipFile(OUT / "code.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(EXPORT.rglob("*")):
                if p.is_file() and not str(p.relative_to(EXPORT)).startswith(NOT_IN_DEPOSIT):
                    z.write(p, "shared-evidence-gwas-benchmarks/" + str(p.relative_to(EXPORT)))
    else:
        print(f"no export folder at {EXPORT}: code.zip not built")
    for f in ("ZENODO_MANIFEST.md",):
        if (REPO / f).exists():
            shutil.copy2(REPO / f, OUT / f)
    shutil.copy2(REPO / "reproduce/data_sources.yaml", OUT / "data_sources.yaml")
    sums = [f"{sha256(p)}  {p.name}" for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "SHA256SUMS.txt"]
    (OUT / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    tot = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
    for p in sorted(OUT.iterdir()):
        print(f"  {p.stat().st_size / 1e9:8.3f} GB  {p.name}")
    print(f"total {tot / 1e9:.2f} GB in {len(list(OUT.iterdir()))} files (Zenodo limit about 50 GB per record)")
    for h in hits:
        print("  scan:", h[:200])
    print(f"{len(hits)} scan findings")


if __name__ == "__main__":
    main()
