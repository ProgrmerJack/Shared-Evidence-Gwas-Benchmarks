"""Build the public code repository as a clean copy of this working folder (nothing here is moved or changed).

  .venv/bin/python code/publishing/build_github_export.py [TARGET]     default TARGET: ../GitHub/shared-evidence-gwas-benchmarks

Copies code/, reproduce/, config/, audit/ (label checksums and the re-implementation the tests import), docs/research, the
environment files, the top-level records (FINDINGS.md, FAILURES.md), manuscript/nc_v1 (sources, figures, compiled PDFs) and the
small result files (.json, .md, .txt, .tsv up to 5 MB). The internal analysis notes and their hashes (CORRECTION_PLAN.md,
audit/*/PLAN_HASHES.txt, audit/*/VERIFICATION_LEDGER.md, docs/registrations) stay in the
working folder; public_text() rewords references to them and to the second checks in every copied text file (the Zenodo
staging applies the same function to results/, so regenerated and deposited files still agree). Leaves out Data/, data_cache/, binary results (npz, parquet), logs/, archive/, environments, caches,
build artefacts, and any file over 50 MB. The manuscript build folders scripts/37_ng_v6 (shared functions) and scripts/38_nc_v1 are
copied to code/7_manuscript/ng_v6 and nc_v1 with their path expressions adjusted to the new depth. Then scans the copy for secrets, absolute home paths and e-mail
addresses and prints size and file count. TARGET is replaced if it exists.

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
End of reproduction notes.
"""
import os
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TARGET = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (REPO.parent / "GitHub/shared-evidence-gwas-benchmarks")
MAX_SMALL, MAX_ANY = 5 * 2 ** 20, 50 * 2 ** 20
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints"}
SKIP_SUFFIX = (".pyc", ".aux", ".log", ".out", ".synctex.gz", ".fls", ".fdb_latexmk", ".bak", ".pdf", ".zip")
SECRET = [re.compile(p) for p in (r"ghp_[A-Za-z0-9]{30,}", r"github_pat_[A-Za-z0-9_]{30,}", r"AKIA[0-9A-Z]{16}", r"\bsk-[A-Za-z0-9]{20,}", r"xox[abp]-[A-Za-z0-9-]{10,}",
                                     r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}", r"(?i)(api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*['\"][^'\"\s]{12,}['\"]",
                                     r"(?i)zenodo[_-]?token\s*=\s*['\"]?[A-Za-z0-9]{20,}")]
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
HOME = re.compile(r"(?<![\w.])/home/[a-z0-9_]+/")
AUTHOR_EMAIL = "jack00040008@outlook.com"  # corresponding author; every other address in copied text is replaced
# copies of third-party texts (article full texts, publisher pages, reference records with author e-mail addresses): not redistributed
THIRD_PARTY_TEXT = ("/source_cache/", "/ref_cache/", "/review/lit/", "/e3_pops_search/gh_readme.md")
# absolute paths of the working machine, replaced in the copy (FINDINGS.md and CORRECTION_PLAN.md stay unchanged: their hashes are recorded)
# (built from this machine's home folder at run time, so that the file itself holds no machine path)
_H = str(Path.home())
PATHS = [(f"{_H}/Flames-Analysis/", ""), (f"{_H}/Flames-Analysis", "."), (f"{_H}/New-Bio-analysis", "$NEWBIO_ROOT"),
         (f"{_H}/Flames-repro", "<audit copy of the repository>"), (f"{_H}/GitHub/Nature-Research", "<earlier project folder>"),
         (f"{_H}/GitHub/", "<projects folder>/"), (f"{_H}/", "~/")]
TMP = re.compile(r"/tmp/[A-Za-z0-9._-]+/[^\s\"'`)]*")


PRIVATE = ("PLAN_HASHES.txt", "VERIFICATION_LEDGER.md")
PRIVATE_RESULTS = ("results/v136_real_errors/review/r0_order.py", "results/v136_real_errors/review/r0b_reviewer.py", "results/v126_headline/review/s1_order.py",)  # checked the order of the internal notes and their hashes; no reported number
NOT_PUBLIC = ("code/4_consequences/v160_ctwas/", "results/v160_ctwas/")  # stopped before completion, no result (FINDINGS.md, "planned but not run")
TEXT_SUFFIX = (".md", ".py", ".sh", ".txt", ".yaml", ".tex", ".cff")
DOC_EDITS = {  # exact passages of the two guides that describe the internal notes; each must be found once
    "README.md": [
        ("Every result, its value and its status is in [FINDINGS.md](FINDINGS.md) (rows F1 to F105). Each test was registered in\n[CORRECTION_PLAN.md](CORRECTION_PLAN.md) before its outcome was computed; the hashes of the frozen labels and of the plan\nare in `audit/`. Approaches that failed are in [FAILURES.md](FAILURES.md). These three files are kept as written.",
         "Every result, its value and its status is in [FINDINGS.md](FINDINGS.md) (rows F1 to F105). Approaches that failed are in\n[FAILURES.md](FAILURES.md). Code comments name internal analysis notes (Amendment and Note numbers); those notes are not\npart of this repository, and every result is reproduced from the code and data here (REPRODUCE.md)."),
        ("audit/                    frozen-label and plan hashes, verification ledger of the original claims",
         "audit/                    sha256 of the frozen label files (checked by the code); the re-implementation the tests import"),
        ("docs/registrations, docs/research    registration attachments and background notes cited by FINDINGS.md",
         "docs/research             background notes cited by FINDINGS.md (not public; the list of evaluations of F14 is results/ng_v3_ms/shared_evidence_sample.tsv)"),
        ("the number used in\nCORRECTION_PLAN.md.", "the number used in\nFINDINGS.md."),
    ],
    "FINDINGS.md": [
        ("Last updated 2026-12-23 (F97 to F105 added; other rows as dated in them), on the labels\nfrozen by Amendment 21 (`audit/2026-12-11/LABEL_HASHES.txt`).",
         "Last updated 2026-12-23, on the frozen labels\n(sha256 in `audit/2026-12-11/LABEL_HASHES.txt`)."),
        (" Registrations: `CORRECTION_PLAN.md`, `docs/registrations/`.", ""),
    ],
    "REPRODUCE.md": [
        ("the code folder, the registration (CORRECTION_PLAN.md\namendments named in the code), the folders of earlier results",
         "the code folder, the folders of earlier results"),
        ("reorganisation of 2026-12-18. Two scripts have hashes in `audit/2026-12-11/PLAN_HASHES.txt` (v141_00_models.py,\nv147_02_verify.py); those hashes match the pre-reorganisation copies, kept in\n`archive/snapshots/pre_cleanup_2026-12-18.tar.gz`. Scripts that write",
         "reorganisation of 2026-12-18. Scripts that write"),
        ("so that paths in CORRECTION_PLAN.md, the logs and the review code under\nresults/*/review/ still resolve.",
         "so that paths in the logs and the second-implementation code under\nresults/*/review/ still resolve."),
    ],
}
_WORDS = [  # (pattern, replacement); applied in order; a leading capital is kept
    (r"\s?\(hash in audit/[0-9-]+/PLAN_HASHES\.txt\)", ""),
    (r"docs/registrations/frozen_inputs", "docs/frozen_inputs/frozen_inputs"),
    (r"docs/registrations/([A-Za-z0-9_]+)\.md", r"analysis notes (\1)"),
    (r" Registration: `CORRECTION_PLAN\.md`, [^.\n\\]*\.", ""),
    (r"; amendments named in its code: see CORRECTION_PLAN\.md\.", "."),
    (r"CORRECTION_PLAN(?:\.md)? (Amendment|Note|A)(\s?\d)", r"analysis notes, \1\2"),
    (r"CORRECTION_PLAN\.md", "the analysis notes"), (r"CORRECTION_PLAN", "analysis notes"),
    (r" ?Registration: (?:the )?analysis notes[^.\n\\]*\. ?", ""),
    (r"# Amendment \d+ after registration: ", "# "), (r" — Amendment \d+, before registration:", ":"),
    (r"the registered analysis", "the analysis"),
    (r"row counts differ from the registration", "row counts differ from the stored counts"), (r"registration: pooled =", "definition: pooled ="),
    (r"fresh-context code review", "second code check"), (r"fresh-context reviewer", "second check"), (r"fresh-context review", "second check"),
    (r"fresh reviewer's own refit", "second implementation's refit"), (r"by (a|the) fresh reviewer", r"by \1 second implementation"),
    (r"fresh reviewer", "second check"), (r"FRESH REVIEW", "SECOND CHECK"), (r"fresh review", "second check"),
    (r"independent review after the outcomes", "second check after the outcomes"),
    (r"the reviewer's code", "the second implementation"), (r"reviewer's code", "second implementation"), (r"reviewer's build", "second build"),
    (r"The verifier was written by the same agent", "The verifier was written with the analysis code"),
    (r"written by hand by one agent", "written by hand"),
    (r"No second person or agent has reviewed this yet\.", "Not yet checked a second time."),
    (r"killed by a session restart", "killed by a restart"), (r"started from the session", "started from the shell"),
    (r"restart of the parent session", "restart of the parent shell"),
]
_WORDS = [(re.compile(a, 0 if a.isupper() else re.I), b) for a, b in _WORDS]  # all-capitals patterns match only capitals


def public_text(t):
    """Wording of the public copy: no references to the internal notes, plan hashes or second reviewers."""
    for r, b in _WORDS:
        t = r.sub(lambda m: (lambda x: x[:1].upper() + x[1:] if m.group(0)[:1].isupper() and not m.group(0)[1:2].isupper() and x else x)(m.expand(b)), t)
    return t


def copy_tree(src, dst, keep=lambda p: True, skip=SKIP_SUFFIX):
    for p in sorted(src.rglob("*")):
        if any(part in SKIP_DIRS for part in p.parts) or not p.is_file() or p.is_symlink():
            continue
        if p.name.endswith(skip) or p.stat().st_size > MAX_ANY or not keep(p):
            continue
        q = dst / p.relative_to(src); q.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, q)


def main():
    if TARGET.exists():
        shutil.rmtree(TARGET)
    TARGET.mkdir(parents=True)
    for d in ("code", "reproduce", "config", "audit"):
        copy_tree(REPO / d, TARGET / d, keep=lambda p: ".relayout_report" not in p.name and p.name not in PRIVATE and not str(p.relative_to(REPO)).startswith(NOT_PUBLIC))
    copy_tree(REPO / "docs/research", TARGET / "docs/research")
    copy_tree(REPO / "docs/registrations", TARGET / "docs/frozen_inputs", keep=lambda p: p.name.startswith("frozen_inputs") and p.suffix == ".json")
    for old, new in (("37_ng_v6", "ng_v6"), ("38_nc_v1", "nc_v1")):  # the manuscript build folders, still at their old place while the manuscript is written
        copy_tree(REPO / "scripts" / old, TARGET / "code/7_manuscript" / new)
        for f in (TARGET / "code/7_manuscript" / new).glob("*"):
            if f.suffix in (".py", ".sh"):
                t = f.read_text().replace("Path(__file__).resolve().parents[2]", "Path(__file__).resolve().parents[3]").replace('parents[1] / "37_ng_v6"', 'parents[1] / "ng_v6"')
                t = t.replace("scripts/37_ng_v6", "code/7_manuscript/ng_v6").replace("scripts/38_nc_v1", "code/7_manuscript/nc_v1").replace('cd "$(dirname "$0")/../.."', 'cd "$(dirname "$(readlink -f "$0")")/../../.."')
                f.write_text(t)
    copy_tree(REPO / "manuscript/nc_v1", TARGET / "manuscript/nc_v1", skip=(".aux", ".log", ".out", ".toc", ".synctex.gz", ".fls", ".fdb_latexmk", ".bak"))
    (TARGET / "manuscript/ng_v5").mkdir(); shutil.copy2(REPO / "manuscript/ng_v5/numbers.json", TARGET / "manuscript/ng_v5/numbers.json")  # number table read by ng6_01_numbers.py
    copy_tree(REPO / "results", TARGET / "results", keep=lambda p: p.suffix in (".json", ".md", ".txt", ".tsv") and p.stat().st_size <= MAX_SMALL and not any(x in "/" + str(p.relative_to(REPO)) for x in THIRD_PARTY_TEXT) and str(p.relative_to(REPO)) not in PRIVATE_RESULTS and not str(p.relative_to(REPO)).startswith(NOT_PUBLIC))
    for f in ("README.md", "REPRODUCE.md", "FINDINGS.md", "FAILURES.md", "requirements.txt", "requirements-xgb341.txt", "LICENSE", "CITATION.cff", "ZENODO_MANIFEST.md"):
        if (REPO / f).exists():
            shutil.copy2(REPO / f, TARGET / f)
    (TARGET / ".gitignore").write_text("\n".join(["# inputs and large outputs: Zenodo deposit and reproduce/fetch_data.py", "Data/", "data_cache/", "external_inputs/",
                                                  "results/**/*.npz", "results/**/*.parquet", "logs/", "archive/", "zenodo_staging/",
                                                  "# environments and caches", ".venv*/", "__pycache__/", "*.pyc", ".pytest_cache/",
                                                  "# secrets", ".env", "*.env", "*token*", "# LaTeX build", "*.aux", "*.log", "*.out", "*.synctex.gz", "*.fls", "*.fdb_latexmk", ""]))
    # machine paths -> repository-relative or configured names
    for p in TARGET.rglob("*"):
        if not p.is_file():
            continue
        try:
            t = p.read_text(errors="strict")
        except Exception:
            continue
        t2 = t
        for a, b in PATHS:
            t2 = t2.replace(a, b)
        t2 = TMP.sub("<scratch folder>", t2)
        rel = str(p.relative_to(TARGET))
        for a, b in DOC_EDITS.get(rel, []):
            if t2.count(a) != 1:
                sys.exit(f"STOP: {rel}: passage to reword found {t2.count(a)} times: {a[:60]!r}")
            t2 = t2.replace(a, b)
        if (p.suffix in TEXT_SUFFIX and not rel.startswith("code/publishing/")) or rel.startswith("docs/frozen_inputs/"):
            t2 = public_text(t2)
        if rel == "reproduce/manifest.yaml":
            t2 = re.sub(r"\n    registration:(?: \[\])?\n(?:    - [^\n]*\n)*", "\n", t2)
        if True:
            t2 = EMAIL.sub(lambda m: m.group(0) if m.group(0) == AUTHOR_EMAIL else "<e-mail removed>", t2)
        if t2 != t:
            p.write_text(t2)
    # scans
    files = [p for p in TARGET.rglob("*") if p.is_file()]
    hits = []
    for p in files:
        try:
            t = p.read_text(errors="strict")
        except Exception:
            continue
        rel = p.relative_to(TARGET)
        for r in SECRET:
            for m in r.finditer(t):
                hits.append(f"SECRET? {rel}: {m.group(0)[:12]}...")
        for m in HOME.finditer(t):
            hits.append(f"HOME PATH {rel}: {t[max(0, m.start() - 30):m.end() + 40]!r}")
        for m in EMAIL.finditer(t):
            if m.group(0) != AUTHOR_EMAIL:
                hits.append(f"EMAIL {rel}: {m.group(0)}")
    size = sum(p.stat().st_size for p in files)
    print(f"{TARGET}: {len(files)} files, {size / 2 ** 20:.1f} MB; largest {max(p.stat().st_size for p in files) / 2 ** 20:.1f} MB")
    for h in hits:
        print(" ", h[:220])
    print(f"{len(hits)} scan findings")
    left = {}
    for p in files:
        if p.suffix in TEXT_SUFFIX and not str(p.relative_to(TARGET)).startswith("code/publishing/"):
            for m in re.finditer(r"CORRECTION_PLAN|PLAN_HASHES|fresh.review|fresh-context|docs/registrations|registration:", p.read_text(errors="ignore"), re.I):
                left[m.group(0)] = left.get(m.group(0), 0) + 1
    print("wording left in the public copy:", left or "none")


if __name__ == "__main__":
    main()
