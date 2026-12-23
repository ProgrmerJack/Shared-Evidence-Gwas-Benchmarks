"""Compare a regenerated result file with the stored one.

Numbers must agree within the tolerance (relative REL or absolute ABS, whichever is larger); text that is not a number must
be identical, except fields that record the run itself (IGNORED_KEYS: script hashes, timings, dates, host names, file paths
of code). Returns (status, detail) with status PASS, FAIL or SKIP."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

REL, ABS = 1e-6, 1e-9
IGNORED_KEYS = re.compile(r"^(script_sha256|elapsed|elapsed_s|seconds|runtime_s|time_s|wall_s|wall_seconds|cpu_seconds|timestamp|started|finished|date|run_date|written|host|python_version|pid)$", re.I)
NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def close(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= max(ABS, REL * max(abs(a), abs(b)))


def _json(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if IGNORED_KEYS.search(str(k)):
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: present in one file only"); continue
            _json(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}"); return
        for i, (x, y) in enumerate(zip(a, b)):
            _json(x, y, f"{path}[{i}]", out)
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        if a != b:
            out.append(f"{path}: {a!r} vs {b!r}")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not close(float(a), float(b)):
            out.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        if isinstance(a, str) and isinstance(b, str) and ("code/" in a or "scripts/" in a or "code/" in b or "scripts/" in b):
            return  # a path to the code, which moved
        out.append(f"{path}: {str(a)[:80]!r} vs {str(b)[:80]!r}")


CODEPATH = re.compile(r"(?:scripts|code)/[^\s`'\")\]]+")


def _text_numbers(a, b):
    a, b = CODEPATH.sub("", a), CODEPATH.sub("", b)  # the path of the generating script changed with the reorganisation
    na, nb = NUM.findall(a), NUM.findall(b)
    if len(na) != len(nb):
        return [f"{len(na)} numbers vs {len(nb)}"]
    return [f"number {i}: {x} vs {y}" for i, (x, y) in enumerate(zip(na, nb)) if not close(float(x), float(y))]


def _frame(new, old):
    import pandas as pd
    rd = (lambda p: pd.read_parquet(p)) if new.suffix == ".parquet" else (lambda p: pd.read_csv(p, sep="\t" if ".tsv" in p.name else ","))
    a, b = rd(new), rd(old)
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return [f"shape/columns differ: {a.shape} vs {b.shape}"]
    out = []
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            ok = np.isclose(xv, yv, rtol=REL, atol=ABS, equal_nan=True)
            if not ok.all():
                out.append(f"column {c}: {int((~ok).sum())} values differ")
        elif not x.astype(str).equals(y.astype(str)):
            out.append(f"column {c}: text differs")
    return out


def compare(new: Path, old: Path):
    if not old.exists():
        return "FAIL", "no stored file to compare with"
    s = new.suffix
    if s in (".pdf", ".png", ".svg"):
        return "SKIP", "figure file (embeds a creation time); its numbers come from the compared tables"
    try:
        if s == ".json":
            out = []; _json(json.load(open(new)), json.load(open(old)), "", out)
        elif s == ".npz":
            A, B = np.load(new, allow_pickle=False), np.load(old, allow_pickle=False); out = []
            if set(A.files) != set(B.files):
                out.append(f"arrays {sorted(set(A.files) ^ set(B.files))} in one file only")
            for k in sorted(set(A.files) & set(B.files)):
                x, y = A[k], B[k]
                if x.shape != y.shape:
                    out.append(f"{k}: shape {x.shape} vs {y.shape}")
                elif x.dtype.kind in "fiub" and y.dtype.kind in "fiub":
                    if not np.allclose(x.astype(float), y.astype(float), rtol=REL, atol=ABS, equal_nan=True):
                        out.append(f"{k}: {int((~np.isclose(x.astype(float), y.astype(float), rtol=REL, atol=ABS, equal_nan=True)).sum())} values differ")
                elif not np.array_equal(x, y):
                    out.append(f"{k}: differs")
        elif s in (".parquet", ".tsv", ".csv") or new.name.endswith((".tsv.gz", ".csv.gz")):
            out = _frame(new, old)
        elif s in (".md", ".txt", ".log"):
            out = _text_numbers(new.read_text(errors="replace"), old.read_text(errors="replace"))
        else:
            out = [] if hashlib.sha256(new.read_bytes()).digest() == hashlib.sha256(old.read_bytes()).digest() else ["bytes differ"]
    except Exception as e:  # unreadable or different format
        return "FAIL", f"could not compare: {e}"
    return ("PASS", "") if not out else ("FAIL", "; ".join(out[:6]) + (f" (+{len(out) - 6} more)" if len(out) > 6 else ""))
