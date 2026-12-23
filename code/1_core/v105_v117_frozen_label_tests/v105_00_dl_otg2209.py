"""v105_00 — download Open Targets Genetics 22.09 tables needed to place Minikel's OTG associations (Amendment 9, P2a):
l2g, manhattan, lut/genes-index. Into Data/otg_22_09/<table>/ with PROVENANCE.txt (URL, UTC time, sha256 per file).

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Raw inputs named in this file or its imports: Data/otg_22_09.
  Former path: scripts/11_v105/v105_00_dl_otg2209.py
End of reproduction notes.
"""
import hashlib
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://ftp.ebi.ac.uk/pub/databases/opentargets/genetics/22.09/"
TABLES = ["l2g", "manhattan", "lut/genes-index", "lut/study-index"]
DEST = Path(__file__).resolve().parents[3] / "Data/otg_22_09"


def listing(t):
    for i in range(8):
        try:
            h = urllib.request.urlopen(BASE + t + "/", timeout=120).read().decode()
            break
        except Exception:
            time.sleep(10 * (i + 1))
    else:
        raise RuntimeError(f"listing failed {t}")
    return sorted(set(re.findall(r'href="([^"?/][^"]*\.(?:parquet|json|json\.gz))"', h)))


def get(args):
    t, f = args
    out = DEST / t / f
    if out.exists() and out.stat().st_size > 0:
        return t, f, hashlib.sha256(out.read_bytes()).hexdigest()
    for i in range(6):
        try:
            data = urllib.request.urlopen(BASE + t + "/" + f, timeout=300).read()
            out.write_bytes(data)
            return t, f, hashlib.sha256(data).hexdigest()
        except Exception:
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"failed {t}/{f}")


def main():
    jobs = []
    for t in TABLES:
        (DEST / t).mkdir(parents=True, exist_ok=True)
        files = listing(t)
        print(t, len(files), flush=True)
        jobs += [(t, f) for f in files]
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(get, jobs))
    with open(DEST / "PROVENANCE.txt", "w") as fh:
        fh.write(f"Open Targets Genetics release 22.09 ({BASE}), tables {TABLES}; downloaded {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} "
                 "by code/1_core/v105_v117_frozen_label_tests/v105_00_dl_otg2209.py (Amendment 9, P2a). Minikel 2024 built its OTG associations from OTG 22.09 l2g "
                 "(src/analytic_data_export.R). Files unchanged. sha256:\n")
        for t, f, h in res:
            fh.write(f"{h}  {t}/{f}\n")
    print("files", len(res))


if __name__ == "__main__":
    main()
