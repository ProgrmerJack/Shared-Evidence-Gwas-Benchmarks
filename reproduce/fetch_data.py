"""Download the inputs that are not in the Zenodo deposit, from their official locations, and check every file's sha256.

  python reproduce/fetch_data.py list                 sources, route (bundle or fetch), licence, size
  python reproduce/fetch_data.py verify [PATH]        check that every listed file is present with the recorded sha256
  python reproduce/fetch_data.py download [PATH]      download missing or different files that have a direct URL

PATH limits the action to one source (for example Data/ot_25_12). Sources whose files come out of an archive or need a
manual step carry a 'manual' note; follow it, then run verify. Files are written under Data/ (the repository) or, for
paths starting with external:, under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root). The list of files and
checksums is reproduce/data_sources.yaml. FLAMES_FETCH_ROOT redirects all writes to another folder (used for testing)."""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(REPO / "config/paths.yaml"))
SRC = yaml.safe_load(open(REPO / "reproduce/data_sources.yaml"))["sources"]


def base(path):
    root = os.environ.get("FLAMES_FETCH_ROOT")
    if path.startswith("external:"):
        ext = Path(os.environ.get("NEWBIO_ROOT", (REPO / CFG["external_root"]).resolve())) / "data/external"
        return (Path(root) / "external" if root else ext) / path.split(":", 1)[1]
    return (Path(root) if root else REPO) / path


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def files_of(s):
    b = base(s["path"])
    if s.get("single_file"):
        return [(b, s["files"][0])]
    return [(b / f["rel"], f) for f in s.get("files") or []]


def main(argv):
    if not argv or argv[0] not in ("list", "verify", "download"):
        print(__doc__); return 2
    only = argv[1] if len(argv) > 1 else None
    sel = [s for s in SRC if only is None or s["path"] == only]
    if only and not sel:
        sys.exit(f"no source {only}")
    if argv[0] == "list":
        for s in sel:
            print(f"{s['route']:7s} {s.get('size_bytes', 0) / 1e9:8.3f} GB  {len(s.get('files') or []):6d} files  {s['path']:48s} {s['licence']}")
        return 0
    bad = 0
    for s in sel:
        if argv[0] == "download" and s["route"] != "fetch":
            continue
        miss = []
        for p, f in files_of(s):
            ok = p.exists() and p.stat().st_size == f["size"] and sha256(p) == f["sha256"]
            if ok:
                continue
            if argv[0] == "download" and f.get("url"):
                p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_name(p.name + ".part")
                print(f"  get {f['url']}")
                urllib.request.urlretrieve(f["url"], tmp)
                if sha256(tmp) != f["sha256"]:
                    print(f"  CHECKSUM MISMATCH {p} (kept as {tmp})"); bad += 1; continue
                tmp.rename(p); continue
            miss.append(str(p))
        state = "OK" if not miss else f"{len(miss)} of {len(s.get('files') or [])} files missing or different"
        print(f"{s['path']}: {state}" + (f"\n  manual step: {s['manual']}" if miss and s.get("manual") else ""))
        bad += bool(miss)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
