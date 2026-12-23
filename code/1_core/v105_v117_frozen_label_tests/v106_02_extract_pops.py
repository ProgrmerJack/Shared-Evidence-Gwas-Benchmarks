"""v106_02 — extract the PoPS feature matrices (munged) and the 1000G EUR plink reference from Zenodo 19986368
(refdir_v1.zip, CC BY 4.0) by HTTP range requests, member by member (zipfile verifies each CRC on read). Stops if free
space on /home would fall below 12 GB. Writes Data/pops_zenodo_19986368/ with PROVENANCE.txt (sha256 per file).

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Raw inputs named in this file or its imports: Data/pops_zenodo_19986368.
  Former path: scripts/11_v105/v106_02_extract_pops.py
End of reproduction notes.
"""
import hashlib
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote_zip import open_remote  # noqa: E402

URL = "https://zenodo.org/records/19986368/files/refdir_v1.zip?download=1"
DEST = Path(__file__).resolve().parents[3] / "Data/pops_zenodo_19986368"
PREFIX = "refdir/2_pops_files/data_from_dropbox/"
FLOOR = 12 * 1024 ** 3


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    z = open_remote(URL)
    members = [i for i in z.infolist() if i.filename.startswith(PREFIX) and not i.is_dir() and "/nafld/" not in i.filename]
    need = sum(i.file_size for i in members)
    free = shutil.disk_usage("/home").free
    print(f"members {len(members)}, uncompressed {need / 1e9:.2f} GB, free {free / 1e9:.2f} GB", flush=True)
    if free - need < FLOOR:
        raise SystemExit("would fall below the 12 GB floor")
    lines = []
    for k, i in enumerate(members):
        rel = i.filename[len(PREFIX):]
        out = DEST / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and out.stat().st_size == i.file_size:
            lines.append(f"{hashlib.sha256(out.read_bytes()).hexdigest()}  {rel}"); continue
        for attempt in range(4):
            try:
                with z.open(i) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst, 8 * 1024 * 1024)
                break
            except Exception as e:
                print("retry", rel, e, flush=True); time.sleep(10)
        lines.append(f"{hashlib.sha256(out.read_bytes()).hexdigest()}  {rel}")
        if k % 100 == 0:
            print(k, rel, f"free {shutil.disk_usage('/home').free / 1e9:.2f} GB", flush=True)
    (DEST / "PROVENANCE.txt").write_text(
        "Zenodo record 19986368 (doi:10.5281/zenodo.19986368), 'GMIP-PLSR Reference Data', Kanchwala, Xing, Xuan, v1 2026-05-02, "
        "licence CC BY 4.0. Archive refdir_v1.zip (md5 a9a282acc0a87a7e570525fa84d001bc per Zenodo); only members under "
        f"{PREFIX} (folder name: the Weeks/PoPS Dropbox release: munged PoPS features, 1000G EUR plink files) were read by HTTP "
        f"range requests (code/1_core/v105_v117_frozen_label_tests/remote_zip.py; CRC checked by zipfile) on {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}. "
        "Files unchanged. sha256:\n" + "\n".join(lines) + "\n")
    print("done", len(lines), f"free {shutil.disk_usage('/home').free / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
