"""Create a Zenodo DRAFT for the data and results deposit, upload the staged files and stop. A new record is never published from here.

  python code/publishing/zenodo_upload.py             # zenodo.org: create the draft and upload in one go
  python code/publishing/zenodo_upload.py --reserve   # create the draft and reserve the DOI only, no files
  python code/publishing/zenodo_upload.py --upload    # upload the staged files to the draft in ZENODO_DRAFT.json
  python code/publishing/zenodo_upload.py --upload --files a,b   # only these staged files (a file of the same name already in the draft is deleted first)
  python code/publishing/zenodo_upload.py --sandbox   # sandbox.zenodo.org, for a test
  python code/publishing/zenodo_upload.py --dry-run   # print what would be uploaded, contact nobody
  python code/publishing/zenodo_upload.py --replace   # published record of ZENODO_DRAFT.json: open an edit under the same DOI and replace the files that differ from the staged ones; the public record does not change
  python code/publishing/zenodo_upload.py --replace --publish 1.1.0 "what is new"   # publish that edit with this version and a sentence added to the description; stops unless every file equals its staged copy

--reserve then --upload lets the DOI be written into the code and manuscript before they are staged.

Reads the access token from the environment variable ZENODO_TOKEN or from a line ZENODO_TOKEN=... in .env at the repository
root (.env is in .gitignore; never commit it). Uploads every file in zenodo_staging/upload/ (build it first with
code/publishing/build_zenodo_staging.py), asks Zenodo to reserve a DOI, saves the draft id, reserved DOI and edit link to
zenodo_staging/ZENODO_DRAFT.json, and stops. Publishing is permanent: review the draft in the Zenodo web interface and
press Publish there. Running the script again creates another draft. Needs the package requests."""
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STAGE = REPO / "zenodo_staging/upload"
SANDBOX = "--sandbox" in sys.argv
HOST = "https://sandbox.zenodo.org" if SANDBOX else "https://zenodo.org"
API = HOST + "/api/deposit/depositions"

METADATA = {
    "title": "Shared evidence in GWAS-to-gene benchmarks: results, derived inputs and redistributable data",
    "upload_type": "dataset",
    "version": "1.0.0",
    "language": "eng",
    "description": (
        "Results and inputs of a study of how benchmarks for GWAS-to-gene methods (L2G, cS2G, FLAMES and others) judge "
        "evidence that is shared between the labels and the method's features, such as QTL colocalisation.<br><br>"
        "results.tar.gz: every result folder cited in FINDINGS.md, with the intermediate tables from which the analysis steps "
        "start and the frozen label files whose sha256 are listed in audit/. data_redistributable.tar.gz: the inputs that "
        "may be redistributed (open-licence supplements, Open Targets extracts, cS2G scores, CRISPR screens under CC BY), "
        "trimmed to the files the code reads. Large or restricted inputs (Open Targets releases, PoPS, FLAMES annotation, "
        "ChEMBL, sources without an open licence) are downloaded from their official locations by reproduce/fetch_data.py, "
        "which checks every file against the sha256 in data_sources.yaml. code.zip: the code repository at the time of "
        "deposit. Unpack the archives in the repository root; see README.md and REPRODUCE.md there.<br><br>"
        "Licences: data produced by this project CC BY 4.0; code MIT; third-party files keep their own licences "
        "(data_sources.yaml)."),
    "creators": [{"name": "Ashuraliyev, Abduxoliq", "affiliation": "Independent Researcher, Open Data Initiative, Tashkent, Uzbekistan",
                  "orcid": "0009-0003-5482-5526"}],
    "keywords": ["GWAS", "locus-to-gene", "benchmark", "colocalisation", "QTL", "label leakage", "Open Targets", "reproducibility"],
    "license": "cc-by-4.0",
    "access_right": "open",
    "related_identifiers": [{"identifier": "https://github.com/ProgrmerJack/Shared-Evidence-Gwas-Benchmarks", "relation": "isSupplementTo", "scheme": "url"}],
    "prereserve_doi": True,
}


def token():
    t = os.environ.get("ZENODO_TOKEN")
    if t:
        return t.strip()
    p = REPO / ".env"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            if line.strip().upper().startswith("ZENODO_TOKEN"):
                return line.split("=", 1)[1].strip().strip("'\"")
    sys.exit("no token: set ZENODO_TOKEN or add ZENODO_TOKEN=... to .env")


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(2 ** 24), b""):
            h.update(b)
    return h.hexdigest()


def replace_files(files):
    """Edit of a published record (Zenodo allows a change of files under the same DOI for some weeks after publication)."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    import requests
    rec = json.load(open(REPO / "zenodo_staging/ZENODO_DRAFT.json")); R = f"{HOST}/api/records/{rec['deposit_id']}"; U = R + "/draft"; A = {"Authorization": f"Bearer {token()}"}; H = {**A, "Accept": "application/vnd.inveniordm.v1+json", "Content-Type": "application/json"}; want = {p.name: md5(p) for p in files}

    def held():
        r = requests.get(U + "/files", headers=H, timeout=120); r.raise_for_status(); return {e["key"]: (e.get("checksum") or "").replace("md5:", "") if e.get("status") == "completed" else None for e in r.json()["entries"]}

    def equal():
        h = held(); [print(f"  {'same     ' if h.get(k) == want.get(k) else 'DIFFERENT'}  {k}", flush=True) for k in sorted(set(h) | set(want))]; return h == want

    def drop(k):
        """The old copy leaves the edit; one file at a time, because two removals at once collide (FAILURES.md, 2026-12-23)."""
        for _ in range(5):
            d = requests.delete(f"{U}/files/{k}", headers=H, timeout=120)
            if d.status_code == 204 or k not in held():
                return
            time.sleep(5)
        raise SystemExit(f"could not remove the old copy of {k} from the edit: HTTP {d.status_code}")

    def put(p):
        for i in range(8):
            try:
                if i:
                    drop(p.name)
                r = requests.post(U + "/files", headers=H, json=[{"key": p.name}], timeout=120)
                if r.ok:
                    with open(p, "rb") as fh:  # a connection that takes no data for 60 s counts as lost; a new one starts the file again
                        r = requests.put(f"{U}/files/{p.name}/content", headers={**A, "Content-Type": "application/octet-stream"}, data=fh, timeout=(60, 7200))
                    r = requests.post(f"{U}/files/{p.name}/commit", headers=H, timeout=900) if r.ok else r
                    if r.ok and held().get(p.name) == want[p.name]:
                        print("  uploaded, md5 matches ", p.name, flush=True); return
                why = f"HTTP {r.status_code}"
            except requests.exceptions.RequestException as e:
                why = type(e).__name__
            print(f"  attempt {i + 1} failed for {p.name}: {why}", flush=True); time.sleep(10)
        print("  GAVE UP ", p.name, flush=True)
    if "--publish" not in sys.argv:
        for u, what in ((U, "open edit"), (R + "/file-modification", "allow a change of files")):
            r = requests.post(u, headers=H, json={}, timeout=120); print(what, r.status_code, flush=True)
        h = held(); new = [p for p in files if h.get(p.name) != want[p.name]]
        for k in [p.name for p in new if p.name in h] + [k for k in h if k not in want]:
            drop(k)
        big = [p for p in new if p.stat().st_size > 5e8]
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(put, big))
        [put(p) for p in new if p not in big]; ok = equal(); print("edit equals the staged files:", ok, flush=True); return 0 if ok else 1
    ver, note = sys.argv[sys.argv.index("--publish") + 1:][:2]
    if not equal():
        sys.exit("not published: the edit differs from the staged files")
    j = requests.get(U, headers=H, timeout=120).json(); m = j["metadata"]; m["version"] = ver; add = f"<br><br>Version {ver}: {note}"; m["description"] += "" if add in m["description"] else add
    r = requests.put(U, headers=H, json={k: j[k] for k in ("access", "files", "metadata", "pids", "custom_fields") if k in j}, timeout=120); k = r.json()
    if not r.ok or k.get("errors") or k["pids"]["doi"]["identifier"] != rec["reserved_doi"]:
        sys.exit(f"not published: metadata refused, HTTP {r.status_code} {k.get('errors')}")
    q = requests.post(U + "/actions/publish", headers=H, timeout=600); print("publish", q.status_code, q.json().get("status")); return 0 if q.ok else 1


def main():
    files = sorted(p for p in STAGE.iterdir() if p.is_file()) if STAGE.is_dir() else []
    if "--files" in sys.argv:  # upload only these staged files, e.g. --files results.tar.gz,code.zip
        keep = set(sys.argv[sys.argv.index("--files") + 1].split(","))
        files = [p for p in files if p.name in keep]
    if not files:
        sys.exit(f"nothing staged in {STAGE}; run code/publishing/build_zenodo_staging.py first")
    print(f"target {API}; {len(files)} files, {sum(p.stat().st_size for p in files) / 1e9:.2f} GB")
    for p in files:
        print(f"  {p.stat().st_size / 1e9:8.3f} GB  {p.name}")
    if "--dry-run" in sys.argv:
        return 0
    if "--replace" in sys.argv:
        return replace_files(files)
    import requests
    h = {"Authorization": f"Bearer {token()}"}
    rec = REPO / "zenodo_staging/ZENODO_DRAFT.json"
    if "--upload" in sys.argv:
        prev = json.load(open(rec))
        r = requests.get(f"{API}/{prev['deposit_id']}", headers=h, timeout=120)
        if r.status_code != 200:
            sys.exit(f"reading draft {prev['deposit_id']} failed: HTTP {r.status_code}: {r.text[:400]}")
        dep = r.json()
        if dep.get("submitted"):
            sys.exit(f"deposit {dep['id']} is already published; nothing uploaded")
    else:
        r = requests.post(API, headers={**h, "Content-Type": "application/json"}, json={"metadata": METADATA}, timeout=120)
        if r.status_code != 201:
            sys.exit(f"creating the draft failed: HTTP {r.status_code}: {r.text[:400]}")
        dep = r.json()
    did, bucket = dep["id"], dep["links"]["bucket"]
    doi = (dep.get("metadata", {}).get("prereserve_doi") or {}).get("doi", "not returned")
    print(f"draft {did}; reserved DOI {doi}")
    if "--reserve" in sys.argv:
        files = []
    failed = []
    old = {(f.get("filename") or f.get("key")): f for f in dep.get("files", [])}
    for p in files:
        if p.name in old:  # replace: delete the earlier copy in the draft first
            d = requests.delete(old[p.name]["links"]["self"], headers=h, timeout=120)
            if d.status_code not in (200, 204):
                print(f"  FAILED to delete the earlier {p.name}: HTTP {d.status_code}"); failed.append(p.name); continue
        with open(p, "rb") as fh:
            up = requests.put(f"{bucket}/{p.name}", headers=h, data=fh, timeout=None)
        ok = up.status_code in (200, 201)
        print(f"  {'uploaded' if ok else 'FAILED ' + str(up.status_code)}  {p.name}")
        if not ok:
            failed.append(p.name)
    # check what the draft now holds against the local md5
    r = requests.get(f"{API}/{did}", headers=h, timeout=120)
    held = {(f.get("filename") or f.get("key")): f.get("checksum", "").replace("md5:", "") for f in r.json().get("files", [])} if r.status_code == 200 else {}
    for p in files:
        if p.name in failed:
            continue
        md5 = hashlib.md5()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(2 ** 24), b""):
                md5.update(chunk)
        ok = held.get(p.name) == md5.hexdigest()
        print(f"  {'md5 matches' if ok else 'MD5 MISMATCH or missing'}  {p.name}")
        if not ok:
            failed.append(p.name)
    out = {"deposit_id": did, "reserved_doi": doi, "edit_url": f"{HOST}/deposit/{did}", "published": False,
           "files_in_draft": held, "failed_uploads": failed, "sandbox": SANDBOX}
    (REPO / "zenodo_staging").mkdir(exist_ok=True)
    json.dump(out, open(rec, "w"), indent=2)
    print(f"\nDRAFT created, not published. Review and publish at {out['edit_url']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
