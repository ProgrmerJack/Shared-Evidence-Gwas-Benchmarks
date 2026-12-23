"""v165_02 — fetches the outcome GWAS rows within 2.5 Mb (GRCh38) of the labelled leads of the studies planned by v165_01, with the functions of v153_01 (GWAS Catalog harmonised files, no login): indexed files by
byte range through their .tbi, the others streamed whole with md5 and sha256. Indexed studies first, then whole files in the order of the plan; no whole file is started that would take the bytes transferred past 25 GB.
Stops starting new studies when less than 22 GB of disk is free or the extracts pass 4 GB. Before the main run the range reader is compared with a whole-file read of the smallest indexed file.
Writes Data/smr_new_outcomes/{regions/<studyId>.tsv.gz, records/<studyId>.json} and results/v165_new_loci_mr/{fetch_selfcheck,fetch_runs}.json, left_out.parquet (every labelled study without rows, with the reason).
A study with a record is skipped on a rerun. Mode 'provenance' writes Data/smr_new_outcomes/PROVENANCE.txt from the records, and the matching entry for reproduce/data_sources.yaml to
data_cache/v165_new_loci_mr/data_sources_entry.yaml. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v165_new_loci_mr/.
  Inputs: results/v165_new_loci_mr/{study_plan,study_files,loci}.parquet. Network: GWAS Catalog FTP over https.
  Run: code/4_consequences/v165_new_loci_mr/run_build.sh fetch provenance (detached user service, memory cap 5 GB).
End of reproduction notes.
"""
import hashlib
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from v165_01_plan import BUDGET, CACHE, DS, OUT  # noqa: E402
import v153_01_fetch as F  # noqa: E402

F.OUT, F.DS, F.BUDGET = OUT, DS, BUDGET; MIN_FREE, MAX_STORED = 22e9, 4e9


def room():
    f = shutil.disk_usage(DS).free; s = sum(p.stat().st_size for p in (DS / "regions").glob("*.gz")); return f >= MIN_FREE and s <= MAX_STORED


def records():
    return {p.stem: json.load(open(p)) for p in sorted((DS / "records").glob("*.json")) if not p.name.endswith(".error.json")}


def main():
    (DS / "regions").mkdir(parents=True, exist_ok=True); (DS / "records").mkdir(parents=True, exist_ok=True); P = pd.read_parquet(OUT / "study_plan.parquet"); path = pd.read_parquet(OUT / "study_files.parquet").set_index("studyId").path; L = pd.read_parquet(OUT / "loci.parquet"); t0 = time.time()
    if not (OUT / "fetch_selfcheck.json").exists():
        try:
            F.selfcheck(P[P.route == "tbi"].sort_values(["size", "studyId"]).studyId.iloc[0])
        except SystemExit as e:
            if e.code:
                raise
    used0 = json.load(open(OUT / "fetch_selfcheck.json"))["bytes_full"]; P = P[P.fetch]

    def go(r):
        return F.one(r.studyId, r.route, path[r.studyId], L[L.studyId == r.studyId]) if room() else {"studyId": r.studyId, "error": "not started: disk limit", "bytes_transferred": 0}
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(go, P[P.route == "tbi"].itertuples())); used = used0 + sum(r["bytes_transferred"] for r in records().values()); jobs = []
        for r in P[P.route == "full"].itertuples():
            if (DS / "records" / f"{r.studyId}.json").exists():
                continue
            if used + r.size > BUDGET:
                continue
            used += r.size; jobs.append(ex.submit(go, r))
        for j in jobs:
            j.result()
    R = records(); err = {p.name.split(".")[0]: json.load(open(p))["error"] for p in sorted((DS / "records").glob("*.error.json"))}
    err = {k: "the .tbi on the server is empty (0 bytes), so no byte ranges can be read" if path[k] and F.http(F.FTP + path[k] + ".tbi") == b"" else v for k, v in err.items()}; R = {k: v for k, v in R.items() if k in set(P.studyId)}
    plan = pd.read_parquet(OUT / "study_plan.parquet").set_index("studyId").plan; S = L.groupby("studyId").agg(pubmedId=("pubmedId", "first"), route=("route", "first"), loci=("id", "size"), genes=("label_pooled", "nunique"), n_new_F88=("new_F88", "sum"), n_primary=("strong", "sum")).reset_index(); S = S[~S.studyId.isin(set(R))]
    S["reason"] = [("not fetched: " + err[s]) if s in err else r if r.startswith("none") else plan[s] if plan[s] != "fetch" else "not started (25 GB or disk limit)" for s, r in zip(S.studyId, S.route)]; S.drop(columns="route").to_parquet(OUT / "left_out.parquet", index=False)
    q = L[L.studyId.isin(set(R))]; g = S.groupby("reason").agg(studies=("studyId", "size"), loci=("loci", "sum")); z = [r["bytes_transferred"] for r in R.values()]
    c = {"studies planned": len(P), "studies fetched": len(R), "failed": err, "by route": pd.Series([r["route"] for r in R.values()]).value_counts().to_dict(), "bytes transferred, with the self-check": int(sum(z) + used0), "rows kept": int(sum(r["rows_kept"] for r in R.values())), "stored bytes": int(sum(r["extract_size"] for r in R.values())),
         "loci of the fetched studies": len(q), "genes": int(q.label_pooled.nunique()), "whole files: md5 differs": [k for k, r in R.items() if r.get("md5_match") is False], "whole files: no md5 published": [k for k, r in R.items() if r["route"] == "full" and r.get("md5_published") is None], "left out, by reason": {k: {"studies": int(v.studies), "loci": int(v.loci)} for k, v in g.iterrows()}}
    json.dump(c, open(OUT / "fetch_runs.json", "w"), indent=1); print(json.dumps(c, indent=1)); print(round(time.time() - t0), "s")


def provenance():
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest(); R = sorted(records().values(), key=lambda r: r["studyId"]); C = json.load(open(OUT / "fetch_runs.json")); S = json.load(open(OUT / "fetch_selfcheck.json"))  # noqa: E731
    L = [f"# Outcome GWAS rows for the confirmatory Mendelian-randomisation test at loci of new GWAS (v165). Fetched {min(r['fetched_utc'] for r in R)} to {max(r['fetched_utc'] for r in R)} (UTC) without any login or form, from the",
         "# GWAS Catalog FTP over https (https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/). Licence: as stated for each study on the GWAS Catalog (not checked study by study here); cite each study.",
         "# Files were chosen from the Catalog's list of harmonised files fetched 2026-12-18 (Data/smr_disease_outcomes/harmonised_list.txt).",
         "# regions/<studyId>.tsv.gz: the header and the unchanged lines of the study's harmonised file whose position (GRCh38) lies within 2.5 Mb of a labelled lead of that study; gzip of the text, mtime 0.",
         "#   Route 'tbi': the file is bgzipped and indexed, so only the byte ranges of these windows were read (HTTP Range) using the published .tbi (its sha256 below); the reader was compared with a whole-file read",
         f"#   of {S['studyId']}: identical lines = {S['identical']}, md5 of the whole file equal to the published md5 = {S['md5_match']}.",
         "#   Route 'full': no index; the whole file was streamed, its md5 compared with the md5 the Catalog publishes, its sha256 computed, and only the window rows kept.",
         f"# Bytes transferred: {C['bytes transferred, with the self-check']:,} (budget 25,000,000,000), with the self-check's whole file. Studies fetched: {len(R)}; failed: {len(C['failed'])} {sorted(C['failed'])}.",
         f"# Whole files whose md5 differs from the published one: {C['whole files: md5 differs']}; without a published md5: {len(C['whole files: no md5 published'])}.",
         "# Left out, by reason (studies with a labelled locus; list in results/v165_new_loci_mr/left_out.parquet): " + "; ".join(f"{k}: {v['studies']} studies, {v['loci']} loci" for k, v in C["left out, by reason"].items()) + ".",
         "# records/<studyId>.json: the record of each fetch (URL, route, size and Last-Modified of the source file, checksums, windows, rows kept, bytes transferred).",
         "#", "# studyId route source_bytes last_modified source_md5 source_sha256_or_tbi_sha256 extract_sha256 extract_bytes rows url"]
    bad = [r["studyId"] for r in R if sha(DS / "regions" / f"{r['studyId']}.tsv.gz") != r["extract_sha256"]]; assert not bad, bad
    L += [" ".join(str(x) for x in (r["studyId"], r["route"], r["size"], (r.get("last_modified") or "NA").replace(" ", "_"), r.get("md5", "NA"), r.get("sha256", r.get("tbi_sha256", "NA")), r["extract_sha256"], r["extract_size"], r["rows_kept"], r["url"])) for r in R]
    (DS / "PROVENANCE.txt").write_text("\n".join(L) + "\n"); files = [DS / "PROVENANCE.txt"] + [DS / f"{d}/{r['studyId']}.{x}" for d, x in (("records", "json"), ("regions", "tsv.gz")) for r in R]
    Y = ["- path: Data/smr_new_outcomes", "  route: fetch", "  licence: GWAS Catalog summary statistics, licence as stated for each study on the Catalog (not checked study by study); see PROVENANCE.txt",
         "  origin: GWAS Catalog FTP, harmonised summary statistics (https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/); rows within 2.5 Mb of labelled leads; see PROVENANCE.txt", "  used_by_stages:", "  - v165_new_loci_mr",
         f"  size_bytes: {sum(f.stat().st_size for f in files)}", f"  n_files: {len(files)}", "  why_not_in_bundle: extracts of files kept by the GWAS Catalog; regenerated from the listed URLs",
         "  manual: run code/4_consequences/v165_new_loci_mr/run_build.sh fetch (range reads and streamed whole files of the URLs in PROVENANCE.txt); then verify the sha256 below", "  files:"]
    for f in files:
        Y += [f"  - rel: {f.relative_to(DS)}", f"    size: {f.stat().st_size}", f"    sha256: {sha(f)}"] + (["    note: written by this project; travels with the bundle"] if f.name == "PROVENANCE.txt" else [])
    CACHE.mkdir(parents=True, exist_ok=True); (CACHE / "data_sources_entry.yaml").write_text("\n".join(Y) + "\n"); print(len(R), "studies;", len(files), "files;", sum(f.stat().st_size for f in files), "bytes; every extract matches its recorded sha256")


if __name__ == "__main__":
    provenance() if sys.argv[1:] == ["provenance"] else main()
