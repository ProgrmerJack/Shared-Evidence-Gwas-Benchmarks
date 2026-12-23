"""v153_07 — writes Data/smr_disease_outcomes/PROVENANCE.txt and the entry 'Data/smr_disease_outcomes' of reproduce/data_sources.yaml from the fetch records of v153_01
(URL, route, size and Last-Modified of every source file, its md5 and sha256 when streamed whole, the sha256 of its .tbi when read by range, and size and sha256 of every kept file).
The entry is replaced if present, otherwise appended. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v153_disease_mr/ (provenance of its raw inputs).
  Inputs: Data/smr_disease_outcomes/{records,regions,harmonised_list.txt}; results/v153_disease_mr/{fetch_runs,fetch_selfcheck,counts}.json.
  Run: code/4_consequences/v153_disease_mr/run_build.sh provenance.
End of reproduction notes.
"""
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]; DS = REPO / "Data/smr_disease_outcomes"; OUT = REPO / "results/v153_disease_mr"; YML = REPO / "reproduce/data_sources.yaml"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    R = sorted((json.load(open(p)) for p in (DS / "records").glob("*.json") if not p.name.endswith(".error.json")), key=lambda r: r["studyId"])
    E = sorted(p.name for p in (DS / "records").glob("*.error.json")); FR = json.load(open(OUT / "fetch_runs.json")); SC = json.load(open(OUT / "fetch_selfcheck.json")) if (OUT / "fetch_selfcheck.json").exists() else {}
    C = json.load(open(OUT / "counts.json")); first = min(r["fetched_utc"] for r in R); last = max(r["fetched_utc"] for r in R)
    tot = sum(r["bytes_transferred"] for r in R) + SC.get("bytes_full", 0)
    L = [f"# Outcome GWAS rows for the eQTL Mendelian-randomisation test at disease and trait loci (v153). Fetched {first} to {last} (UTC) without any login or form, from the GWAS Catalog",
         "# FTP over https (https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/). Licence: as stated for each study on the GWAS Catalog (not checked study by study here); cite each study.",
         "# harmonised_list.txt: the Catalog's list of harmonised files, fetched 2026-12-18T20:46:58Z.",
         "# regions/<studyId>.tsv.gz: the header and the unchanged lines of the study's harmonised file whose position (GRCh38) lies within 2.5 Mb of a labelled lead of that study;",
         "#   gzip of the text, mtime 0. Route 'tbi': the file is bgzipped and indexed, so only the byte ranges of these windows were read (HTTP Range) using the published .tbi (its sha256 below);",
         "#   the tabix reader was checked against a whole-file read of " + str(SC.get("studyId")) + f": identical lines = {SC.get('identical')}, md5 of the whole file equal to the published md5 = {SC.get('md5_match')}.",
         "#   Route 'full': no index; the whole file was streamed, its md5 compared with the md5 the Catalog publishes (md5sum.txt or meta.yaml), its sha256 computed, and only the window rows kept",
         "#   (the disk had about 46 GB free, less than the whole files).",
         f"# Bytes transferred: {tot:,} (budget 60,000,000,000), including the self-check's whole file; not counted: partial whole-file downloads cut when the fetch was stopped once",
         "#   (2026-12-19, to drop secondary whole files), at most three files of about 0.4 to 1.5 GB each, of which only the part received was transferred.",
         f"# Studies fetched: {len(R)}; failed: {len(E)} {E[:20]}.",
         f"# Not obtained: FinnGen studies ({C['studies']['finngen_studies_left_out']}; FinnGen sends download instructions only after an online form, www.finngen.fi/en/access_results);",
         f"#   studies without a harmonised file in the Catalog; {C['studies']['full_studies_not_planned']} unindexed whole files beyond the 60 GB budget; {C['studies']['planned_full'] - sum(r['route'] == 'full' for r in R)} planned",
         "#   unindexed whole files of studies without a coincidence-filtered primary label (secondary rows only), skipped because this network gave 1.2 to 2.2 MB/s.",
         "# records/<studyId>.json: the record of each fetch (URL, route, size and Last-Modified of the source file, checksums, windows, rows kept, bytes transferred).",
         "#", "# studyId route source_bytes last_modified source_md5 source_sha256_or_tbi_sha256 extract_sha256 extract_bytes rows url"]
    for r in R:
        L.append(" ".join(str(x) for x in (r["studyId"], r["route"], r["size"], (r.get("last_modified") or "NA").replace(" ", "_"), r.get("md5", "NA"), r.get("sha256", r.get("tbi_sha256", "NA")), r["extract_sha256"], r["extract_size"], r["rows_kept"], r["url"])))
    (DS / "PROVENANCE.txt").write_text("\n".join(L) + "\n")
    files = [("PROVENANCE.txt", None, "written by this project; travels with the bundle"), ("harmonised_list.txt", "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/harmonised_list.txt", None)]
    files += [(f"records/{r['studyId']}.json", None, None) for r in R] + [(f"regions/{r['studyId']}.tsv.gz", None, None) for r in R]
    Y = ["- path: Data/smr_disease_outcomes", "  route: fetch", "  licence: GWAS Catalog summary statistics, licence as stated for each study on the Catalog (not checked study by study); see PROVENANCE.txt",
         "  origin: GWAS Catalog FTP, harmonised summary statistics (https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/); rows within 2.5 Mb of labelled leads; see PROVENANCE.txt", "  used_by_stages:", "  - v153_disease_mr",
         f"  size_bytes: {sum((DS / f).stat().st_size for f, _, _ in files)}", f"  n_files: {len(files)}", "  why_not_in_bundle: extracts of files kept by the GWAS Catalog; regenerated from the listed URLs",
         "  manual: run code/4_consequences/v153_disease_mr/run_build.sh counts fetch (range reads and streamed whole files of the URLs in PROVENANCE.txt); then verify the sha256 below", "  files:"]
    for f, url, note in files:
        p = DS / f; Y += [f"  - rel: {f}", f"    size: {p.stat().st_size}", f"    sha256: {sha(p)}"] + ([f"    url: {url}"] if url else []) + ([f"    note: {note}"] if note else [])
    t = YML.read_text().split("\n"); i = next((k for k, x in enumerate(t) if x == "- path: Data/smr_disease_outcomes"), None)
    if i is not None:
        j = next((k for k in range(i + 1, len(t)) if t[k].startswith("- path: ") or (t[k] and not t[k].startswith(" ") and not t[k].startswith("-"))), len(t)); t = t[:i] + Y + t[j:]
    else:
        j = next((k for k in range(len(t)) if t[k] and not t[k].startswith(" ") and not t[k].startswith("-") and k > 3 and t[k - 1].startswith(" ")), len(t))  # end of the sources list
        t = t[:j] + Y + t[j:]
    YML.write_text("\n".join(t)); print(len(R), "studies;", len(files), "files listed")


if __name__ == "__main__":
    main()
