"""v167_02 — fetch the texts of the records kept by v167_01: open-access XML from PMC (NCBI efetch, db=pmc), else the abstract (NCBI efetch, db=pubmed; Europe PMC for preprints).
Writes Data/case_texts_screen/{xml/PMC*.xml.gz,abstracts.json,PROVENANCE.txt}. Files already present are kept. Network: eutils.ncbi.nlm.nih.gov, www.ebi.ac.uk (one request at a time, below 3 per second). Run with python -P.
"""
import glob
import gzip
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v167_lib as X  # noqa: E402

EF = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?retmode=xml&db="; D = X.TXT / "xml"


def records():
    R = {}
    for f in sorted(glob.glob(str(X.TXT / "search/*.json"))):
        for x in json.load(open(f))["records"]:
            R[f"{x['source']}:{x['id']}"] = x
    return R


def main():
    R = records(); pm = sorted({x["pmcid"] for x in R.values() if x.get("pmcid")}); todo = [p for p in pm if not (D / f"{p}.xml.gz").exists()]; print(len(R), "records;", len(pm), "with a PMC id;", len(todo), "to fetch", flush=True)
    for i in range(0, len(todo), 8):
        raw = X.get(EF + "pmc&id=" + ",".join(p[3:] for p in todo[i:i + 8]), timeout=60).decode("utf8", "replace")
        for a in re.findall(r"<article[ >].*?</article>(?=\s*(?:<article[ >]|</pmc-articleset>))", raw, flags=re.S):
            h = re.search(r"<article-meta.*?</article-meta>", a, flags=re.S); m = re.search(r'pub-id-type="pmc(?:id|aid)?"[^>]*>(?:PMC)?(\d+)<', h.group(0) if h else a)
            if m and f"PMC{m.group(1)}" in todo[i:i + 8]:
                gzip.open(D / f"PMC{m.group(1)}.xml.gz", "wt", encoding="utf8").write(a)
        if i % 80 == 0:
            print(i, flush=True)
    have = {p for p in pm if (D / f"{p}.xml.gz").exists()}; print("XML on disk", len(have), "not returned", sorted(set(pm) - have)[:20]); A = X.TXT / "abstracts.json"; B = json.load(open(A)) if A.exists() else {}
    ids = sorted(x["pmid"] for x in R.values() if x.get("pmid") and x["pmid"] not in B and not (x.get("pmcid") in have and body(x["pmcid"]))); print(len(ids), "abstracts to fetch", flush=True)
    for i in range(0, len(ids), 100):
        for a in ET.fromstring(X.get(EF + "pubmed&id=" + ",".join(ids[i:i + 100]), timeout=60)).iter("PubmedArticle"):
            B[a.findtext("MedlineCitation/PMID")] = " ".join("".join(t.itertext()) for t in a.iter("AbstractText"))
    pp = sorted(x["id"] for x in R.values() if x["source"] == "PPR" and x["id"] not in B and not x.get("pmcid")); print(len(pp), "preprint abstracts to fetch", flush=True); json.dump(B, open(A, "w"), indent=0)
    for i in range(0, len(pp), 20):
        for x in X.epmc("(" + " OR ".join(f"EXT_ID:{k}" for k in pp[i:i + 20]) + ") AND SRC:PPR", 25, "core")["resultList"]["result"]:
            B[x["id"]] = x.get("abstractText", "")
        json.dump(B, open(A, "w"), indent=0); print("preprints", i, flush=True)
    json.dump(B, open(A, "w"), indent=0); fs = sorted(D.glob("*.gz"))
    with open(X.TXT / "PROVENANCE.txt", "w") as f:
        f.write(f"Texts read by v167_paper_screen, fetched {date.today()}; not redistributed.\nxml/: open-access articles, NCBI efetch db=pmc (https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=<PMCID digits>&retmode=xml), gzip\nabstracts.json: NCBI efetch db=pubmed, and Europe PMC for preprints\nsearch/: record lists of the Europe PMC REST search, one file per pair and search (query, date, hit count inside)\nsupp/: open supplementary files (if present), source in supp/SOURCES.tsv\nsha256:\n")
        f.writelines(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  xml/{p.name}\n" for p in fs)
    print("done", len(fs), "XML", round(sum(p.stat().st_size for p in fs) / 1e6), "MB", len(B), "abstracts")


def body(p):
    return b"<body" in gzip.open(D / f"{p}.xml.gz").read()


if __name__ == "__main__":
    main()
