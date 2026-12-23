"""v100_20 — B3 literature search exactly as registered in analysis notes, Amendment 3.
Runs the Europe PMC queries E1-E4, the arXiv query, and Europe PMC references/citations of the seed papers; saves every
hit (id, DOI, title, year, source, abstract when returned) to results/v100_corrected/b3/search_log/*.jsonl with a run log.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_corrected/ (F17); amendments named in its code: Amendment 1, Amendment 3, Amendment 18, Amendment 4.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_20_b3_search.py  (logged runtime 7 min, logs/v100/v100_20_b3_search.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v100_20_b3_search.py
End of reproduction notes.
"""
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402

LOG = D.OUT / "b3" / "search_log"
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
DATE = "FIRST_PDATE:[2019-01-01 TO 2026-12-11]"
Q = {
    "E1": '("locus-to-gene" OR "locus to gene" OR "L2G") AND (GWAS) AND ("machine learning" OR "gradient boosting" OR XGBoost OR supervised OR classifier)',
    "E2": '("causal gene" OR "effector gene" OR "target gene") AND (GWAS) AND (prioritization OR prioritisation) AND ("gold standard" OR benchmark) AND ("machine learning" OR XGBoost OR "random forest" OR "logistic regression" OR supervised)',
    "E3": '("gene prioritization" OR "gene prioritisation") AND (GWAS) AND ("cross-validation" OR "held-out" OR "leave-one-chromosome-out" OR "leave-one-trait-out")',
    "E4": '("variant-to-gene" OR "SNP-to-gene" OR "V2G" OR "S2G") AND (GWAS) AND ("gold standard" OR benchmark) AND (model OR learning)',
}
UA = {"User-Agent": "v100-census/1.0 (research script)"}


def get(url, tries=6):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                return r.read()
        except Exception as e:  # network hiccups: retry with backoff, then fail loudly
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


def rec(r):
    return {"id": r.get("id"), "source": r.get("source"), "doi": r.get("doi"), "pmid": r.get("pmid"), "title": r.get("title"),
            "year": r.get("pubYear"), "first_pdate": r.get("firstPublicationDate"), "journal": r.get("journalTitle") or r.get("bookOrReportDetails", {}).get("publisher"),
            "pubtype": r.get("pubType"), "authors": r.get("authorString"), "abstract": r.get("abstractText")}


def epmc_search(q):
    out, cursor = [], "*"
    while True:
        url = f"{EPMC}/search?" + urllib.parse.urlencode({"query": f"({q}) AND {DATE}", "format": "json", "pageSize": 1000,
                                                         "resultType": "core", "cursorMark": cursor})
        d = json.loads(get(url))
        out += [rec(r) for r in d.get("resultList", {}).get("result", [])]
        nxt = d.get("nextCursorMark")
        if not nxt or nxt == cursor or len(out) >= d.get("hitCount", 0):
            return out, d.get("hitCount", 0)
        cursor = nxt


def epmc_links(src, ident, kind):
    out, page = [], 1
    while True:
        d = json.loads(get(f"{EPMC}/{src}/{ident}/{kind}?" + urllib.parse.urlencode({"format": "json", "pageSize": 1000, "page": page})))
        key = "referenceList" if kind == "references" else "citationList"
        items = (d.get(key) or {}).get("reference" if kind == "references" else "citation", [])
        out += [{"id": x.get("id"), "source": x.get("source"), "doi": x.get("doi"), "title": x.get("title"), "year": x.get("pubYear"),
                 "authors": x.get("authorString")} for x in items]
        if len(out) >= d.get("hitCount", 0) or not items:
            return out, d.get("hitCount", 0)
        page += 1


def arxiv():
    q = "all:GWAS AND all:gene AND all:prioritization AND (all:learning OR all:supervised)"
    x = get("http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": q, "max_results": 500}))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(x).findall("a:entry", ns):
        pub = e.findtext("a:published", default="", namespaces=ns)
        if "2019" <= pub[:4] <= "2026":
            out.append({"id": e.findtext("a:id", namespaces=ns), "title": " ".join(e.findtext("a:title", namespaces=ns).split()),
                        "year": pub[:4], "abstract": " ".join(e.findtext("a:summary", default="", namespaces=ns).split())})
    return out


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    seeds = json.load(open(LOG.parent / "seeds.json"))
    run = {"run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "queries": {}, "seeds": {}}
    for k, q in Q.items():
        hits, n = epmc_search(q)
        with open(LOG / f"{k}.jsonl", "w") as fh:
            for h in hits:
                fh.write(json.dumps(h) + "\n")
        run["queries"][k] = {"query": q, "date_filter": DATE, "hitCount": n, "retrieved": len(hits)}
        print(k, n, len(hits), flush=True)
    ax = arxiv()
    with open(LOG / "arxiv.jsonl", "w") as fh:
        for h in ax:
            fh.write(json.dumps(h) + "\n")
    run["queries"]["arXiv"] = {"retrieved_2019_2026": len(ax)}
    for name, s in seeds.items():
        run["seeds"][name] = {"source": s["source"], "id": s["id"]}
        for kind in ("references", "citations"):
            items, n = epmc_links(s["source"], s["id"], kind)
            with open(LOG / f"seed_{name}_{kind}.jsonl", "w") as fh:
                for h in items:
                    fh.write(json.dumps(h) + "\n")
            run["seeds"][name][kind] = n
            print(name, kind, n, flush=True)
    json.dump(run, open(LOG / "run.json", "w"), indent=1)


if __name__ == "__main__":
    main()
