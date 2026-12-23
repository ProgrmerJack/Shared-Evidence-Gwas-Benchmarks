"""v104_00 — novelty sweep for E1 (Amendment 8): has genetic-support relative success been corrected for causal-gene
misassignment with an external accuracy estimate? Europe PMC (includes PubMed, bioRxiv, medRxiv, Research Square) and
arXiv, first publication 2023-12-01..2026-12-12. Saves every query, hit count and the hit list (title, DOI, year, abstract)
to results/v104/novelty/. Screening of titles/abstracts is done by reading the saved lists.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v104/ (F19, F20); amendments named in its code: Amendment 8, Amendment 5.
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v104_00_novelty.py  (logged runtime 7 min, logs/v100/v104_00_novelty.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v104_00_novelty.py
End of reproduction notes.
"""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "results/v104/novelty"
DATE = "FIRST_PDATE:[2023-12-01 TO 2026-12-12]"
Q = {
 "E1": '("genetic support" OR "genetic evidence" OR "genetically supported") AND ("drug development" OR "clinical success" OR "drug approval" OR "relative success") AND ("locus-to-gene" OR "L2G" OR "gene mapping" OR "causal gene" OR "effector gene" OR "nearest gene" OR misassign* OR "variant-to-gene")',
 "E2": '("relative success" OR "probability of success") AND ("genetic support" OR "genetic evidence") AND (GWAS OR "genome-wide association")',
 "E3": '("Minikel" OR "Nelson 2015" OR "King 2019") AND ("genetic support" OR "genetic evidence") AND (drug OR target)',
 "E4": '("genetic support" OR "genetic evidence") AND (drug OR target) AND (misclassification OR "measurement error" OR attenuat* OR "gene assignment" OR "mapping accuracy" OR "false positive gene")',
}
ARXIV = 'all:"genetic support" AND all:drug'


def epmc(q):
    out, cursor = [], "*"
    while True:
        u = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": f"({q}) AND {DATE}", "format": "json", "resultType": "core", "pageSize": 1000, "cursorMark": cursor})
        for i in range(5):
            try:
                r = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "v104-novelty/1.0"}), timeout=180).read())
                break
            except Exception:
                time.sleep(5)
        res = r["resultList"]["result"]
        out += [{"id": x.get("id"), "source": x.get("source"), "doi": x.get("doi"), "year": x.get("pubYear"), "title": x.get("title"),
                 "journal": (x.get("journalInfo") or {}).get("journal", {}).get("title") or x.get("bookOrReportDetails", {}).get("publisher"),
                 "abstract": x.get("abstractText", "")} for x in res]
        nxt = r.get("nextCursorMark")
        if not res or nxt == cursor or len(out) >= int(r["hitCount"]):
            return int(r["hitCount"]), out
        cursor = nxt


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = {"run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "date_filter": DATE, "queries": {}}
    for k, q in Q.items():
        n, hits = epmc(q)
        json.dump(hits, open(OUT / f"{k}.json", "w"), indent=1)
        log["queries"][k] = {"query": q, "hit_count": n}
        print(k, n)
    u = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"search_query": ARXIV, "max_results": 200})
    x = urllib.request.urlopen(u, timeout=120).read().decode()
    (OUT / "arxiv.xml").write_text(x)
    log["queries"]["arxiv"] = {"query": ARXIV, "hit_count": x.count("<entry>")}
    print("arxiv", x.count("<entry>"))
    json.dump(log, open(OUT / "search_log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
