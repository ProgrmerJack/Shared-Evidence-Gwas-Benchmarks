"""v103_00b — bibliography for manuscript/ng_v2 built from Europe PMC metadata (no reference typed from memory).
Each entry: key, Europe PMC query (DOI / ID), how much of the source was read for this manuscript. Web/data sources are
listed with URL and access date. Writes manuscript/ng_v2/refs.tex and results/v103_ms/references.tsv

Reproduction (see reproduce/manifest.yaml):
  Result: results/v103_ms/ (no finding cites this folder directly).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v103_00b_refs.py  (logged runtime 108 s, logs/v100/v103_00b_refs.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v103_00b_refs.py
End of reproduction notes.
"""
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ACC = "2026-12-11"
PAPERS = [
    ("zhu2016", 'DOI:"10.1038/ng.3538"', "abstract"),
    ("mountjoy2021", 'DOI:"10.1038/s41588-021-00945-5"', "full text"),
    ("weeks2023", 'DOI:"10.1038/s41588-023-01443-6"', "full text"),
    ("stacey2019", "EXT_ID:30239796 AND SRC:MED", "full text"),
    ("nasser2021", 'DOI:"10.1038/s41586-021-03446-x"', "full text"),
    ("gazal2022", 'DOI:"10.1038/s41588-022-01087-y"', "full text"),
    ("schipper2025", 'DOI:"10.1038/s41588-025-02084-7"', "abstract, figure legends, released code"),
    ("schipper2026", 'DOI:"10.1371/journal.pgen.1012079"', "full text"),
    ("gschwind2026", 'DOI:"10.1038/s41586-026-10781-4"', "full text"),
    ("forgetta2022", 'DOI:"10.1007/s00439-022-02434-z"', "preprint full text (Research Square)"),
    ("kolosov2021", 'DOI:"10.1038/s41431-021-00930-w"', "full text"),
    ("nicholls2023", 'DOI:"10.21203/rs.3.rs-2402775/v1"', "preprint full text (Research Square)"),
    ("tan2026", 'DOI:"10.64898/2026.07.08.737338"', "abstract"),
    ("liang2023", 'DOI:"10.1007/s00439-023-02548-y"', "abstract"),
    ("wang2024", 'DOI:"10.1038/s42003-024-06482-1"', "abstract"),
    ("ji2025", 'DOI:"10.1101/2025.09.23.25336370"', "abstract"),
    ("kohleick2026", 'DOI:"10.64898/2026.11.17.766419"', "abstract and code README"),
]
WEB = [
    ("otgentropy", "Open Targets. Locus-to-gene (L2G), gentropy documentation.", "https://platform-docs.opentargets.org/gentropy/locus-to-gene-l2g"),
    ("otburden", "Open Targets. How the Open Targets Platform integrates gene burden analyses (blog, 6 March 2023).", "https://blog.opentargets.org/how-open-targets-integrates-gene-burden/"),
    ("otrelease", "Open Targets Platform release 25.12, output datasets.", "https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/25.12/output/"),
    ("clingen", "ClinGen. Gene-disease validity curations.", "https://search.clinicalgenome.org/kb/gene-validity/download"),
    ("ngcontent", "Nature Genetics. Content types.", "https://www.nature.com/ng/content"),
    ("npai", "Nature Portfolio. Artificial Intelligence (AI) editorial policy.", "https://www.nature.com/nature-portfolio/editorial-policies/ai"),
]


def epmc(q):
    u = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode({"query": q, "format": "json", "resultType": "core"})
    for i in range(6):
        try:
            return json.loads(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "v103-refs/1.0"}), timeout=180).read())["resultList"]["result"][0]
        except Exception:
            time.sleep(5)
    raise RuntimeError(q)


def tex(s):
    return (s or "").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")


def cited_order():
    """keys in order of first citation in main.tex (Nature numbering); uncited sources are not listed."""
    import re
    t = (REPO / "manuscript/ng_v2/main.tex").read_text().split("\\begin{document}", 1)[1]
    out = []
    for c in re.findall(r"\\cite\{([^}]*)\}", t):
        for k in c.split(","):
            if k.strip() not in out:
                out.append(k.strip())
    return out


def main():
    order = cited_order()
    rows, items = [], []
    for key, q, read in PAPERS:
        r = epmc(q)
        ji = r.get("journalInfo") or {}
        journal = (ji.get("journal") or {}).get("isoabbreviation") or (ji.get("journal") or {}).get("title") or (r.get("bookOrReportDetails") or {}).get("publisher", "preprint")
        authors = []
        for a in (r.get("authorString") or "").rstrip(".").split(","):
            if a.strip() and a.strip() not in authors:  # Europe PMC repeats some names (e.g. ProGeM lists "Stacey D" twice)
                authors.append(a.strip())
        au = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else ".")
        vol = ji.get("volume", ""); pages = r.get("pageInfo", ""); year = r.get("pubYear", "")
        title = r.get("title", "").rstrip(".")
        doi = r.get("doi", "")
        items.append(f"\\bibitem{{{key}}} {tex(au)} {tex(title)}. \\textit{{{tex(journal)}}} " + (f"\\textbf{{{vol}}}, " if vol else "") +
                     (f"{pages} " if pages else "") + f"({year}). doi:{tex(doi)}.")
        rows.append({"key": key, "source": r.get("source"), "id": r.get("id"), "doi": doi, "title": title, "authors": r.get("authorString"),
                     "year": year, "read_for_this_manuscript": read, "access_date": ACC})
    for key, text, url in WEB:
        items.append(f"\\bibitem{{{key}}} {tex(text)} \\url{{{url}}} (accessed {ACC}).")
        rows.append({"key": key, "url": url, "read_for_this_manuscript": "web page", "access_date": ACC})
    keyed = {re.search(r"\\bibitem\{([^}]*)\}", it).group(1): it for it in items}
    missing = [k for k in order if k not in keyed]
    if missing:
        raise SystemExit(f"cited but not in source list: {missing}")
    items = [keyed[k] for k in order]
    (REPO / "manuscript/ng_v2/refs.tex").write_text("% generated by code/1_core/v100_v104_corrected_pipeline/v103_00b_refs.py\n\\begin{thebibliography}{99}\n\\small\n"
                                                     + "\n".join(items) + "\n\\end{thebibliography}\n")
    import pandas as pd
    pd.DataFrame(rows).to_csv(REPO / "results/v103_ms/references.tsv", sep="\t", index=False)
    print(len(items), "references")


if __name__ == "__main__":
    main()
