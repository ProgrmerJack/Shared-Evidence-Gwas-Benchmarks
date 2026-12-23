"""v103_00 — deposit the published nearest-gene accuracy figures used in the manuscript (Fig. 1c), each with the verbatim
quote it is read from, the URL opened and the access date. The numeric value is parsed from the quote by regex (not
typed separately); where the fetched text is cached in the run scratch directory the quote is checked to occur in it.
Writes results/v103_ms/literature_values.tsv

Reproduction (see reproduce/manifest.yaml):
  Result: results/v103_ms/ (no finding cites this folder directly).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v103_00_literature.py  (logged runtime 1 s, logs/v100/v103_00_literature.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v103_00_literature.py
End of reproduction notes.
"""
import html
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
CACHE = REPO / "results/v103_ms/source_cache"  # texts as fetched 2026-12-11 (SHA256SUMS there)
ACC = "2026-12-11"
ROWS = [
    dict(key="Weeks2023", source="Weeks et al. 2023 Nat Genet (PoPS), 1,348 non-coding credible sets with an independent fine-mapped coding gene",
         url="https://pmc.ncbi.nlm.nih.gov/articles/PMC10836580/", cache="pops_pmc.html",
         quote="Distance had the next highest precision, 46%, and the highest recall, 48%.", regex=r"precision, (\d+)%", kind="percent"),
    dict(key="Mountjoy2021", source="Mountjoy et al. 2021 Nat Genet (L2G), 445 Open Targets gold-standard loci",
         url="https://europepmc.org/article/PMC/PMC7611956", cache="PMC7611956.xml",
         quote="The naive nearest gene classifier identified more true positives at the same threshold (268 out of 445) but at the cost of identifying 2.4 times more false positives (207)",
         regex=r"\((\d+) out of \d+\).*?\((\d+)\)", kind="tp_fp_precision"),
    dict(key="Stacey2019", source="Stacey et al. 2019 Nucleic Acids Res (ProGeM), 227 metabolite QTLs with reference causal genes",
         url="https://europepmc.org/article/PMC/PMC6326795", cache="PMC6326795.xml",
         quote="the concurrent gene set achieved higher sensitivity, having identified 187 (82%) relative to 157 (69%) true positive causal genes out of 227.",
         regex=r"157 \((\d+)%\)", kind="percent"),
    dict(key="Nasser2021", source="Nasser et al. 2021 Nature (ABC), 37 IBD credible sets with one known gene",
         url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=9153265", cache="nasser_efetch.xml",
         quote="Connecting the lead variant to the closest gene correctly identified the known IBD gene for 30 of 37 credible sets (81% precision",
         regex=r"\((\d+)% precision", kind="percent"),
    dict(key="Nasser2021TSS", source="Nasser et al. 2021 Nature (ABC), 37 IBD credible sets with one known gene; closest TSS",
         url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=9153265", cache="nasser_efetch.xml",
         quote="A similar approach, “closest transcription start site (TSS)”, identified the known IBD gene in 27 of 37 cases (73% precision",
         regex=r"\((\d+)% precision", kind="percent"),
    dict(key="Zhu2016", source="Zhu et al. 2016 Nat Genet (SMR), 126 SMR-prioritised genes in 5 traits (method picks, not validated causal genes)",
         url="https://europepmc.org/article/MED/27019110 (abstract)", cache="",
         quote="we prioritize 126 genes (for example, TRAF1 and ANKRD55 for rheumatoid arthritis and SNX19 and NMRAL1 for schizophrenia), of which 25 genes are new candidates; 77 genes are not the nearest annotated gene to the top associated GWAS SNP.",
         regex=r"prioritize (\d+) genes.*?(\d+) genes are not the nearest", kind="nearest_share_from_not_nearest"),
]


def norm(t):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))


def main():
    out = []
    for r in ROWS:
        m = re.search(r["regex"], r["quote"])
        if not m:
            raise ValueError(f"{r['key']}: value not parsed from quote")
        if r["kind"] == "percent":
            val = int(m.group(1)) / 100
        elif r["kind"] == "tp_fp_precision":
            tp, fp = int(m.group(1)), int(m.group(2)); val = tp / (tp + fp)
        else:
            n, notn = int(m.group(1)), int(m.group(2)); val = (n - notn) / n
        chk = "no cache (abstract read)"
        if r["cache"]:
            p = CACHE / r["cache"]
            chk = ("verified" if norm(r["quote"]) in norm(p.read_text(errors="ignore")) else "NOT FOUND") if p.exists() else "cache absent"
        out.append({"key": r["key"], "source": r["source"], "nearest_gene_rate": round(val, 4), "how": r["kind"], "quote": r["quote"],
                    "url": r["url"], "access_date": ACC, "quote_check": chk})
    d = REPO / "results/v103_ms"; d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(d / "literature_values.tsv", sep="\t", index=False)
    print(pd.DataFrame(out)[["key", "nearest_gene_rate", "quote_check"]])


if __name__ == "__main__":
    main()
