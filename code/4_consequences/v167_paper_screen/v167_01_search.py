"""v167_01 — how often, and in which papers, is the gene named by a wrong GTEx eQTL call (the CALLED gene) put forward for a disease or trait at a plasma-protein signal of another gene (the ENCODING gene)?
A systematic screen of the literature. This file holds the PROTOCOL (below, and written to results/v167_paper_screen/protocol.json), fixed on 2026-12-19 before any paper was read. Search hit counts of 30 pairs had been seen.

PAIRS. Every (called, encoding) pair of the error map (v158, 1,204 calls, 851 pairs). Eligible: (a) the encoding gene has independent disease evidence: a row that passes v158_lib.evidence() (Open Targets 26.12: ClinGen, Orphanet,
Gene2Phenotype, Genomics England, gene burden, UniProt variants; score and ClinGen rules of v158) or is the target of a drug at clinical phase 4 (ChEMBL evidence of Open Targets 25.06); and (b) an Open Targets 25.12 GWAS credible
set holds the protein lead (tier 'lead') or only another variant of the protein credible set (tier 'weaker'). 'Trait-matched' pair: an evidence disease of the encoding gene is a trait of such a GWAS set, or both share a therapeutic
area that is not generic (v158 rule). RANK: tier lead before weaker; trait-matched first; number of evidence sources (0-7); number of GWAS sets; symbol.
SEARCH (Europe PMC, default relevance order). S1: called gene and an eQTL-type term in title or abstract. S2: open-access text with the called gene in results, discussion, tables or figures, an eQTL-type term, and the encoding gene
or a genome-wide association term (any trait). S3: open-access text with an eQTL-type term and the protein lead or a proxy (r2 >= 0.8, 1000 Genomes EUR; at most 40 by r2), WITHOUT any gene name: the denominator for which
gene is named at the signal. The called gene is searched under its symbol and its former HGNC symbols that hold a digit. Reviews are not screened. Kept: first 50 (S1) or 40 (S2, S3) records of trait-matched pairs, first 15 of the others.
Steps: 01 pairs, proxies, search; 02 texts; 03 level 1 (automated); 04 join of the readings, linkage, tables. Rules of levels 1 and 2 and of the tiers: PROTOCOL.
Writes results/v167_paper_screen/{protocol.json,pairs.tsv,queries.tsv,proxies.tsv} and Data/case_texts_screen/search/ (record lists). Run with python -P; network: www.ebi.ac.uk.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v167_lib as X  # noqa: E402

PROTOCOL = {
    "fixed on": "2026-12-19, before any paper was read; the reading caps were set after the number of texts passing level 1 was known and before any passage was read",
    "question": "How often, and in which papers, is the called gene put forward as effector, causal, risk or drug-target gene for a disease or trait on eQTL-type evidence at the same signal, where independent evidence supports the encoding gene for that disease or trait?",
    "pairs": __doc__.split("PAIRS. ")[1].split("SEARCH (")[0].replace("\n", " ").strip(),
    "search": __doc__.split("SEARCH (")[1].split("Steps:")[0].replace("\n", " ").strip(),
    "eQTL-type terms": X.EQTL,
    "text levels": "full text (open-access XML from PMC), else abstract; a paper counts as 'read' at the level of what was read: 'passage' = title, abstract extract and the passages extracted by level 1 from the full text; 'full text' only if the results and discussion were read; 'abstract' = title and abstract only",
    "level 1 (automated)": "S1/S2: the called gene (case-sensitive, whole word) in one passage (paragraph, title, abstract, caption, or table row with its caption and header) with an eQTL-type term and a trait word. S3: the lead or a proxy with r2 >= 0.8 in a passage. Reference lists are removed",
    "reading caps": X.CAPS,
    "level 2 (read by hand)": {
        "put_forward": "yes if the paper itself presents the called gene as candidate, effector, causal, risk or drug-target gene for a disease or trait on eQTL-type evidence. Background mentions, reporting of other work, marker or pathway lists, differential expression alone and eQTL look-ups without a claim count as no",
        "strength": "headline (title, abstract or conclusion), text (named in results or discussion), list (only a row in a table or a name in a list of significant genes)",
        "encoding_mention": "preferred, alternative (named as a candidate too), mentioned (other context), none",
        "quote": "exact words, at most 30",
        "variant": "lead, instrument or index variant given by the paper for the gene or locus; never inferred"},
    "same signal": "r2 with a protein lead of the pair in 1000 Genomes EUR: >= 0.8 same; 0.2 to 0.8 partial (not a case); < 0.2 other; no variant or no reference match = not assessable. Leads of the ARIC African-American study are not used. A variant given only by position is matched by position in the build the paper states",
    "tiers": {"A": "same signal, called gene put forward, encoding gene has independent evidence for the trait or a directly related one, no independent evidence found for the called gene",
              "B": "as A, but the called gene also has independent evidence, or the evidence for the encoding gene is for a less directly related trait", "C": "the rest of the same-signal papers that put the called gene forward"},
    "denominator": "same-signal papers found by S3 (no gene in the query) that name a gene for a disease or trait at the signal: share that name the called gene, the encoding gene, both, or another gene only. Papers whose trait is the level of the encoded protein itself are counted apart",
    "second reading": "every tier A and B case is read again from the source text; the number of changed verdicts is reported"}


def fetch(r, s, q, n):
    f = X.TXT / "search" / f"{r['pair'].replace('/', '_')}_{s}.json"
    if not f.exists():
        J = X.epmc(q, n); json.dump({"query": q, "date": date.today().isoformat(), "hitCount": J["hitCount"], "records": J["resultList"]["result"]}, open(f, "w")); print(f.stem, J["hitCount"], flush=True)
    return f


def main():
    json.dump(PROTOCOL, open(X.OUT / "protocol.json", "w"), indent=1); P = X.pairs(); P.to_csv(X.OUT / "pairs.tsv", sep="\t", index=False); print(P.groupby(["tier", "trait_matched"]).size())
    px = X.proxies(P); px.to_csv(X.OUT / "proxies.tsv", sep="\t", index=False); print("proxies", len(px), "pairs with proxies", px.pair.nunique()); rows = []
    with ThreadPoolExecutor(3) as T:
        list(T.map(lambda r: [fetch(r, *q) for q in X.queries(r, px[px.pair == r["pair"]])], P.to_dict("records")))
    for r in P.to_dict("records"):
        for s, q, n in X.queries(r, px[px.pair == r["pair"]]):
            J = json.load(open(fetch(r, s, q, n))); rows.append({"pair": r["pair"], "rank": r["rank"], "search": s, "date": J["date"], "hits": J["hitCount"], "kept": len(J["records"]), "record ids": ";".join(f"{x['source']}:{x['id']}" for x in J["records"]), "query": J["query"]})
        print(r["rank"], r["pair"], [(x["search"], x["hits"]) for x in rows if x["pair"] == r["pair"]], flush=True)
    X.pd.DataFrame(rows).to_csv(X.OUT / "queries.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
