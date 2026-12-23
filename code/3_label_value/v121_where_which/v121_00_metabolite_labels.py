"""v121_00 — Amendment 28: metabolite labels. At a GWAS locus for the level of a metabolite, the labelled gene is the candidate gene whose
protein catalyses or transports a reaction with that metabolite (Rhea reactions, UniProt/Swiss-Prot human annotation, ChEBI names). The label
uses biochemistry only: no distance, no QTL, no variant effect, no GWAS. Loci and candidates are those of v112 (all SuSiE leads, 25.12).
Trait name -> metabolite: exact match of the normalised name with a ChEBI name or synonym (also with an added "L-"), mapped to the pH 7.3 form Rhea uses.
Metabolites with more than CAP human genes are dropped (chance labels). Ratios of two metabolites are dropped, except ratios to urinary creatinine.
Chance labels are estimated by giving each locus another locus' metabolite. No pick is compared with a label here.
Writes results/v121_where_which/{metabolite_loci.parquet,metabolite_meta.json}. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v121_where_which/ (F37, F38); amendments named in its code: Amendment 28.
  Inputs from earlier results (paths written in this file or its imports): v112.
  Raw inputs named in this file or its imports: Data/ot_25_12/target, Data/ot_25_12_study/study.parquet, Data/rhea_metabolite_labels.
  Run: .venv/bin/python code/3_label_value/v121_where_which/v121_00_metabolite_labels.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v121/v121_00_metabolite_labels.py
End of reproduction notes.
"""
import collections
import csv
import glob
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]; D = REPO / "Data/rhea_metabolite_labels"; OUT = REPO / "results/v121_where_which"; CAP = 50
csv.field_size_limit(10**9)


def norm(s):
    return re.sub(r"\s+", " ", s.lower().replace("β", "beta").replace("α", "alpha").replace("γ", "gamma").replace("Δ", "delta")).strip(" .,;")


def trait_name(t):
    s = norm(t); s = re.sub(r"\((ukb data field|x\d|hmdb|c\d+ mass)[^)]*\)", "", s)
    s = re.sub(r"\bin (chronic kidney disease|elite athletes|[a-z ]*individuals|[a-z ]*patients)\b.*$", "", s); s = re.sub(r"\bto (urinary )?creatinine ratio\b", "", s)
    if re.search(r" ratio\b|/| x \d|protein level|percentage|total |free ", s):
        return None
    s = re.sub(r"^(plasma|serum|urine|urinary|blood|cerebrospinal fluid|csf|circulating|fasting)\s+", "", s); s = re.sub(r"\b(metabolite )?(levels?|concentrations?|measurement)\b.*$", "", s)
    return norm(re.sub(r"\s*\*+$", "", s)) or None


def metabolite_genes():
    names = collections.defaultdict(set)
    for r in csv.DictReader(gzip.open(D / "chebi_names.tsv.gz", "rt"), delimiter="\t"):
        if r["language_code"] in ("en", "la", ""):
            names[norm(r["ascii_name"] or r["name"])].add(r["compound_id"])
    ph = {r["CHEBI"]: r["CHEBI_PH7_3"] for r in csv.DictReader(open(D / "chebi_pH7_3_mapping.tsv"), delimiter="\t")}
    acc = collections.defaultdict(set)
    for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/target/*.parquet"))):
        for r in pq.read_table(f, columns=["id", "biotype", "proteinIds"]).to_pylist():
            if r["biotype"] == "protein_coding":
                for p in r["proteinIds"] or []:
                    if p["source"] == "uniprot_swissprot":
                        acc[p["id"]].add(r["id"])
    rh = collections.defaultdict(set)
    for r in csv.DictReader(gzip.open(D / "uniprot_human_reviewed.tsv.gz", "rt"), delimiter="\t"):
        for x in re.findall(r"RHEA:(\d+)", r["Rhea ID"] or ""):
            rh[x] |= acc.get(r["Entry"], set())
    master = {}
    for r in csv.DictReader(open(D / "rhea-directions.tsv"), delimiter="\t"):
        for v in r.values():
            master[v] = r["RHEA_ID_MASTER"]
    m = collections.defaultdict(set)
    for x, g in rh.items():
        m[master.get(x, x)] |= g
    chem = collections.defaultdict(set)
    for r in csv.DictReader(open(D / "rhea_reactions.tsv"), delimiter="\t"):
        for c in re.findall(r"CHEBI:(\d+)", r["ChEBI identifier"] or ""):
            chem[c] |= m.get(r["Reaction identifier"].split(":")[1], set())
    return names, ph, chem


def main():
    names, ph, chem = metabolite_genes()
    st = pq.read_table(REPO / "Data/ot_25_12_study/study.parquet", columns=["studyId", "traitFromSource"]).to_pandas().dropna()
    L = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "studyId", "efo", "chromosome", "position", "variantId", "candidates"]).merge(st, on="studyId")
    L["metabolite"] = L.traitFromSource.map({t: trait_name(t) for t in L.traitFromSource.unique()}); L = L.dropna(subset=["metabolite"])
    g = {}
    for n in L.metabolite.unique():
        ids = names.get(n, set()) | names.get("l-" + n, set()); g[n] = set().union(*[chem.get(ph.get(i, i), set()) | chem.get(i, set()) for i in ids]) if ids else set()
    meta = {"trait_names_tried": len(g), "with_a_human_gene": sum(bool(v) for v in g.values()), "dropped_more_than_cap_genes": sorted(k for k, v in g.items() if len(v) > CAP)}
    use = {k: v for k, v in g.items() if 0 < len(v) <= CAP}; L = L[L.metabolite.isin(use)].reset_index(drop=True)
    L["call"] = [sorted(use[m] & set(c)) for m, c in zip(L.metabolite, L.candidates)]
    rng = np.random.default_rng(28); sh = []
    for _ in range(50):
        p = rng.permutation(len(L)); sh.append(np.mean([len(use[m] & set(c)) == 1 for m, c in zip(L.metabolite.to_numpy()[p], L.candidates)]))
    S = L[L.call.str.len() == 1].copy(); S["gene"] = S.call.str[0]
    S = S.sort_values(["metabolite", "gene", "studyLocusId"]).drop_duplicates("studyLocusId")
    meta.update(metabolite_loci=int(len(L)), metabolites=int(L.metabolite.nunique()), one_labelled_gene=int(len(S)), several=int((L.call.str.len() > 1).sum()), share_labelled=round(len(S) / len(L), 4), share_labelled_by_chance=round(float(np.mean(sh)), 4),
                labelled_genes=int(S.gene.nunique()), labelled_metabolites=int(S.metabolite.nunique()), genes_per_metabolite_median=float(np.median([len(v) for v in use.values()])))
    S[["studyLocusId", "studyId", "efo", "metabolite", "gene", "traitFromSource"]].to_parquet(OUT / "metabolite_loci.parquet", index=False)
    json.dump(meta, open(OUT / "metabolite_meta.json", "w"), indent=1); print(json.dumps({k: (v if not isinstance(v, list) else v[:40]) for k, v in meta.items()}, indent=1)); print(S.groupby("metabolite").size().sort_values(ascending=False).head(30).to_dict()); print(S.gene.value_counts().head(8).to_dict())


if __name__ == "__main__":
    sys.exit(main())
