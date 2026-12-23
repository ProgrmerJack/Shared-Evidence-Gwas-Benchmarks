"""v108_00 — counts before Amendment 15 (no outcome: no rater correctness is computed).
P0b: loci with single calls by >= 2 sources and picks by TSS, body, L2G, cS2G; pQTL + independent-label co-coverage.
P1a: matched M1 UKB primary rows by lead-position stratum (coding variant in credible set / lead inside a protein-coding gene
body / intergenic). P1b: ENCODE-rE2G CRISPR training (K562) and held-out sets: overlap with OT gold-standard genes, and
loci whose credible set has a variant inside a tested element with >= 1 Regulated (positive) candidate gene.
Writes results/v108/counts.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v108/ (F2, F6, F13); amendments named in its code: Amendment 15.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v108_00_counts.py  (logged runtime 3 min, logs/A21/v108_00.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v108_00_counts.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v102_03_B import load  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import OT, pds  # noqa: E402
from v107_01_matched import RATERS, build, contam_set  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v108"
S = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"]
INDEP = ["coding_ind", "burden", "crispri"]


def cs_vars(L):
    cs = pds(OT / "credible_set_25.12", ["studyLocusId", "locus"], pc.field("studyLocusId").isin(list(L.studyLocusId)))
    return {r.studyLocusId: [(x["variantId"].split("_")[0], int(x["variantId"].split("_")[1])) for x in r.locus
                             if x["variantId"].split("_")[1].isdigit()] if r.locus is not None else [] for r in cs.itertuples(index=False)}


def crispr_loci(L, V, D):
    D = D.assign(ch=D.chrom.str.replace("chr", "", regex=False))
    by = {c: g for c, g in D.groupby("ch")}
    n_any, n_pos, n_single = 0, 0, 0
    for sl, ch, cand in zip(L.studyLocusId, L.chrom.astype(str), L.candidates):
        g = by.get(ch)
        if g is None:
            continue
        pos = np.array([p for c, p in V.get(sl, []) if c == ch])
        if len(pos) == 0:
            continue
        s, e = g.chromStart.to_numpy(), g.chromEnd.to_numpy()
        hit = np.array([((pos > a) & (pos <= b)).any() for a, b in zip(s, e)])
        if not hit.any():
            continue
        n_any += 1
        posg = set(g[hit & g.Regulated.astype(str).str.upper().eq("TRUE")].measuredGeneEnsemblId) & set(cand)
        n_pos += int(len(posg) > 0); n_single += int(len(posg) == 1)
    return {"loci_with_tested_element": n_any, "loci_with_positive_candidate": n_pos, "loci_with_single_positive_candidate": n_single}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, contam = {}, contam_set()
    for u in ("UKB", "FinnGen"):
        L = build(u, RATERS)
        one = {s: (L[f"call_{s}"].str.len() == 1).to_numpy() for s in S}
        picks = np.all(np.column_stack([L[c].str.len().to_numpy() > 0 for c in RATERS.values()]), axis=1)
        nsrc = np.sum(np.column_stack(list(one.values())), axis=1)
        m2 = (nsrc >= 2) & picks
        res[u] = {"loci_ge2_sources_with_all_picks": int(m2.sum()),
                  "per_source_on_ge2": {s: int((m2 & one[s]).sum()) for s in S},
                  "pqtl_and_any_independent": int((m2 & one["pqtl_coloc"] & np.any(np.column_stack([one[s] for s in INDEP]), axis=1)).sum())}
    # P1a strata on M1 UKB primary rows
    L = build("UKB", RATERS)
    cov = pd.read_parquet(REPO / "results/v104/e2_covariates_UKB.parquet", columns=["locus", "coding_in_cs"])
    L = L.merge(cov, on="locus", how="left", validate="one_to_one")
    genes = genes_pc()
    byc = {c: (g.start.to_numpy(), g.end.to_numpy()) for c, g in genes.groupby("chrom")}
    inside = np.array([bool(((byc[c][0] <= p) & (p <= byc[c][1])).any()) if c in byc else False for c, p in zip(L.chrom.astype(str), L.pos)])
    stratum = np.where(L.coding_in_cs.to_numpy() == 1, "coding_in_cs", np.where(inside, "intragenic_noncoding", "intergenic"))
    picks = np.all(np.column_stack([L[c].str.len().to_numpy() > 0 for c in RATERS.values()]), axis=1)
    cnt = {}
    for s in ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri"]:
        called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]
        ok = picks & np.array([c is not None and c not in contam for c in called])
        for st in ("coding_in_cs", "intragenic_noncoding", "intergenic"):
            cnt.setdefault(st, 0); cnt[st] += int((ok & (stratum == st)).sum())
    res["P1a_M1_UKB_rows_by_stratum"] = cnt
    # P1b
    gsg, _ = __import__("v102_04_A").contaminated_genes()
    out = {}
    V = {u: cs_vars(load(u)) for u in ("UKB", "FinnGen")}
    for nm, f in (("training_K562", "EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz"),
                  ("heldout_5_cell_types", "EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz")):
        D = pd.read_csv(REPO / "Data/encode_re2g_crispr" / f, sep="\t", low_memory=False)
        pos = D[D.Regulated.astype(str).str.upper().eq("TRUE")]
        e = {"pairs": int(len(D)), "positives": int(len(pos)), "positive_genes": int(pos.measuredGeneEnsemblId.nunique()),
             "positive_genes_in_OT_gold_standard_or_ClinGen": int(pd.Series(pos.measuredGeneEnsemblId.unique()).isin(gsg).sum()),
             "positive_genes_in_L2G_exclusion_set": int(pd.Series(pos.measuredGeneEnsemblId.unique()).isin(contam).sum())}
        for u in ("UKB", "FinnGen"):
            e[u] = crispr_loci(build(u, RATERS), V[u], D)
        out[nm] = e
    res["P1b"] = out
    json.dump(res, open(OUT / "counts.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
