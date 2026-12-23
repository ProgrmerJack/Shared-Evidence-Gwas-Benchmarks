"""v117_lib — labels and panels of the reciprocal evidence swap (analysis notes, Amendment 24). Importing this module scores nothing.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v117_swap/ (F33, F34, F35); amendments named in its code: Amendment 24, Amendment 25, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Imported by other steps; not run on its own.
  Former path: scripts/16_v117/v117_lib.py
End of reproduction notes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/2_evidence_sharing/v117_v118_swap")]
import v113_lib as T  # noqa: E402

OUT = REPO / "results/v117_swap"
MODS = {"pqtl": "pQtl", "eqtl": "eQtl", "sqtl": "sQtl"}
A_PROJECT = {"pqtl": "UKB_PPP_EUR", "eqtl": "GTEx", "sqtl": "GTEx"}


def both_platforms():
    """Ensembl genes measured by Olink (UKB-PPP study index) and by SomaScan (eQTL Catalogue panel of Sun 2018)."""
    import glob
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    o = ds.dataset(sorted(glob.glob(str(T.M.OT / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["geneId"], filter=pc.field("projectId") == "UKB_PPP_EUR").to_pandas()
    s = pd.read_csv(REPO / "Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz", sep="\t")
    return set(o.geneId.dropna()) & set(s.gene_id.dropna())


def calls(mod):
    """{source: {studyLocusId: set of called genes}} before the candidate filter (v102 rule: h4 >= 0.8, cis within 1 Mb; bulk studies only)."""
    q = pd.read_parquet(OUT / "qtl_calls.parquet"); q = q[q.ty == mod]
    a = q.proj == A_PROJECT[mod]
    return {"A": q[a].groupby("sl").gene.agg(set).to_dict(), "B": q[~a].groupby("sl").gene.agg(set).to_dict()}


def panel(u, mod, genes=None, v107_rule=False, contam=None):
    """Rows (ref A, ref B, ref R) for one universe. A row = one locus where the reference names exactly one candidate. genes: restrict QTL calls to this set
    (matched protein analysis). Stratum of an A or B row: 'own_only' (the other source calls no candidate), 'same' / 'different' (the other source calls
    exactly one candidate, equal or not), 'mixed' (the other source calls several)."""
    L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet"); C = calls(mod); rows = []
    L["cs2g_top"] = pd.read_parquet(REPO / f"results/v102/cs2g_picks_{u}.parquet").cs2g_top
    n = lambda x: len(x) if x is not None else 0  # noqa: E731
    for r in L.itertuples(index=True):
        cand = set(r.candidates)
        if v107_rule and not (n(r.nearest1) and n(r.nearest_body) and n(r.l2g_top) and n(r.cs2g_top)):
            continue
        g = {k: {x for x in C[k].get(r.studyLocusId, ()) if x in cand and (genes is None or x in genes)} for k in "AB"}
        for k, o in (("A", "B"), ("B", "A")):
            if len(g[k]) == 1:
                c = next(iter(g[k])); s = "own_only" if not g[o] else "mixed" if len(g[o]) > 1 else "same" if c in g[o] else "different"
                rows.append((u, r.Index, k, c, s, r.studyLocusId, str(r.chrom)))
        for src, col in (("burden", r.call_burden), ("crispri", r.call_crispri)):
            if n(col) == 1:
                rows.append((u, r.Index, "R", col[0], src, r.studyLocusId, str(r.chrom)))
    P = pd.DataFrame(rows, columns=["u", "i", "ref", "called", "stratum", "studyLocusId", "chrom"])
    if contam is not None:
        P = P[~P.called.isin(contam)].reset_index(drop=True)
    P["cands"] = [list(x) for x in L.candidates.iloc[P.i]]; P["body"] = [sorted(x) for x in L.nearest_body.iloc[P.i]]; P["tss"] = [sorted(x) for x in L.nearest1.iloc[P.i]]
    return P
