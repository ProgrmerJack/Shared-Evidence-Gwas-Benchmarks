"""v104_05 — E2 covariates for every UKB locus (Amendment 8; none derived from labels, no outcome computed):
dist_bin (lead to nearest TSS <=5, 5-25, 25-100, 100-250, >250 kb); ncand_bin (tertiles of n_candidates); loeuf_bin
(gnomAD v2.1.1 oe_lof_upper of the nearest TSS gene via Ensembl id, ties: minimum; <0.35 / >=0.35 / missing); tau_bin
(GTEx v8 median TPM of the nearest gene: 'low' if max < 1 TPM, else tau on log2(TPM+1), tertiles among expressed nearest
genes, 'missing' if absent; ties: minimum tau); coding_in_cs (any credible-set variant, any PIP, with an Amendment 5
coding consequence, OT 25.12 variant index); trait_class (as B). Writes results/v104/e2_covariates_UKB.parquet.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v104/ (F19, F20); amendments named in its code: Amendment 8, Amendment 5.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/gnomad_v2_1_1_constraint/gnomad_constraint.tsv.gz, Data/gtex_v8_median_tpm/gene_median_tpm.gct.gz, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v104_05_e2_covariates.py  (logged runtime 13 min, logs/v100/v104_05_e2_covariates.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v104_05_e2_covariates.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v102_lib as V  # noqa: E402
import v104_lib as E  # noqa: E402
from v101_01_coverage import OT, coding_variant_genes, pds  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v104"


def main():
    L = pd.read_parquet(REPO / "results/v102/loci_UKB.parquet", columns=["studyLocusId", "locus", "d_nearest_tss", "n_candidates",
                                                                          "nearest1", "trait_class"])
    L["nearest1"] = L.nearest1.apply(list)
    cov = pd.DataFrame({"studyLocusId": L.studyLocusId, "locus": L.locus})
    cov["dist_bin"] = pd.cut(L.d_nearest_tss, [-1, 5_000, 25_000, 100_000, 250_000, 10**9],
                             labels=["<=5kb", "5-25kb", "25-100kb", "100-250kb", ">250kb"]).astype(str)
    q = L.n_candidates.quantile([1 / 3, 2 / 3]).to_list()
    cov["ncand_bin"] = pd.cut(L.n_candidates, [-1, q[0], q[1], 10**6], labels=["T1_few", "T2", "T3_many"]).astype(str)
    g = pd.read_csv(REPO / "Data/gnomad_v2_1_1_constraint/gnomad_constraint.tsv.gz", sep="\t", usecols=["gene_id", "oe_lof_upper"])
    loeuf = g.dropna().groupby("gene_id").oe_lof_upper.min().to_dict()
    lv = L.nearest1.apply(lambda gs: min([loeuf[x] for x in gs if x in loeuf], default=np.nan))
    cov["loeuf"] = lv
    cov["loeuf_bin"] = np.where(lv.isna(), "missing", np.where(lv < 0.35, "<0.35", ">=0.35"))
    t = pd.read_csv(REPO / "Data/gtex_v8_median_tpm/gene_median_tpm.gct.gz", sep="\t", skiprows=2)
    t["gene"] = t.Name.str.split(".").str[0]
    M = t.drop(columns=["Name", "Description"]).groupby("gene").max()
    tau = {gname: E.tau(row) for gname, row in zip(M.index, M.to_numpy(float))}
    tv = L.nearest1.apply(lambda gs: (min([tau[x] for x in gs if x in tau and np.isfinite(tau[x])], default=np.nan)
                                      if any(x in tau and np.isfinite(tau[x]) for x in gs)
                                      else ("low" if any(x in tau for x in gs) else "missing")))
    num = pd.to_numeric(tv, errors="coerce")
    tq = num.quantile([1 / 3, 2 / 3]).to_list()
    cov["tau"] = num
    cov["tau_bin"] = np.where(tv.astype(str) == "low", "low", np.where(tv.astype(str) == "missing", "missing",
                              pd.cut(num, [-1, tq[0], tq[1], 2], labels=["T1_broad", "T2", "T3_specific"]).astype(str)))
    cs = pds(OT / "credible_set_25.12", ["studyLocusId", "locus"], pc.field("studyLocusId").isin(list(L.studyLocusId)))
    vars_ = {r.studyLocusId: [x["variantId"] for x in r.locus] if r.locus is not None else [] for r in cs.itertuples(index=False)}
    allv = set().union(*vars_.values())
    coding = coding_variant_genes(allv)
    cov["coding_in_cs"] = L.studyLocusId.map(lambda s: int(any(v in coding for v in vars_.get(s, [])))).astype(int)
    cov["trait_class"] = V.trait_classes(L).to_numpy()
    cov.to_parquet(OUT / "e2_covariates_UKB.parquet", index=False)
    meta = {c: cov[c].value_counts().to_dict() for c in ("dist_bin", "ncand_bin", "loeuf_bin", "tau_bin", "coding_in_cs", "trait_class")}
    meta["ncand_tertile_edges"] = q; meta["tau_tertile_edges"] = tq; meta["n_cs_variants"] = len(allv)
    json.dump(meta, open(OUT / "e2_covariates_meta.json", "w"), indent=1, default=str)
    print(json.dumps(meta, indent=1, default=str))


if __name__ == "__main__":
    main()
