"""v100_06 — A6: benchmark descriptions computed from data and code (not typed). Writes
results/v100_corrected/a6_benchmark_descriptions.json. Every value below is computed from the inputs
the corrected analyses read (v100_data loaders) or from the deposited CRISPR truth table.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_corrected/ (F17); amendments named in its code: Amendment 1, Amendment 3, Amendment 18, Amendment 4.
  Result: results/v100_crispri_fix/ (F12, F15, F16, F18, F23, F26, F27); amendments named in its code: Amendment 18.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_06_benchmark_descriptions.py  (logged runtime 1 s, logs/A18/v100_06_benchmark_descriptions.log)
  Run: V100_CRISPRI_FIX=1 .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_06_benchmark_descriptions.py  (logged runtime 1 s, logs/A18/v100_06_benchmark_descriptions.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v100_06_benchmark_descriptions.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402

CRISPR = D.FG_DIR / "benchmark/tables/crispr_ground_truth_k562.tsv"


def finngen():
    s = pd.read_csv(D.FG_SCORED, sep="\t")
    f, meta = D.load_finngen()
    out = {"inputs_sha256": meta["inputs"]}
    tr = f.groupby(["trait_code", "trait_name"]).locus.nunique().reset_index()
    out["traits"] = [{"code": str(r.trait_code), "name": r.trait_name, "n_loci": int(r.locus)} for r in tr.itertuples()]
    out["n_traits"] = int(len(tr)); out["n_loci"] = int(f.locus.nunique())
    out["n_candidate_rows_labelled"] = int(len(f))
    allpos = s[s.locus_id.isin(set(f.locus))]
    unl = allpos[~allpos.label.isin(["positive", "negative"])]
    out["top1_candidate_set"] = {"definition": "CRISPR-labelled (positive or negative) candidates only",
                                 "unlabelled_rows_excluded_at_eval_loci": int(len(unl)),
                                 "unlabelled_genes_excluded_at_eval_loci": int(unl.gene_name.nunique())}
    g = f.groupby("gene").y.agg(["min", "max"])
    out["labels"] = {"n_positive_rows": int(f.y.sum()), "n_positive_genes": int((g["max"] == 1).sum()),
                     "genes_changing_label_across_loci": int(((g["min"] == 0) & (g["max"] == 1)).sum()),
                     "loci_with_ge2_positive_genes": int((f[f.y == 1].groupby("locus").gene.nunique() >= 2).sum())}
    c = pd.read_csv(CRISPR, sep="\t")
    cp = c[c.is_positive.astype(str).str.upper().eq("TRUE")]
    pos_genes = set(f.loc[f.y == 1, "gene"])
    ds = cp.groupby("gene_symbol").dataset.agg(lambda x: set(x))
    gas = {g for g, d in ds.items() if any("gasperini" in x.lower() for x in d)}
    gas_only = {g for g, d in ds.items() if all("gasperini" in x.lower() for x in d)}
    out["labels"]["label_rule_check"] = ("positive iff the gene has >= 1 significant K562 CRISPRi enhancer pair in the truth "
                                         "table (any screen); verified: every benchmark positive gene is positive in the table = "
                                         f"{pos_genes <= set(cp.gene_symbol)}")
    out["labels"]["screens_in_truth_table"] = sorted(c.dataset.unique().tolist())
    out["labels"]["pct_positive_genes_with_any_gasperini_pair"] = round(100 * len(pos_genes & gas) / len(pos_genes), 1)
    out["labels"]["pct_positive_genes_gasperini_only"] = round(100 * len(pos_genes & gas_only) / len(pos_genes), 1)
    # feature provenance checks: is a feature a gene-level constant (same value for a gene at every locus/trait)?
    prov = {}
    for col in ["PoPS_Score", "MAGMA_Z", "l2g_2025_score", "ABC_score", "distance_score"]:
        nun = f.groupby("gene")[col].nunique()
        multi = nun.index[f.groupby("gene").locus.nunique() >= 2]
        prov[col] = {"genes_at_ge2_loci": int(len(multi)),
                     "of_which_constant_across_loci": int((nun.loc[multi] == 1).sum()),
                     "nan_fraction_before_zero_fill": round(meta["nan_fraction_before_zero_fill"][col], 4)}
    out["feature_gene_level_constancy"] = prov
    out["feature_provenance_from_code"] = {
        "PoPS_Score, MAGMA_Z": "per-gene values carried from the FLAMES pan-trait UKBB training annotations (legacy build; audit M04), not FinnGen-trait scores",
        "l2g_2025_score": "per gene, maximum Open Targets 25.12 L2G over all study-loci (audit a06 rebuild)",
        "ABC_score": "ABC enhancer-gene score merged per (locus, gene) (revision_v3/benchmark_with_abc.tsv)",
        "distance_score": "transformed distance from gene TSS to the credible-set midpoint"}
    mid = (s.cs_start + s.cs_end) / 2
    out["cs_centre_check"] = {"distance_to_cs_center_equals_abs_tss_minus_cs_midpoint_fraction":
                              round(float(np.mean(np.isclose(s.distance_to_cs_center, (s.gene_tss - mid).abs(), atol=1))), 4)}
    out["reuse"] = D.reuse_density(f)
    return out


def e2g():
    b, feats, meta = D.load_e2g()
    out = {k: meta[k] for k in ("inputs", "n_rows_file", "n_CS_with_truth", "n_CS_trait_pairs_with_truth",
                                "n_CS_dropped_lt_3_candidates", "n_loci", "n_traits", "n_CS_in_2plus_traits",
                                "n_CS_with_2plus_truth_genes", "features_listed_but_absent")}
    out["features_used"] = feats; out["n_features_used"] = len(feats)
    out["MAGMA_in_features"] = any("magma" in c.lower() or c == "Z" for c in feats)
    g = b.groupby("gene").y.agg(["min", "max"])
    out["genes_positive_somewhere_and_negative_elsewhere"] = int(((g["min"] == 0) & (g["max"] == 1)).sum())
    out["distance_baseline"] = "smallest GeneBodyDistanceToBestSNP"
    out["reuse"] = D.reuse_density(b)
    return out


def flames():
    f, feats, meta = D.load_flames()
    out = {k: meta[k] for k in ("inputs", "n_rows", "n_loci", "n_positive_rows", "n_positive_genes")}
    out["n_features"] = len(feats)
    out["loci_with_ge2_positive_genes"] = int((f[f.y == 1].groupby("locus").gene.nunique() >= 2).sum())
    out["recurrent_positive_genes_single_chromosome"] = bool((f[f.y == 1].groupby("gene").chrom.nunique() == 1).all())
    out["reuse"] = D.reuse_density(f)
    return out


def main():
    res = {"FinnGen": finngen(), "ENCODE_rE2G": e2g(), "FLAMES": flames(),
           "interval_method": ("95% CI by cluster bootstrap over gene components (loci sharing a positive gene resampled "
                               "together; 2,000 resamples; models not refit); fold-seed SD and range over seeds 0-49 "
                               "reported beside it (Amendment 1). Claim 5: paired bootstrap over loci stratified by "
                               "benchmark (10,000).")}
    json.dump(res, open(D.OUT / "a6_benchmark_descriptions.json", "w"), indent=1)
    print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()
