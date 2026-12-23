"""L3: rebuild benchmark_with_abc.tsv (logic of legacy s12 part 1-2) and benchmark_with_l2g_2025.tsv (logic of
legacy src/v19_analyses.py part 1) from raw public inputs, using the L3-rebuilt benchmark_scored.tsv; then diff
against the deposited intermediates. Paths ported from the original Windows paths; logic unchanged."""
import glob, json, numpy as np, pandas as pd, pyarrow.parquet as pq
NB = "$NEWBIO_ROOT/data/external"
bench = pd.read_csv("<audit copy of the repository>/repo/archive/legacy_pipeline/results/benchmark/tables/benchmark_scored.tsv", sep="\t")
abc_raw = pd.read_csv(f"{NB}/abc/AllPredictions.AvgHiC.ABC0.015.minus150.ForABCPaperV3.txt.gz", sep="\t",
                      usecols=["CellType", "TargetGene", "ABC.Score", "chr", "start", "end"])
abc_k562 = abc_raw[abc_raw["CellType"].str.contains("K562", case=False, na=False)].copy(); del abc_raw
loci = bench.drop_duplicates("locus_id")[["locus_id", "chromosome", "locus_start", "locus_end"]]
merged = []
for _, row in loci.iterrows():
    m = (abc_k562["chr"] == row["chromosome"]) & (abc_k562["end"] >= row["locus_start"]) & (abc_k562["start"] <= row["locus_end"])
    hits = abc_k562.loc[m]
    if len(hits):
        gs = hits.groupby("TargetGene")["ABC.Score"].max().reset_index(); gs["locus_id"] = row["locus_id"]; merged.append(gs)
abc_scores = pd.concat(merged, ignore_index=True)
b_abc = bench.merge(abc_scores.rename(columns={"TargetGene": "gene_name", "ABC.Score": "ABC_score"}), on=["locus_id", "gene_name"], how="left")
b_abc["ABC_score"] = b_abc["ABC_score"].fillna(0)
# L2G 2025.12: gene-level max score over all study-loci (exactly as v19 part 1)
files = sorted(glob.glob(f"{NB}/ot_25_12_l2g_prediction/*.parquet"))
parts = [pq.read_table(f, columns=["studyLocusId", "geneId", "score"]).to_pandas() for f in files]
l2g = pd.concat(parts, ignore_index=True)
l2g["geneId_clean"] = l2g["geneId"].str.split(".").str[0]
l2g_max = l2g.groupby("geneId_clean")["score"].max().reset_index(); l2g_max.columns = ["gene_ensembl_clean", "l2g_2025_score"]
b_abc["gene_ensembl_clean"] = b_abc["gene_ensembl_id"].astype(str).str.split(".").str[0]
b_l2g = b_abc.merge(l2g_max, on="gene_ensembl_clean", how="left")
out = {"n_parquet_files": len(files), "l2g_rows": int(len(l2g)), "l2g_studyLoci": int(l2g.studyLocusId.nunique()), "l2g_genes": int(l2g.geneId_clean.nunique())}
dep_abc = pd.read_csv("results/00_intermediates/revision_v3/benchmark_with_abc.tsv", sep="\t")
dep_l2g = pd.read_csv("results/00_intermediates/revision_v3/benchmark_with_l2g_2025.tsv", sep="\t", low_memory=False)
for name, new, dep, col in [("ABC", b_abc, dep_abc, "ABC_score"), ("L2G2025", b_l2g, dep_l2g, "l2g_2025_score")]:
    m = dep[["locus_id", "gene_name", col]].merge(new[["locus_id", "gene_name", col]], on=["locus_id", "gene_name"], how="outer", suffixes=("_dep", "_new"), indicator=True)
    both = m["_merge"] == "both"
    x, y = m.loc[both, col + "_dep"].astype(float), m.loc[both, col + "_new"].astype(float)
    out[name] = {"rows_dep": len(dep), "rows_new": len(new), "keys_only_one_side": int((~both).sum()),
                 "nan_mismatch": int((x.isna() != y.isna()).sum()), "max_abs_diff": float((x - y).abs().max()),
                 "n_rows_diff_gt_1e-9": int(((x - y).abs() > 1e-9).sum())}
json.dump(out, open("<audit copy of the repository>/audit_out/a06_rebuild_abc_l2g.json", "w"), indent=1)
print(json.dumps(out, indent=1))
