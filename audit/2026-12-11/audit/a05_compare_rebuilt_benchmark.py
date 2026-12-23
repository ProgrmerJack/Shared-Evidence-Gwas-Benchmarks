"""L3: compare legacy-pipeline rebuild (from raw) against deposited intermediates, keyed on (locus_id, gene_name)."""
import sys, json, numpy as np, pandas as pd
NEW = "<audit copy of the repository>/repo/archive/legacy_pipeline/results/benchmark"
DEP = "results/00_intermediates/benchmark"
out = {}
for t, key in [("tables/crispr_ground_truth_k562.tsv", None), ("tables/finngen_r12_loci_primary.tsv", ["locus_id"]),
               ("tables/benchmark_locus_gene_pairs.tsv", ["locus_id", "gene_name"]), ("tables/benchmark_filtered.tsv", ["locus_id", "gene_name"]),
               ("tables/benchmark_scored.tsv", ["locus_id", "gene_name"])]:
    a = pd.read_csv(f"{DEP}/{t}", sep="\t", low_memory=False); b = pd.read_csv(f"{NEW}/{t}", sep="\t", low_memory=False)
    r = {"dep_shape": list(a.shape), "new_shape": list(b.shape), "same_columns": list(a.columns) == list(b.columns)}
    if key is None:
        cols = list(a.columns)
        r["identical_after_sort"] = bool(a.sort_values(cols).reset_index(drop=True).astype(str).equals(b.sort_values(cols).reset_index(drop=True).astype(str)))
    else:
        ka = set(map(tuple, a[key].astype(str).values)); kb = set(map(tuple, b[key].astype(str).values))
        r["keys_only_dep"] = len(ka - kb); r["keys_only_new"] = len(kb - ka)
        m = a.merge(b, on=key, suffixes=("_dep", "_new"))
        diffs = {}
        for c in a.columns:
            if c in key or c + "_new" not in m: continue
            x, y = m[c + "_dep"], m[c + "_new"]
            xn, yn = pd.to_numeric(x, errors="coerce").astype(float), pd.to_numeric(y, errors="coerce").astype(float)
            if x.dtype != bool and xn.notna().any() and (xn.notna() == x.notna()).all():
                both = xn.notna() & yn.notna()
                nan_mismatch = int((xn.isna() != yn.isna()).sum())
                mad = float((xn[both] - yn[both]).abs().max()) if both.any() else 0.0
                if mad > 1e-9 or nan_mismatch: diffs[c] = {"max_abs_diff": mad, "nan_mismatch": nan_mismatch}
            else:
                nm = int((x.astype(str) != y.astype(str)).sum())
                if nm: diffs[c] = {"n_string_mismatch": nm}
        r["column_diffs"] = diffs
        if "label" in a.columns:
            r["label_counts_dep"] = a.label.value_counts().to_dict(); r["label_counts_new"] = b.label.value_counts().to_dict()
            pa = a[a.label == "positive"]; pb = b[b.label == "positive"]
            r["pos_loci_dep_new"] = [int(pa.locus_id.nunique()), int(pb.locus_id.nunique())]
            r["pos_genes_dep_new"] = [int(pa.gene_name.nunique()), int(pb.gene_name.nunique())]
    out[t] = r
json.dump(out, open("<audit copy of the repository>/audit_out/a05_compare_rebuilt_benchmark.json", "w"), indent=1)
print(json.dumps(out, indent=1))
