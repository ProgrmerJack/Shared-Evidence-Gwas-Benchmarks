"""Characterize the deposited FinnGen benchmark tables (read-only)."""
import sys, pandas as pd, numpy as np
D = "results/00_intermediates"
s = pd.read_csv(f"{D}/benchmark/tables/benchmark_scored.tsv", sep="\t")
a = pd.read_csv(f"{D}/revision_v3/benchmark_with_abc.tsv", sep="\t")
l = pd.read_csv(f"{D}/revision_v3/benchmark_with_l2g_2025.tsv", sep="\t", low_memory=False)
for n, t in [("scored", s), ("abc", a), ("l2g", l)]:
    print(n, t.shape, "dup (locus,gene):", t.duplicated(["locus_id", "gene_name"]).sum(), "labels:", t["label"].value_counts().to_dict())
print("l2g cols:", list(l.columns))
lab = s[s.label.isin(["positive", "negative"])]
pos = lab[lab.label == "positive"]
pl = pos.locus_id.unique()
print("positive-bearing loci:", len(pl), " positive rows:", len(pos), " unique pos genes (name):", pos.gene_name.nunique(), " (ensg):", pos.gene_ensembl_id.nunique())
npos = pos.groupby("locus_id").gene_name.nunique()
print("loci by #positive genes:", npos.value_counts().sort_index().to_dict())
reuse = pos.groupby("gene_name").locus_id.nunique()
print("gene reuse>=2 fraction:", round((reuse >= 2).mean() * 100, 2), "% of", len(reuse))
ev = lab[lab.locus_id.isin(pl)]
print("eval rows (labelled pos+neg in pos-bearing loci):", len(ev))
print("rows per locus: median", ev.groupby("locus_id").size().median(), "min", ev.groupby("locus_id").size().min())
print("unlabelled rows in pos-bearing loci:", (s.locus_id.isin(pl) & ~s.label.isin(["positive","negative"])).sum())
for c in ["PoPS_Score", "MAGMA_Z", "distance_score", "XGB_score_mean"]:
    print(c, "NaN frac in eval rows:", round(ev[c].isna().mean(), 3))
# ties in distance_score top-1
tie = ev.groupby("locus_id").distance_score.apply(lambda x: (x == x.max()).sum() > 1)
print("loci with tied max distance_score:", int(tie.sum()))
m = ev.merge(l[["locus_id","gene_name","l2g_2025_score"]], on=["locus_id","gene_name"], how="left")
m["l2g"] = pd.to_numeric(m.l2g_2025_score, errors="coerce")
print("L2G missing frac in eval rows:", round(m.l2g.isna().mean(),3))
f = m.assign(l2g=m.l2g.fillna(0))
tie2 = f.groupby("locus_id").l2g.apply(lambda x: (x == x.max()).sum() > 1)
allz = f.groupby("locus_id").l2g.apply(lambda x: (x == 0).all())
print("loci with tied max L2G (after 0-fill):", int(tie2.sum()), " loci with all-zero L2G:", int(allz.sum()))
print("chromosomes:", ev.chromosome.nunique(), "traits:", ev.trait_code.nunique(), ev.trait_name.unique()[:12])
print("multi-positive loci list (first 40):")
mp = npos[npos > 1].index
print(pos[pos.locus_id.isin(mp)].groupby("locus_id").gene_name.apply(list).head(40).to_string())
