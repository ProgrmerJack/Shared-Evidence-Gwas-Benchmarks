"""Independent check of v96 (manuscript title/l.137 claim: genes proximity/eQTL-integration miss are disproportionately constrained TFs).
Per locus: positive class = ANY positive gene at the locus is a constrained TF (LOEUF<0.6 & Lambert TF); top-1 of distance and raw L2G with explicit ties."""
import sys, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "<audit copy of the repository>/audit"); from reimpl_lib import top1
g = pd.read_csv("newbio/results/11_eqtl_interaction_model/v239_gene_table_controls.csv")
ann = g.set_index(g.gene.astype(str))[["LOEUF", "is_lambert"]]
b = pd.read_csv("results/00_intermediates/revision_v3/benchmark_with_l2g_2025.tsv", sep="\t", low_memory=False)
b = b[b.label.isin(["positive", "negative"])].copy(); b["y"] = (b.label == "positive").astype(int)
for c in ["distance_score", "l2g_2025_score"]: b[c] = pd.to_numeric(b[c], errors="coerce").fillna(0.0)
b = b[b.locus_id.isin(b.loc[b.y == 1, "locus_id"])].rename(columns={"locus_id": "locus"})
def ctf(gene):
    if gene not in ann.index: return np.nan
    r = ann.loc[gene]; r = r.iloc[0] if isinstance(r, pd.DataFrame) else r
    return float((r.LOEUF < 0.6) and (r.is_lambert == 1)) if pd.notna(r.LOEUF) else np.nan
posg = b[b.y == 1].groupby("locus").gene_name.apply(list)
cls = posg.apply(lambda gs: 1.0 if any(ctf(x) == 1.0 for x in gs) else (0.0 if any(ctf(x) == 0.0 for x in gs) else np.nan))
d, _, _ = top1(b, "distance_score"); l, _, _ = top1(b, "l2g_2025_score")
out = {}
for name, cc in [("distance", d), ("L2G_raw", l)]:
    a = [cc[x] for x in cls.index if cls[x] == 1]; o = [cc[x] for x in cls.index if cls[x] == 0]
    t = [[sum(a), len(a) - sum(a)], [sum(o), len(o) - sum(o)]]
    out[name] = {"n_constrTF_loci": len(a), "prec_constrTF": round(np.mean(a), 3), "n_other": len(o), "prec_other": round(np.mean(o), 3),
                 "fisher_two_sided": stats.fisher_exact(t)[1], "n_constrTF_genes": int(len({x for gs in posg[cls == 1] for x in gs if ctf(x) == 1.0}))}
print(json.dumps(out, indent=1)); json.dump(out, open("<audit copy of the repository>/audit_out/a13_constrained_tf_recovery.json", "w"), indent=1)
