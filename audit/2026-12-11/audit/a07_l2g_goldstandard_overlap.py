"""L4(b): overlap between the Open Targets Genetics L2G gold-standard corpus and the FinnGen benchmark labels.
Gold standards: OTG gold-standard repo (gwas_gold_standards.191108.tsv; otg_gs_230511.json), as on disk.
Caveat: the exact training set of the 2025.12 Platform L2G is not on disk; these are the published OTG
gold standards the L2G family was trained on (2019/2023 releases)."""
import json, numpy as np, pandas as pd
from scipy import stats
GS = "$NEWBIO_ROOT/data/external/gold_standards/gold_standards/processed"
t = pd.read_csv(f"{GS}/gwas_gold_standards.191108.tsv", sep="\t", low_memory=False)
gs191108 = set(t["gold_standard_info.gene_id"].dropna().astype(str))
blood_kw = "platelet|white blood|red blood|erythrocyte|leukocyte|neutrophil|lymphocyte|monocyte|eosinophil|basophil|haemoglobin|hemoglobin|reticulocyte|ldl|cholesterol|mean corpuscular|blood cell"
trait_cols = [c for c in t.columns if c.startswith("trait_info")]
tt = t[trait_cols].astype(str).agg(" ".join, axis=1).str.lower()
gs_blood = set(t.loc[tt.str.contains(blood_kw), "gold_standard_info.gene_id"].dropna().astype(str))
j = [json.loads(x) for x in open(f"{GS}/otg_gs_230511.json") if x.strip()]  # JSON-lines file
def genes_from(obj):
    out = set()
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("gene_id", "geneId") and isinstance(v, str) and v.startswith("ENSG"): out.add(v.split(".")[0])
                else: walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    walk(obj); return out
gs230511 = genes_from(j)
D = "results/00_intermediates"
l = pd.read_csv(f"{D}/revision_v3/benchmark_with_l2g_2025.tsv", sep="\t", low_memory=False)
lab = l[l.label.isin(["positive", "negative"])]
pl = lab[lab.label == "positive"].locus_id.unique(); ev = lab[lab.locus_id.isin(pl)].copy()
ev["ensg"] = ev.gene_ensembl_id.astype(str).str.split(".").str[0]
pos = set(ev.loc[ev.label == "positive", "ensg"]); neg = set(ev.loc[ev.label == "negative", "ensg"])
out = {"gs_191108_genes": len(gs191108), "gs_191108_blood_lipid_trait_genes": len(gs_blood), "gs_230511_genes": len(gs230511),
       "n_positive_genes": len(pos), "n_negative_genes": len(neg)}
for name, G in [("gs191108_any_trait", gs191108), ("gs191108_blood_lipid", gs_blood), ("gs230511_any", gs230511), ("union", gs191108 | gs230511)]:
    a = len(pos & G); b = len(pos) - a; c = len(neg & G); d = len(neg) - c
    orr, p = stats.fisher_exact([[a, b], [c, d]])
    # locus-level: loci whose (any) positive gene is a gold-standard gene
    lp = ev[ev.label == "positive"].groupby("locus_id").ensg.apply(lambda s: bool(set(s) & G))
    out[name] = {"pos_in_GS": a, "pos_frac": round(a / len(pos), 3), "neg_in_GS": c, "neg_frac": round(c / len(neg), 3),
                 "fisher_OR": round(float(orr), 2), "fisher_p": float(p), "loci_with_a_GS_positive": int(lp.sum()), "n_loci": int(len(lp))}
# does the L2G-max feature separate GS-positives from non-GS positives?
ev["l2g"] = pd.to_numeric(ev.l2g_2025_score, errors="coerce")
G = gs191108 | gs230511
pp = ev[ev.label == "positive"].drop_duplicates("ensg")
out["median_l2gmax_pos_in_GS_vs_not"] = [float(pp[pp.ensg.isin(G)].l2g.median()), float(pp[~pp.ensg.isin(G)].l2g.median())]
json.dump(out, open("<audit copy of the repository>/audit_out/a07_l2g_goldstandard_overlap.json", "w"), indent=1)
print(json.dumps(out, indent=1))
