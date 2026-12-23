"""Independent re-derivation of the leakage-clean deployment claim (manuscript l.137):
'pooled -3.1 pp (FinnGen -6.3, ENCODE-rE2G -1.2), N=130 ... exclude a top-1 advantage larger than
~5-8 pp (the minimum detectable effect at these N)'.
Design A = as implemented in v92 (train AND evaluate only within the unique-gene subset).
Design B = train gene-blocked on ALL loci, evaluate on the unique-gene loci (memorisation also impossible).
For each: pooled estimate, pooled paired-bootstrap 95% CI (10,000 resamples, stratified by benchmark),
paired MDE80 = 2.80 * SD(per-locus difference)/sqrt(n), and v92's own one-sample MDE formula."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
sys.path.insert(0, str(Path(__file__).parent))
from reimpl_lib import top1, kfold_assign, mcnemar_exact, paired_counts, connected_gene_components

def xgbm(n=100):
    return xgb.XGBClassifier(n_estimators=n, max_depth=3, learning_rate=0.1, random_state=42, n_jobs=4, verbosity=0)

def gene_blocked_oof(fr, feats, key_of_locus, n_est):
    """5-fold over sorted unique keys; test = loci with key in fold; train excludes test loci and rows of held genes."""
    keys = np.array(sorted(set(key_of_locus.values()))); fo = kfold_assign(keys, 5, 42)
    lf = fr["locus"].map(lambda x: fo[key_of_locus[x]]); p = pd.Series(np.nan, index=fr.index)
    for k in range(5):
        te = lf == k; held = {g for g, f_ in fo.items() if f_ == k}
        tr = (~te) & ~fr["gene"].isin(held)
        p[te] = xgbm(n_est).fit(fr.loc[tr, feats].values, fr.loc[tr, "y"].values).predict_proba(fr.loc[te, feats].values)[:, 1]
    return p

# ---------------- FinnGen
D = "results/00_intermediates"
fg = pd.read_csv(f"{D}/revision_v3/benchmark_with_l2g_2025.tsv", sep="\t", low_memory=False)
fg = fg[fg.label.isin(["positive", "negative"])].copy(); fg["y"] = (fg.label == "positive").astype(int)
for c in ["distance_score", "PoPS_Score", "MAGMA_Z", "ABC_score"]: fg[c] = pd.to_numeric(fg[c], errors="coerce").fillna(0.0)
fg = fg.rename(columns={"locus_id": "locus"}); fg["gene"] = fg["gene_ensembl_id"]
fg = fg[fg.locus.isin(fg.loc[fg.y == 1, "locus"])].reset_index(drop=True)
reuse = fg[fg.y == 1].groupby("gene").locus.nunique()
first = fg[fg.y == 1].groupby("locus", sort=False).gene.first()
uniq_loci = sorted(first[first.map(reuse) == 1].index)
FF = ["distance_score", "PoPS_Score", "MAGMA_Z", "ABC_score"]
# A: within-subset
fu = fg[fg.locus.isin(uniq_loci)].reset_index(drop=True)
pA = gene_blocked_oof(fu, FF, first[uniq_loci].to_dict(), 100)
fgA_int = top1(fu.assign(_s=pA.values), "_s")[0]; fgA_dist = top1(fu, "distance_score")[0]
# B: train on all (strict gene-component blocking), evaluate on unique loci
gc, lc = connected_gene_components(fg)
# keys = gene components; the held set must be the genes of the held components
keys =np.array(sorted(set(lc.values()))); fo = kfold_assign(keys, 5, 42); lf = fg.locus.map(lambda x: fo[lc[x]]); pB = pd.Series(np.nan, index=fg.index)
for k in range(5):
    te = lf == k; held_genes = {g for g, c in gc.items() if fo[c] == k}; tr = (~te) & ~fg.gene.isin(held_genes)
    pB[te] = xgbm(100).fit(fg.loc[tr, FF].values, fg.loc[tr, "y"].values).predict_proba(fg.loc[te, FF].values)[:, 1]
fgB = top1(fg.assign(_s=pB.values), "_s")[0]; fgB_int = {k: fgB[k] for k in uniq_loci}
fgB_dist = {k: top1(fg, "distance_score")[0][k] for k in uniq_loci}

# ---------------- E2G
e = pd.read_csv("$NEWBIO_ROOT/data/external/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv", sep="\t", low_memory=False)
e["y"] = e["truth"].astype(str).str.upper().eq("TRUE").astype(int)
ct = e[e.y == 1].groupby("CredibleSet").TargetGene.first()
fc = ['DistanceToBestSNP', 'DistanceToGeneBody', 'Distance', 'POPS.Score', 'MaxABC', 'powerlaw', 'ABCPrediction', 'Rank', 'DistanceRank',
      'CellTypeCountRank', 'DistanceToGeneBodyRank', 'ConnectionStrengthRank', 'TotalNearbyGenes', 'TotalEnhancers', 'AverageEnhancerDistance',
      'CellTypesWithPrediction', 'Master_Regulator', 'pLI_genes', 'powerlawGeneCS_Distance', 'GeneCS_MaxABC', 'GeneCS_FMOverlapEnriched', 'GeneCS_Distance']
fc = [c for c in fc if c in e.columns]
for c in ['AnyCoding', 'AnySpliceSite', 'AnyPromoter', 'IsClosestGeneToBestSNP']:
    e[c] = e[c].astype(str).str.upper().eq('TRUE').astype(int); fc.append(c)
e[fc] = e[fc].apply(pd.to_numeric, errors="coerce"); e[fc] = e[fc].fillna(e[fc].median(numeric_only=True))
e["negd"] = -pd.to_numeric(e["GeneBodyDistanceToBestSNP"], errors="coerce").fillna(pd.to_numeric(e["GeneBodyDistanceToBestSNP"], errors="coerce").median())
e = e[e.CredibleSet.isin(ct.index)].copy(); e["locus"] = e.CredibleSet; e["gene"] = e.TargetGene
sizes = e.groupby("CredibleSet").size(); gcount = ct.value_counts()
uq = sorted([c for c in ct.index if sizes.get(c, 0) >= 3 and gcount[ct[c]] == 1])
eu = e[e.locus.isin(uq)].reset_index(drop=True)
pA = gene_blocked_oof(eu, fc, ct[uq].to_dict(), 100)
eA_int = top1(eu.assign(_s=pA.values), "_s")[0]; eA_dist = top1(eu, "negd")[0]
ev = e[e.locus.map(sizes) >= 3].reset_index(drop=True); keyall = ct[sorted(ev.locus.unique())].to_dict()
pB = gene_blocked_oof(ev, fc, keyall, 100)
eB = top1(ev.assign(_s=pB.values), "_s")[0]; eB_int = {k: eB[k] for k in uq}; eB_dist = {k: top1(ev, "negd")[0][k] for k in uq}

def stats_(pairs, nboot=10000):
    """pairs: list of (int_dict, dist_dict). Returns per-benchmark and pooled estimates + CIs + MDEs."""
    rng = np.random.default_rng(20261211)
    diffs = [np.array([a[k] - b[k] for k in a]) for a, b in pairs]
    out = {"per_benchmark": []}
    for (a, b), d in zip(pairs, diffs):
        b10, b01 = paired_counts(a, b, list(a))
        base = np.mean(list(b.values())); n = len(d)
        out["per_benchmark"].append({"n": n, "int": round(np.mean(list(a.values())), 4), "dist": round(base, 4), "adv_pp": round(100 * d.mean(), 2),
                                     "b10": b10, "b01": b01, "mcnemar_exact_p": mcnemar_exact(b10, b01),
                                     "MDE80_paired_pp": round(100 * 2.80 * d.std(ddof=1) / np.sqrt(n), 1),
                                     "MDE80_v92_formula_pp": round(100 * 2.80 * np.sqrt(base * (1 - base) / n), 1)})
    allp = np.concatenate(diffs); n = len(allp)
    boots = [np.concatenate([rng.choice(d, len(d), replace=True) for d in diffs]).mean() for _ in range(nboot)]
    out["pooled"] = {"n": n, "adv_pp": round(100 * allp.mean(), 2), "boot95_pp": [round(100 * np.percentile(boots, 2.5), 2), round(100 * np.percentile(boots, 97.5), 2)],
                     "one_sided_upper95_pp": round(100 * np.percentile(boots, 95), 2),
                     "MDE80_paired_pp": round(100 * 2.80 * allp.std(ddof=1) / np.sqrt(n), 1)}
    return out
res = {"n_unique_FinnGen": len(uniq_loci), "n_unique_E2G": len(uq),
       "design_A_within_unique_subset": stats_([(fgA_int, fgA_dist), (eA_int, eA_dist)]),
       "design_B_train_all_gene_blocked_eval_unique": stats_([(fgB_int, fgB_dist), (eB_int, eB_dist)])}
json.dump(res, open("<audit copy of the repository>/audit_out/reimpl_v92.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
