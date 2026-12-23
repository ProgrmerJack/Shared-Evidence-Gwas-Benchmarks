"""Independent re-derivation of the ENCODE-rE2G claims (audit):
  (a) LOLO 65.7 / LOGO 57.5 (v48 protocol, GBM), N unique CS vs '569 credible sets', Wilson CIs;
  (b) LOTO +6.9 pp vs distance (v91 protocol, XGB), and whether the LOTO advantage 'lives where the
      same gene recurs across traits' -- stratifying the LOTO advantage itself by cross-trait reuse;
  (c) LOGO advantage +2.5 pp, reuse strata +4.1 (>=3) / +1.2 (unique, N=83).
Writes <audit copy of the repository>/audit_out/reimpl_e2g.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier
sys.path.insert(0, str(Path(__file__).parent))
from reimpl_lib import wilson, mcnemar_exact, paired_counts, top1, kfold_assign

E2G = "$NEWBIO_ROOT/data/external/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv"
b = pd.read_csv(E2G, sep="\t", low_memory=False)
b["y"] = b["truth"].astype(str).str.upper().eq("TRUE").astype(int)
res = {"rows": len(b), "unique_CS": int(b.CredibleSet.nunique()), "unique_CS_trait_pairs": int(b[["CredibleSet", "Disease"]].drop_duplicates().shape[0]),
       "truth_rows": int(b.y.sum()), "CS_in_2_traits": int((b.groupby("CredibleSet").Disease.nunique() > 1).sum())}

FEATS = ['DistanceToBestSNP', 'DistanceToGeneBody', 'nearestTSS', 'Distance', 'POPS.Score', 'POPS.P', 'MaxABC', 'powerlaw',
         'ABCPrediction', 'Rank', 'DistanceRank', 'CellTypeCountRank', 'DistanceToGeneBodyRank', 'ConnectionStrengthRank',
         'TotalNearbyGenes', 'TotalEnhancers', 'AverageEnhancerDistance', 'CellTypesWithPrediction', 'Master_Regulator',
         'pLI_genes', 'powerlawGeneCS_Distance', 'GeneCS_MaxABC', 'GeneCS_FMOverlapEnriched', 'GeneCS_Distance']
FEATS = [c for c in FEATS if c in b.columns]
for c in ['AnyCoding', 'AnySpliceSite', 'AnyPromoter', 'IsClosestGeneToBestSNP']:
    b[c] = b[c].astype(str).str.upper().eq('TRUE').astype(int); FEATS.append(c)
X = b[FEATS].apply(pd.to_numeric, errors="coerce").astype(float)
X = X.fillna(X.median(numeric_only=True))
for c in FEATS: b["f_" + c] = X[c].values
FX = ["f_" + c for c in FEATS]
res["n_features_used"] = len(FEATS); res["features_used"] = FEATS
res["MAGMA_like_feature_present"] = any("MAGMA" in c.upper() or c == "Z" for c in FEATS)
b["locus"] = b["CredibleSet"]
truth_gene = b[b.y == 1].groupby("CredibleSet").TargetGene.first().to_dict()
b = b[b.CredibleSet.isin(truth_gene)].reset_index(drop=True)
dist = -pd.to_numeric(b["GeneBodyDistanceToBestSNP"], errors="coerce").fillna(0)
b["negdist"] = dist.values

def rng_fold(groups_in_order, seed, k=5):
    """v48 rule (as described in its code): unique groups in order of appearance, shuffled with
    numpy default_rng(seed), fold = position mod k."""
    u = np.array(list(dict.fromkeys(groups_in_order)))
    np.random.default_rng(seed).shuffle(u)
    return {g: i % k for i, g in enumerate(u)}

# ---------------- (a) v48 LOLO / LOGO with GBM (n=100, depth 3, lr 0.1, seed 42)
def gbm_oof(key):
    fo = rng_fold(b[key].tolist(), 42); fold = b[key].map(fo).values; pred = np.zeros(len(b))
    for k in range(5):
        te = fold == k; tr = ~te
        m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42).fit(b.loc[tr, FX].values, b.loc[tr, "y"].values)
        pred[te] = m.predict_proba(b.loc[te, FX].values)[:, 1]
    return pred
b["_tg"] = b.CredibleSet.map(truth_gene)
out_a = {}
for name, key in [("LOLO", "CredibleSet"), ("LOGO", "_tg")]:
    c, t, _ = top1(b.assign(_s=gbm_oof(key)), "_s")
    k = sum(c.values()); n = len(c); lo, hi = wilson(round(k), n)
    out_a[name] = {"n_CS": n, "correct": k, "prec": round(k / n, 4), "wilson95": [round(lo, 4), round(hi, 4)], "tied_CS": sum(v > 1 for v in t.values())}
out_a["gap_pp"] = round(100 * (out_a["LOLO"]["prec"] - out_a["LOGO"]["prec"]), 2)
res["v48_protocol"] = out_a

# ---------------- (b)/(c) v91 protocol: XGB(100,3,0.1), CS with >=3 candidate rows
sizes = b.groupby("CredibleSet").size(); v = b[b.CredibleSet.map(sizes) >= 3].reset_index(drop=True)
cs_list = sorted(v.CredibleSet.unique())
cs_traits = v.groupby("CredibleSet").Disease.agg(lambda x: set(x)).to_dict()
tg = v.CredibleSet.map(truth_gene)
gene_cs = pd.Series({c: truth_gene[c] for c in cs_list}).value_counts()
gene_traits = {}
for c in cs_list: gene_traits.setdefault(truth_gene[c], set()).update(cs_traits[c])
def xgbm(): return xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42, n_jobs=4, verbosity=0)
def logo_pred():
    fo = kfold_assign(np.array(sorted(set(tg))), 5, 42); fold = tg.map(fo).values; p = np.zeros(len(v))
    for k in range(5):
        te = fold == k; tr = ~te
        p[te] = xgbm().fit(v.loc[tr, FX].values, v.loc[tr, "y"].values).predict_proba(v.loc[te, FX].values)[:, 1]
    return p
def loto_pred():
    p = np.zeros(len(v))
    for t in v.Disease.unique():
        te = (v.Disease == t).values; tr = ~te
        p[te] = xgbm().fit(v.loc[tr, FX].values, v.loc[tr, "y"].values).predict_proba(v.loc[te, FX].values)[:, 1]
    return p
d_c, _, _ = top1(v, "negdist")
lg_c, lg_t, _ = top1(v.assign(_s=logo_pred()), "_s")
# LOTO: a CS shared by 2 traits is predicted once per trait; score per (CS, trait) then per CS take trait-row predictions
lt_pred = loto_pred()
vv = v.assign(_s=lt_pred)
lt_c, lt_t, _ = top1(vv, "_s")
def cmp(A, B, keys):
    b10, b01 = paired_counts(A, B, keys); pa = np.mean([A[k] for k in keys]); pb = np.mean([B[k] for k in keys])
    return {"n": len(keys), "a": round(pa, 4), "b": round(pb, 4), "adv_pp": round(100 * (pa - pb), 2), "b10": b10, "b01": b01, "mcnemar_exact_p": mcnemar_exact(b10, b01)}
out_b = {"n_CS_ge3_candidates": len(cs_list), "LOGO_vs_distance": cmp(lg_c, d_c, cs_list), "LOTO_vs_distance": cmp(lt_c, d_c, cs_list)}
for lab, sel in [("reuse_eq_1", lambda c: gene_cs[truth_gene[c]] == 1), ("reuse_eq_2", lambda c: gene_cs[truth_gene[c]] == 2), ("reuse_ge_3", lambda c: gene_cs[truth_gene[c]] >= 3)]:
    ks = [c for c in cs_list if sel(c)]
    out_b[f"LOGO_{lab}"] = cmp(lg_c, d_c, ks); out_b[f"LOTO_{lab}"] = cmp(lt_c, d_c, ks)
# cross-trait reuse: truth gene is the truth gene of a CS in at least one OTHER trait
def cross_trait(c):
    return len(gene_traits[truth_gene[c]] - cs_traits[c]) > 0
for lab, sel in [("cross_trait_recurrent", cross_trait), ("not_cross_trait_recurrent", lambda c: not cross_trait(c))]:
    ks = [c for c in cs_list if sel(c)]
    out_b[f"LOTO_{lab}"] = cmp(lt_c, d_c, ks); out_b[f"LOGO_{lab}"] = cmp(lg_c, d_c, ks)
out_b["CS_shared_by_two_traits_in_set"] = int(sum(len(cs_traits[c]) > 1 for c in cs_list))
out_b["tied_CS_LOGO"] = sum(x > 1 for x in lg_t.values()); out_b["tied_CS_LOTO"] = sum(x > 1 for x in lt_t.values())
res["v91_protocol"] = out_b
res["reuse_density_E2G_pct_truth_genes_ge2_CS"] = round(100 * float((gene_cs >= 2).mean()), 2)
json.dump(res, open("<audit copy of the repository>/audit_out/reimpl_e2g.json", "w"), indent=1, default=float)
print(json.dumps({k: v_ for k, v_ in res.items() if k != "features_used"}, indent=1, default=float))
