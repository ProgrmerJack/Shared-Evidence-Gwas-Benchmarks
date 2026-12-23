"""(1) Tie-breaking sensitivity of deposited seed-42 top-1 numbers (row-order idxmax as in v60/v61).
(2) v54 reuse=1 bin: are LOLO and 'gene-blocked' training sets identical by construction?
(3) raw cS2G / raw scorer ties (row-order picks)."""
import sys, json, numpy as np, pandas as pd, xgboost as xgb
from sklearn.model_selection import KFold
sys.path.insert(0, "<audit copy of the repository>/audit")
D = "results/00_intermediates"
s = pd.read_csv(f"{D}/benchmark/tables/benchmark_scored.tsv", sep="\t")
a = pd.read_csv(f"{D}/revision_v3/benchmark_with_abc.tsv", sep="\t")[["locus_id","gene_name","ABC_score"]]
l = pd.read_csv(f"{D}/revision_v3/benchmark_with_l2g_2025.tsv", sep="\t", low_memory=False)[["locus_id","gene_name","l2g_2025_score"]]
df = s.merge(a, on=["locus_id","gene_name"], how="left").merge(l, on=["locus_id","gene_name"], how="left")
df = df[df.label.isin(["positive","negative"])].copy(); df["y"] = (df.label=="positive").astype(int)
for c in ["PoPS_Score","MAGMA_Z","distance_score","ABC_score","l2g_2025_score"]: df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
pl = df[df.y==1].locus_id.unique(); ev = df[df.locus_id.isin(pl)].copy()
F = ["distance_score","PoPS_Score","MAGMA_Z","l2g_2025_score"]
def oof(group_by):
    kf = KFold(5, shuffle=True, random_state=42); pred = pd.Series(np.nan, index=ev.index)
    if group_by=="locus": groups = np.sort(ev.locus_id.unique())
    else:
        pg = ev[ev.y==1].groupby("locus_id").gene_name.first().to_dict(); groups = np.sort(list(set(pg.values())))
    for _, te_i in kf.split(groups):
        te = set(groups[te_i])
        if group_by=="locus": tm = ev.locus_id.isin(te); trm = ~tm
        else:
            tl = {x for x, g in pg.items() if g in te}; tm = ev.locus_id.isin(tl); trm = (~tm) & (~ev.gene_name.isin(te))
        m = xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=42, n_jobs=4, verbosity=0)
        m.fit(ev.loc[trm, F].values, ev.loc[trm, "y"].values); pred[tm] = m.predict_proba(ev.loc[tm, F].values)[:, 1]
    return pred
out = {}
for name, pred in [("L2G_int_LOLO", oof("locus")), ("L2G_int_LOGO", oof("gene"))]:
    g = ev.assign(p=pred.values)
    rowfirst = best = worst = 0; nt = 0
    for lid, x in g.groupby("locus_id"):
        mx = x.p.max(); at = x[x.p == mx]
        rowfirst += int(x.loc[x.p.idxmax(), "y"] == 1)
        best += int(at.y.max() == 1); worst += int(at.y.min() == 1); nt += int(len(at) > 1)
    out[name] = {"row_order_idxmax_correct": rowfirst, "best_case_correct": best, "worst_case_correct": worst, "tied_loci": nt,
                 "prec_row_order": round(rowfirst/381, 4), "prec_range": [round(worst/381, 4), round(best/381, 4)]}
# raw scorers incl. cS2G is in v86 only; check distance / L2G / ABC / PoPS / MAGMA ties
for c in ["distance_score","l2g_2025_score","ABC_score","PoPS_Score","MAGMA_Z"]:
    nt = sum(int((x[c] == x[c].max()).sum() > 1) for _, x in ev.groupby("locus_id"))
    allz = sum(int((x[c] == 0).all()) for _, x in ev.groupby("locus_id"))
    out[f"raw_{c}"] = {"tied_max_loci": nt, "all_zero_loci": allz}
# (2) v54 identity: reproduce v54's training-set construction for reuse==1 loci and compare sets
FEAT = ['PoPS_Score','MAGMA_Z','XGB_score_mean','distance_score']
b = s[s.label.isin(['positive','negative'])].copy(); b['y'] = (b.label=='positive').astype(int)
b = b.dropna(subset=FEAT + ['locus_id','gene_ensembl_id','y'])
pos = b[b.y==1][['locus_id','gene_ensembl_id']].drop_duplicates().drop_duplicates('locus_id')
reuse = pos.groupby('gene_ensembl_id').locus_id.nunique()
loc = b.locus_id.values; identical = 0; total = 0
for _, r in pos.iterrows():
    if reuse[r.gene_ensembl_id] != 1: continue
    total += 1
    test = loc == r.locus_id
    blocked = set(pos[pos.gene_ensembl_id == r.gene_ensembl_id].locus_id)
    gb_tr = ~np.isin(loc, list(blocked)); lolo_tr = ~test
    identical += int(np.array_equal(gb_tr, lolo_tr))
out["v54_reuse1_bin"] = {"n_loci": total, "n_with_identical_LOLO_and_gene_blocked_training_sets": identical,
                         "n_loci_total_v54": int(pos.shape[0]), "n_dropped_vs_381": 381 - int(pos.shape[0])}
# v54 feature 'XGB_score_mean' description check: correlation with ABC_score vs FLAMES composite
m = s.merge(a, on=["locus_id","gene_name"], how="left")
out["XGB_score_mean_identity"] = {"spearman_with_ABC_score": round(float(m[["XGB_score_mean","ABC_score"]].corr("spearman").iloc[0,1]), 3),
                                  "is_constant_per_gene": bool((m.dropna(subset=["XGB_score_mean"]).groupby("gene_name").XGB_score_mean.nunique() == 1).all())}
json.dump(out, open("<audit copy of the repository>/audit_out/a04_ties_and_v54_identity.json", "w"), indent=1)
print(json.dumps(out, indent=1))
