"""Test of the manuscript claim (l.85,133) that gene-label leakage inflates top-1 but stays 'nearly invisible to threshold-averaged AUPRC'.
No deposited analysis computes AUPRC under LOLO vs LOGO; this computes it from the same OOF predictions used for top-1.
FinnGen: primary L2G-integrated XGB, LOLO vs LOGO (as-implemented first-positive grouping), seed 42.
E2G: v91-protocol XGB, LOLO vs LOGO vs LOTO."""
import sys, json, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
sys.path.insert(0, "<audit copy of the repository>/audit")
import importlib.util
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); return spec, m
from reimpl_lib import top1, kfold_assign
out = {}
# ---- FinnGen (import reimpl_finngen pieces without running its main body: re-create minimal)
D = "results/00_intermediates"
import xgboost as xgb
s = pd.read_csv(f"{D}/benchmark/tables/benchmark_scored.tsv", sep="\t")
l = pd.read_csv(f"{D}/revision_v3/benchmark_with_l2g_2025.tsv", sep="\t", usecols=["locus_id","gene_name","l2g_2025_score"], low_memory=False)
f = s.merge(l, on=["locus_id","gene_name"], how="left"); f = f[f.label.isin(["positive","negative"])].copy(); f["y"] = (f.label=="positive").astype(int)
F = ["distance_score","PoPS_Score","MAGMA_Z","l2g_2025_score"]
for c in F: f[c] = pd.to_numeric(f[c], errors="coerce").fillna(0.0)
f = f[f.locus_id.isin(f.loc[f.y==1,"locus_id"])].reset_index(drop=True).rename(columns={"locus_id":"locus","gene_name":"gene"})
first = f[f.y==1].groupby("locus", sort=False).gene.first().to_dict()
def oof(scheme):
    p = pd.Series(np.nan, index=f.index)
    if scheme == "LOLO":
        fo = kfold_assign(np.array(sorted(f.locus.unique())), 5, 42); lf = f.locus.map(fo); held = [set()]*5
    else:
        fo = kfold_assign(np.array(sorted(set(first.values()))), 5, 42); lf = f.locus.map(lambda x: fo[first[x]]); held = [{g for g,k_ in fo.items() if k_==k} for k in range(5)]
    for k in range(5):
        te = lf==k; tr = (~te) & ~f.gene.isin(held[k])
        p[te] = xgb.XGBClassifier(n_estimators=50,max_depth=3,learning_rate=0.1,random_state=42,n_jobs=4,verbosity=0).fit(f.loc[tr,F].values,f.loc[tr,"y"].values).predict_proba(f.loc[te,F].values)[:,1]
    return p
def metrics(fr, p, locus_col="locus"):
    g = fr.assign(_s=p.values); c,_,_ = top1(g.rename(columns={locus_col:"locus"}), "_s")
    per = [average_precision_score(x.y, x._s) for _, x in g.groupby(locus_col) if 0 < x.y.sum() < len(x)]
    return {"top1": round(np.mean(list(c.values())),4), "pooled_AUPRC": round(average_precision_score(g.y, g._s),4),
            "mean_per_locus_AUPRC": round(float(np.mean(per)),4), "pooled_AUROC": round(roc_auc_score(g.y, g._s),4)}
fg = {k: metrics(f, oof(k)) for k in ["LOLO","LOGO"]}
fg["delta_LOLO_minus_LOGO"] = {m: round(100*(fg["LOLO"][m]-fg["LOGO"][m]),2) for m in fg["LOLO"]}
out["FinnGen_L2G_int"] = fg
# ---- E2G (v91 protocol) for LOLO / LOGO / LOTO
e = pd.read_csv("$NEWBIO_ROOT/data/external/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv", sep="\t", low_memory=False)
e["y"] = e.truth.astype(str).str.upper().eq("TRUE").astype(int)
fc = ['DistanceToBestSNP','DistanceToGeneBody','nearestTSS','Distance','POPS.Score','POPS.P','MaxABC','powerlaw','ABCPrediction','Rank','DistanceRank','CellTypeCountRank','DistanceToGeneBodyRank','ConnectionStrengthRank','TotalNearbyGenes','TotalEnhancers','AverageEnhancerDistance','CellTypesWithPrediction','Master_Regulator','pLI_genes','powerlawGeneCS_Distance','GeneCS_MaxABC','GeneCS_FMOverlapEnriched','GeneCS_Distance']
fc = [c for c in fc if c in e.columns]
for c in ['AnyCoding','AnySpliceSite','AnyPromoter','IsClosestGeneToBestSNP']: e[c] = e[c].astype(str).str.upper().eq('TRUE').astype(int); fc.append(c)
X = e[fc].apply(pd.to_numeric, errors="coerce").astype(float); X = X.fillna(X.median()); e[fc] = X
tg = e[e.y==1].groupby("CredibleSet").TargetGene.first(); sz = e.groupby("CredibleSet").size()
v = e[e.CredibleSet.isin([c for c in tg.index if sz[c]>=3])].reset_index(drop=True)
def eo(scheme):
    p = np.zeros(len(v))
    if scheme == "LOTO":
        parts = [(v.Disease==t).values for t in v.Disease.unique()]
    else:
        key = v.CredibleSet if scheme=="LOLO" else v.CredibleSet.map(tg)
        fo = kfold_assign(np.array(sorted(key.unique())), 5, 42); parts = [(key.map(fo)==k).values for k in range(5)]
    for te in parts:
        p[te] = xgb.XGBClassifier(n_estimators=100,max_depth=3,learning_rate=0.1,random_state=42,n_jobs=4,verbosity=0).fit(v.loc[~te,fc].values, v.loc[~te,"y"].values).predict_proba(v.loc[te,fc].values)[:,1]
    return pd.Series(p)
eg = {k: metrics(v, eo(k), "CredibleSet") for k in ["LOLO","LOGO","LOTO"]}
eg["delta_LOLO_minus_LOGO"] = {m: round(100*(eg["LOLO"][m]-eg["LOGO"][m]),2) for m in eg["LOLO"]}
eg["delta_LOTO_minus_LOGO"] = {m: round(100*(eg["LOTO"][m]-eg["LOGO"][m]),2) for m in eg["LOTO"]}
out["E2G_v91_protocol"] = eg
json.dump(out, open("<audit copy of the repository>/audit_out/a12_auprc_vs_top1.json","w"), indent=1)
print(json.dumps(out, indent=1))
