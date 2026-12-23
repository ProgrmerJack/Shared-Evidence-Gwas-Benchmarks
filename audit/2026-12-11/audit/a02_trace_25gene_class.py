"""Trace provenance of the hard-coded 25-gene 'disagreement subset' (v28 list)."""
import pandas as pd, numpy as np
R25=['CTR9','LARP1','EEF2','EED','ZFP36L2','GATA2','CBFB','PRKAA1','ARNT','NCOR1','MEIS1','IKZF1','CDK6','RUNX1','ATP2B4','KLF1','FLI1','NFE2','ALDH2','HMBS','NFE2L2','SH2B3','SMAD5','JAK2','FGFR3']
b=pd.read_csv("results/00_intermediates/revision_v3/benchmark_with_abc.tsv",sep="\t")
lab=b[b.label.isin(["positive","negative"])]
loci=[l for l,g in lab.groupby("locus_id") if (g.label=="positive").any() and (g.label=="negative").any()]
res={}
for score in ["XGB_score_max","XGB_score_mean","FLAMES_composite","ABC_score"]:
    resc=[]
    for lid in loci:
        g=lab[lab.locus_id==lid]
        pos=g[g.label=="positive"].iloc[0].gene_name
        dpick=g.loc[g.distance_to_cs_center.abs().idxmin(),"gene_name"]
        s=g[g[score].notna()]
        if len(s)==0: continue
        xpick=s.loc[s[score].idxmax(),"gene_name"]
        if xpick==pos and dpick!=pos: resc.append(pos)
    S=set(resc); res[score]=S
    print(f"{score}: rescued unique genes={len(S)} overlap with 25-list={len(S&set(R25))}  missing={sorted(set(R25)-S)}")

# Candidate origin 2: legacy s19 ANALYSIS 7 -- in-sample (no CV) GBM on PoPS+MAGMA+ABC, rescue = ensemble right & distance wrong
from sklearn.ensemble import GradientBoostingClassifier
L=lab.copy(); L["y"]=(L.label=="positive").astype(int)
F=['PoPS_Score','MAGMA_Z','ABC_score']
for f in F: L[f]=pd.to_numeric(L[f],errors="coerce").fillna(0)
clf=GradientBoostingClassifier(n_estimators=50,max_depth=3,learning_rate=0.1,random_state=42).fit(L[F],L.y)
resc=[]
for lid,g in L.groupby("locus_id",sort=False):
    if g.y.sum()==0: continue
    e=g.iloc[clf.predict_proba(g[F])[:,1].argmax()]; d=g.iloc[g.distance_score.values.argmax()]
    if e.y==1 and d.y!=1: resc.append(e.gene_name)
S=set(resc)
print(f"s19 in-sample GBM(PoPS,MAGMA,ABC): rescue loci={len(resc)} unique genes={len(S)} overlap with 25-list={len(S&set(R25))} missing={sorted(set(R25)-S)} extra={sorted(S-set(R25))}")

# Are the 25 genes positives in the current 381-locus benchmark at all?
P=set(lab[lab.label=="positive"].gene_name); N=set(lab[lab.label=="negative"].gene_name); A=set(b.gene_name)
print("25-list in benchmark positives:", len(set(R25)&P), " negatives:", sorted(set(R25)&N), " absent from benchmark entirely:", sorted(set(R25)-A), " present but unlabeled:", sorted((set(R25)&A)-P-N))
