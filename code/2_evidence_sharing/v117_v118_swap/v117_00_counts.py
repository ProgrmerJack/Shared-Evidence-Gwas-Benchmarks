"""COUNTS ONLY: loci with a call from each of two disjoint studies per QTL modality. No rater is read.

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Former path: scripts/16_v117/v117_00_counts.py
End of reproduction notes.
"""
from pathlib import Path
import sys,glob,gc
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'code/1_core/v100_v104_corrected_pipeline'))
import numpy as np,pandas as pd,pyarrow.dataset as ds,pyarrow.compute as pc
from v100_10_b1_benchmarks import genes_pc
from v101_01_coverage import OT,OTL,pds
import v100_data as D
G=genes_pc().set_index('gene')
st=pds(OT/'study_25.12',['studyId','studyType','projectId','geneId']); st=st[st.studyType.isin(['pqtl','eqtl','sqtl'])&st.geneId.isin(G.index)]
g=st.set_index('studyId').geneId; proj=st.set_index('studyId').projectId; ty=st.set_index('studyId').studyType
L={u:pd.read_parquet(D.REPO/f'results/v102/loci_{u}.parquet',columns=['studyLocusId','locus','candidates','call_burden','call_crispri','call_coding_ind']) for u in('UKB','FinnGen')}
sl=set().union(*[set(x.studyLocusId) for x in L.values()])
parts=[]
for f in sorted(glob.glob(str(OTL/'colocalisation/*.parquet'))):
    d=ds.dataset(f,format='parquet'); b=(pc.field('colocalisationMethod')=='COLOC_PIP_ECAVIAR')&(pc.field('h4')>=.8)
    for a,c in(('leftStudyLocusId','rightStudyLocusId'),('rightStudyLocusId','leftStudyLocusId')):
        t=d.to_table(columns=[a,c],filter=b&pc.field(a).isin(list(sl))).to_pandas(); parts.append(t.rename(columns={a:'sl',c:'q'}))
m=pd.concat(parts,ignore_index=True).drop_duplicates(); del parts; gc.collect(); print('pairs',len(m),flush=True)
q=pds(OT/'credible_set_25.12',['studyLocusId','studyId','chromosome','position'],pc.field('studyLocusId').isin(m.q.unique().tolist())).drop_duplicates('studyLocusId').set_index('studyLocusId')
m['study']=m.q.map(q.studyId); m=m[m.study.isin(g.index)]
m['gene']=m.study.map(g); m['proj']=m.study.map(proj); m['ty']=m.study.map(ty)
cis=(m.q.map(q.chromosome).astype(str).values==m.gene.map(G.chrom).astype(str).values)&((m.q.map(q.position).astype(float)-m.gene.map(G.tss).astype(float)).abs()<=1e6).values
m=m[cis]; m=m[['sl','gene','proj','ty']].drop_duplicates(); m.to_parquet(sys.argv[1])
def sources(t):
    if t=='pqtl': return {'A':['UKB_PPP_EUR'],'B':['Sun_2018']}
    return {'A':['GTEx'],'B':[p for p in m[m.ty==t].proj.unique() if p!='GTEx']}
for u,X in L.items():
    cand=dict(zip(X.studyLocusId,X.candidates.map(set)))
    for t in('pqtl','eqtl','sqtl'):
        s=sources(t); C={}
        for k in 'AB':
            z=m[(m.ty==t)&m.proj.isin(s[k])&m.sl.isin(cand)]; z=z[[y in cand[x] for x,y in zip(z.sl,z.gene)]]
            C[k]=z.groupby('sl').gene.agg(set)
        x=X.assign(A=X.studyLocusId.map(C['A']),B=X.studyLocusId.map(C['B']))
        one=lambda s:s.map(lambda v:isinstance(v,set) and len(v)==1)
        a,b=one(x.A),one(x.B); both=a&b; ag=sum(p==r for p,r in zip(x.A[both],x.B[both]))
        sing=lambda s,i:len({next(iter(v)) for v in s[i]})
        anyb=x.A.notna()&x.B.notna()
        indep=(x.call_burden.map(len)+x.call_crispri.map(len))>0
        print(u,t,f"A-any {x.A.notna().sum()} B-any {x.B.notna().sum()} both-any {anyb.sum()} | A-single {a.sum()} ({sing(x.A,a)} genes) B-single {b.sum()} ({sing(x.B,b)} genes) both-single {both.sum()} ({sing(x.A,both)} genes) agree {ag} | B only {(x.B.notna()&x.A.isna()).sum()} | with burden/CRISPRi: A {(x.A.notna()&indep).sum()} B {(x.B.notna()&indep).sum()}",flush=True)
