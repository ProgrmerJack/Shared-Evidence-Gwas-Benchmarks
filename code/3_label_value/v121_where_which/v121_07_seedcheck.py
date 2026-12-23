"""v121_07 — ten other bootstrap seeds for the three registered decisions of Amendment 28 (post hoc). Writes results/v121_where_which/seedcheck.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v121_where_which/ (F37, F38); amendments named in its code: Amendment 28.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v105, v106, v107, v108_l2g_retrain, v112, v116_rs_confirm.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/minikel2024, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target and 5 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v121_where_which/v121_07_seedcheck.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v121/v121_07_seedcheck.py
End of reproduction notes.
"""
import sys,json,collections; sys.dont_write_bytecode=True; sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parent))
import v121_02_analysis as A, numpy as np
D=A.load(); out={}
for s in ("PRIMARY new outcomes","burcri","POOLED new + burcri"):
    x,m,conf=A.view(D,s); cl=A.clus(x,conf); keep=[c for c in conf if c in ("geo",m)]; Y,C=A.arrays(x,keep); w=np.ones(len(x)); r=[A.run(Y,C,cl,w,m,nb=5000,seed=7000+i) for i in range(10)]
    out[s]={"words":dict(collections.Counter(q["word"] for q in r)),"D_lower":[min(q["D_fair"]["ci95"][0] for q in r),max(q["D_fair"]["ci95"][0] for q in r)]}
json.dump(out,open(A.OUT/'seedcheck.json','w'),indent=1); print(json.dumps(out,indent=1))
