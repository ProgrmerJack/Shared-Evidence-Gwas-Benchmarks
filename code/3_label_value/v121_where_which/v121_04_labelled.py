"""v121_04 — confound check, no pick is compared with a label: does a locus carry a burden or CRISPRi label more often when confidence is high?
All v112 loci with a pick; deciles of the geometry share and of the released L2G 25.12 score. Writes results/v121_where_which/labelled_by_decile.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v121_where_which/ (F37, F38); amendments named in its code: Amendment 28.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12_study/study.parquet and 2 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v121_where_which/v121_04_labelled.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v121/v121_04_labelled.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v121_01_build as B  # noqa: E402  (also sets the paths of the shared modules)
import pyarrow.parquet as pq  # noqa: E402

L = pd.read_parquet(R / "results/v112/loci.parquet", columns=["studyLocusId", "chromosome", "position", "call_burden", "call_crispri", "n_candidates"]); G = B.genes_pc(); by = {c: g.sort_values("tss").reset_index(drop=True) for c, g in G.groupby("chrom")}; gm = {}
for c, p in L[["chromosome", "position"]].drop_duplicates().itertuples(index=False):
    g = B.geometry(by, c, int(p)); gm[(c, p)] = g["geo"] if g else 0.0
L["geo"] = [gm[k] for k in zip(L.chromosome, L.position)]; ids = set(L.studyLocusId); mx = {}
import glob  # noqa: E402
for f in sorted(glob.glob(str(B.OT / "*.parquet"))):
    t = pq.read_table(f, columns=["studyLocusId", "score"]).to_pandas(); t = t[t.studyLocusId.isin(ids)].groupby("studyLocusId").score.max(); mx.update(t.to_dict())
L["l2g"] = L.studyLocusId.map(mx).fillna(0.0); out = {"loci": len(L)}
for lab in ("call_burden", "call_crispri"):
    L[lab] = L[lab].str.len() == 1; out[lab] = {"overall": round(float(L[lab].mean()), 4), **{c: L.groupby(pd.qcut(L[c].rank(method="first"), 10, labels=False))[lab].mean().round(4).tolist() for c in ("geo", "l2g")}}
out["spearman_geo_l2g"] = round(float(L.geo.corr(L.l2g, method="spearman")), 3)
json.dump(out, open(R / "results/v121_where_which/labelled_by_decile.json", "w"), indent=1); print(json.dumps(out, indent=1))
