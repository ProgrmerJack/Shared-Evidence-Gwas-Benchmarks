"""v138_02 — Amendment 46: cS2G picks with and without GTEx at the replication signals (code of v136_02, unchanged), and the same for UKB-PPP and Sun 2018 sets cut to their best variant as ARIC's are, against the stored picks of the full sets.
No pick is compared with a call or an encoding gene. Writes results/v138_replication/{picks_cs2g.npz, gate_picks.json} and cut/.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v138_replication/ (F65); amendments named in its code: Amendment 46, Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v122_second_method, v136_real_errors.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v138_replication/v138_02_picks.py  (logged runtime 32 s, logs/v138/v138_02_picks.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v138/v138_02_picks.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v138_replication"; OLD = REPO / "results/v136_real_errors"; sys.path.insert(0, str(REPO / "code/4_consequences/v136_real_errors"))
import v136_02_picks as P  # noqa: E402

W = OUT / "in_cs2g"; W.mkdir(exist_ok=True); V = pd.read_parquet(OUT / "var_all.parquet").rename(columns={"set": "studyLocusId"}); K = pd.read_parquet(OUT / "cand.parquet"); V[V.studyLocusId.isin(set(K.studyLocusId))].to_parquet(W / "var.parquet", index=False); K.to_parquet(W / "cand.parquet", index=False); P.OUT = W; P.cs2g(P.Cand()); (W / "picks_cs2g.npz").rename(OUT / "picks_cs2g.npz")
C = OUT / "cut"; C.mkdir(exist_ok=True); v = pd.read_parquet(OLD / "var.parquet"); k = pd.read_parquet(OLD / "cand.parquet"); v = v[v.studyLocusId.isin(set(k.studyLocusId))].sort_values("pip", ascending=False).drop_duplicates("studyLocusId"); v = v[v.pip > .5]; v.to_parquet(C / "var.parquet", index=False); k[k.studyLocusId.isin(set(v.studyLocusId))].reset_index(drop=True).to_parquet(C / "cand.parquet", index=False); P.OUT = C; c = P.Cand(); P.cs2g(c); n, o, f = np.load(C / "picks_cs2g.npz"), np.load(OLD / "picks_cs2g.npz"), P.Cand
P.OUT = OLD; full = P.Cand(); ix = np.searchsorted(full.sl, c.sl); g = {}
for a in ("FULL", "noGTEX"):
    x, y = c.K.gene.to_numpy()[n[a]], full.K.gene.to_numpy()[o[a][ix]]; g[a] = round(100 * float((x == y).mean()), 2)
ch0, ch1 = o["FULL"][ix] != o["noGTEX"][ix], n["FULL"] != n["noGTEX"]; D = pd.read_parquet(OLD / "calls.parquet"); D = D[(D.source_e == "gtex") & D.single]; s = np.isin(c.sl, D.studyLocusId); r = {"sets": len(c.sl), "same pick, %": g, "pick changes with GTEx, % (full sets, cut sets)": [round(100 * float(x.mean()), 2) for x in (ch0, ch1)], "the same at loci with a single GTEx call": [round(100 * float(x[s].mean()), 2) for x in (ch0, ch1)], "loci with a single call": int(s.sum())}; json.dump(r, open(OUT / "gate_picks.json", "w"), indent=1); print(json.dumps(r, indent=1))
