"""v147_03 — Amendment 55, POST HOC (written after the outcome was opened): the recount of v147_01 judged "rests only on QTL-dependent picks" over credible sets
above 0.5 before OR after recalibration; here before is judged over released >= 0.5 only and after over recalibrated >= 0.5 only. Same 26.12 maps
(analysis.json). Writes results/v147_calibration/recount_posthoc.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v147_calibration/ (F71); amendments named in its code: Amendment 55, Amendment 49.
  Inputs from earlier results (paths written in this file or its imports): v141_released_l2g.
  Raw inputs named in this file or its imports: Data/ot_26_12/credible_set, Data/ot_26_12/study.
  Run: .venv/bin/python code/6_remedies/v147_calibration/v147_03_recount_posthoc.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/35_v147/v147_03_recount_posthoc.py
End of reproduction notes.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

R = Path(__file__).resolve().parents[3]; O = R / "results/v147_calibration"; P = R / "results/v141_released_l2g"
m = json.load(open(O / "analysis.json"))["PART 2"]["26.12, map fitted on panel A of Amendment 49 (released scores)"]["map (a, b) of logit(P) = a + b logit(s)"]
lg = lambda s: np.log(np.clip(s, 1e-4, 1 - 1e-4) / (1 - np.clip(s, 1e-4, 1 - 1e-4)))  # noqa: E731
T = pd.read_parquet(P / "tops_2612.parquet", columns=["credibleSetId", "gene_FULL", "score_rel", "gene_noQ"]); T["dq"] = T.gene_noQ != T.gene_FULL; a = np.where(T.dq, m["D"][0], m["I"][0]); b = np.where(T.dq, m["D"][1], m["I"][1]); T["cal"] = 1 / (1 + np.exp(-(a + b * lg(T.score_rel))))
cs = ds.dataset(sorted(glob.glob(str(R / "Data/ot_26_12/credible_set/*.parquet"))), format="parquet").to_table(columns=["id", "studyId"]).to_pandas().rename(columns={"id": "credibleSetId"})
st = ds.dataset(sorted(glob.glob(str(R / "Data/ot_26_12/study/*.parquet"))), format="parquet").to_table(columns=["studyId", "studyType", "diseaseIds"]).to_pandas(); st = st[st.studyType == "gwas"][["studyId", "diseaseIds"]]
T = T.merge(cs, on="credibleSetId").merge(st, on="studyId").explode("diseaseIds").dropna(subset=["diseaseIds"]); out = {}
for nm, col in (("released >= 0.5", "score_rel"), ("recalibrated >= 0.5", "cal")):
    g = T[T[col] >= .5].groupby(["gene_FULL", "diseaseIds"]).dq.all(); out[nm] = {"pairs": len(g), "resting only on QTL-dependent picks": int(g.sum())}
json.dump(out, open(O / "recount_posthoc.json", "w"), indent=1); print(out)
