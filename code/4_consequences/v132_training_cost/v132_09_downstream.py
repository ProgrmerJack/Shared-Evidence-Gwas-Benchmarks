"""v132_09 — DESCRIPTION, not registered (asked for after Amendment 41): for the trained models, at how many GWAS loci does the kind of training label change the named gene, and how often is the named gene a disease gene (labels and loci of code/4_consequences/v134_downstream, approved drug targets and monogenic genes)?
No drug outcome is read. FLOOR = two training runs (other genes, other seed) of the same arm. The monogenic labels are of no kind used for training here; the published training table contains drug targets and monogenic genes (other chromosomes). Intervals: gene clusters, training fixed. Writes results/v132_training_cost/downstream.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v132_training_cost/ (F59, F60); amendments named in its code: Amendment 39, Amendment 38, Amendment 34, Amendment 41.
  Inputs from earlier results (paths written in this file or its imports): v134_downstream.
  Run: .venv/bin/python code/4_consequences/v132_training_cost/v132_09_downstream.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v132/v132_09_downstream.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v132_training_cost"; o = {}
F = pd.read_parquet(REPO / "results/v134_downstream/disease_labels.parquet")
for kind in ("xgb", "logit", "forest", "mlp"):
    if not (OUT / f"picks_all_loci_{kind}_seeds.npz").exists():
        continue
    z = np.load(OUT / f"picks_all_loci_{kind}_seeds.npz", allow_pickle=False); P, a = z["pick"], z["arms"].tolist(); A = {x: P[:, i] for i, x in enumerate(a)}; n = len(P); pair = lambda x, y: 100 * float(np.mean([(A[x][s] != A[y][(s + 1) % n]).mean() for s in range(n)])); q = o[kind] = {"loci": int(P.shape[2]), "training_runs": n, "reach_pct": {"LITTLE / QTL": pair("LITTLE_ALL", "QTL"), "PUBLISHED / QTL": pair("PUBLISHED", "QTL"), "LITTLE / PUBLISHED": pair("LITTLE_ALL", "PUBLISHED"), "floor, two LITTLE runs": pair("LITTLE_ALL", "LITTLE_ALL"), "floor, two QTL runs": pair("QTL", "QTL"), "LITTLE / QTL, no QTL features": pair("LITTLE_ALL_noQ", "QTL_noQ")}}  # noqa: E731
    ix = pd.Series(np.arange(P.shape[2]), index=z["studyLocusId"]); D = F[F.studyLocusId.isin(ix.index)].reset_index(drop=True); i = ix.loc[D.studyLocusId].to_numpy(); g = {x: np.mean([z["gene"][z["start"][i] + A[x][s][i]] == D.gene.to_numpy(str) for s in range(n)], 0) for x in a}; q["disease"] = {}
    for nm, k in {"all": np.ones(len(D), bool), **{str(t): (D.iloc[:, D.columns.get_loc("type") if "type" in D else D.columns.get_loc("set")] == t).to_numpy() for t in D[("type" if "type" in D else "set")].unique()}}.items():
        c = pd.DataFrame({"gene": D.gene[k], **{x: v[k] for x, v in g.items()}}).groupby("gene").mean(); r = np.random.default_rng(6); w = r.multinomial(len(c), np.full(len(c), 1 / len(c)), 4000); e = {"loci": int(k.sum()), "genes": len(c), "right_pct": {x: 100 * float(c[x].mean()) for x in a}}
        for x, y in (("LITTLE_ALL", "QTL"), ("PUBLISHED", "QTL"), ("LITTLE_ALL_noQ", "QTL_noQ")):
            d = (c[x] - c[y]).to_numpy(); e[f"{x} minus {y}"] = {"est": 100 * float(d.mean()), "ci95": [100 * float(v) for v in np.percentile(w @ d / len(c), [2.5, 97.5])]}
        q["disease"][nm] = e
json.dump(o, open(OUT / "downstream.json", "w"), indent=1); print(json.dumps(o, indent=1))
