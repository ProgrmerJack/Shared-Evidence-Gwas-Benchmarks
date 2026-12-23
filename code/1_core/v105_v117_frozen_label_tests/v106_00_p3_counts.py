"""v106_00 — P3 inputs before registration (Amendment 10; counts and model predictions only, no agreement computed):
per pair of label sources, loci where both call exactly one gene (co-covered), the independent-pick null (mean 1/n_candidates)
and the single-shared-causal-gene prediction mean(q_s q_t + (1-q_s)(1-q_t)/(n-1)) with q_s = min(1, r_s/theta), r_s = the
source's registered B IPW nearest-TSS rate, theta = max r_s over eligible sources without a positivity violation.
Writes results/v106/p3_counts.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v106/ (F22, F24); amendments named in its code: Amendment 10, Amendment 13, Amendment 9, Amendment 11.
  Inputs from earlier results (paths written in this file or its imports): v102.
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v106_00_p3_counts.py  (logged runtime 1 s, logs/A21/v106_00.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v106_00_p3_counts.py
End of reproduction notes.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v106"
SRC = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"]


def load(u):
    L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet")
    c = pd.read_parquet(REPO / f"results/v102/coloc_calls_{u}.parquet")
    L = L.merge(c, on="studyLocusId", how="left")
    L["call_pqtl_coloc"] = L.call_pqtl_coloc.apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    return L


def qs(u):
    B = json.load(open(REPO / f"results/v102/B_{u}.json"))
    r = {s: B["sources"][s]["nearest1_ipw"]["est"] for s in SRC if "nearest1_ipw" in B["sources"][s]}
    ok = [s for s in B["eligible_sources"] if not B["positivity"][s]["positivity_violated"]]
    theta = max(r[s] for s in ok)
    se = {s: B["sources"][s]["nearest1_ipw"]["se"] for s in r}
    return {s: min(1.0, v / theta) for s, v in r.items()}, theta, r, se, ok


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for u in ("UKB", "FinnGen"):
        L = load(u)
        q, theta, r, se, ok = qs(u)
        one = {s: (L[f"call_{s}"].str.len() == 1).to_numpy() for s in SRC}
        n = L.n_candidates.to_numpy(float)
        pairs = {}
        for a, b in itertools.combinations(SRC, 2):
            m = one[a] & one[b]
            if m.sum() == 0:
                continue
            nn = n[m]
            null = float(np.mean(1 / nn))
            pred = float(np.mean(q[a] * q[b] + (1 - q[a]) * (1 - q[b]) / np.maximum(nn - 1, 1))) if a in q and b in q else None
            pairs[f"{a}|{b}"] = {"n_cocovered": int(m.sum()), "null_independent": round(null, 4),
                                 "pred_single_causal": round(pred, 4) if pred is not None else None}
        res[u] = {"theta": theta, "q": q, "r": r, "se_r": se, "positivity_ok": ok, "pairs": pairs}
    json.dump(res, open(OUT / "p3_counts.json", "w"), indent=1)
    for u in res:
        print(u, "theta", round(res[u]["theta"], 3), {k: round(v, 3) for k, v in res[u]["q"].items()})
        for k, v in res[u]["pairs"].items():
            print("  ", k, v)


if __name__ == "__main__":
    main()
