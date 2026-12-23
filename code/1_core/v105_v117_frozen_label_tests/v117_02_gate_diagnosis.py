"""v117_02 — diagnosis of the failed P1 validation gate (Amendment 9: "else stop and diagnose"). No label and no method accuracy is read.
(1) Is each recomputed score closest to its own trait's published score (rules out swapped traits)? Correlation of every recomputed
trait with every benchmark trait over that benchmark trait's genes. (2) Uncertainty of the registered statistic: the median r, with a
bootstrap over genes within each trait. Writes results/v117_pops/gate_diagnosis.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v117_pops/ (F24); amendments named in its code: Amendment 14, Amendment 15, Amendment 9.
  Inputs from earlier results (paths written in this file or its imports): v106.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv.
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v117_02_gate_diagnosis.py  (logged runtime 1 s, logs/v117/v117_02_diag.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v117_02_gate_diagnosis.py
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]


def main():
    V = json.load(open(REPO / "results/v106/p1.json"))["validation"]["traits"]
    e = pd.read_csv(REPO / "Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv", sep="\t", low_memory=False, usecols=["Disease", "TargetGene", "POPS.Score"]).dropna()
    a = pd.read_csv(REPO / "tools/pops/example/data/utils/gene_annot_jun10.txt", sep="\t"); a = a[~a.NAME.duplicated(keep=False)].set_index("NAME").ENSGID
    S = {t: pd.read_csv(REPO / f"results/v106/pops/{v['efo']}/pops.preds", sep="\t").set_index("ENSGID").PoPS_Score for t, v in V.items()}; X = {}; B = {}
    for t in V:
        b = e[e.Disease == t]; n = b.groupby("TargetGene")["POPS.Score"].nunique(); b = b[b.TargetGene.isin(n.index[n == 1])].drop_duplicates("TargetGene"); b = b.assign(g=b.TargetGene.map(a)).dropna(subset=["g"]); b = b[b.g.isin(S[t].index)]
        X[t] = {u: float(np.corrcoef(b["POPS.Score"], S[u].loc[b.g])[0, 1]) for u in V}; B[t] = np.column_stack([b["POPS.Score"], S[t].loc[b.g]])
    if any(abs(X[t][t] - V[t]["pearson_r"]) > 1e-3 for t in V):
        raise RuntimeError("stored correlations not reproduced")
    rng = np.random.default_rng(20261250); m = [np.median([np.corrcoef(z[rng.integers(0, len(z), len(z))].T)[0, 1] for z in B.values()]) for _ in range(2000)]
    out = {"own_trait_is_best_match": {t: max(X[t], key=X[t].get) == t for t in V}, "own_r": {t: round(X[t][t], 3) for t in V}, "best_other": {t: max(((u, round(r, 3)) for u, r in X[t].items() if u != t), key=lambda k: k[1]) for t in V},
           "median_r": float(np.median([X[t][t] for t in V])), "median_r_ci95_over_genes": [float(np.percentile(m, q)) for q in (2.5, 97.5)], "traits_at_or_above_0.75": int(sum(X[t][t] >= 0.75 for t in V))}
    json.dump(out, open(REPO / "results/v117_pops/gate_diagnosis.json", "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
