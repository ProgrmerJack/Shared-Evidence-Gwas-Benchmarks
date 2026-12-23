"""v139_01 — Amendment 47: expected half-widths, direction hidden. At every block the arms 'with' and 'without' the evidence are swapped with probability 1/2 before any average is taken; only interval widths and counts of informative loci are printed. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v139_gwas_same_loci/ (F63); amendments named in its code: Amendment 47.
  Run: .venv/bin/python code/4_consequences/v139_gwas_same_loci/v139_01_forecast.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v139/v139_01_forecast.py
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

O = Path(__file__).resolve().parents[3] / "results/v139_gwas_same_loci"; L = pd.read_parquet(O / "loci.parquet").sort_values("id", ignore_index=True); K = pd.read_parquet(O / "cand.parquet"); z = np.load(O / "picks.npz"); g = K.gene.to_numpy(str); near = np.nonzero(K["rank"].to_numpy() == 0)[0]; rng = np.random.default_rng(47); R = {}
CELLS = {"cS2G, GTEx": ("gtex", None), "L2G, eQTL, GTEx call": ("gtex", "no_E"), "L2G, eQTL, other-cohort call": ("eother", "no_E"), "L2G, eQTL": ("eqtl", "no_E"), "L2G, sQTL": ("sqtl", "no_S"), "L2G, pQTL": ("pqtl", "no_P"), "L2G, all QTL": ("any", "no_Q")}; EXP = {"cS2G, GTEx": 3.2, "L2G, eQTL": 2.1, "L2G, sQTL": 3.6}
for nm, (s, a) in CELLS.items():
    k = L[f"call_{s}"].notna().to_numpy(); d = L[k]; y, q = d.gene.to_numpy(str), d[f"call_{s}"].to_numpy(str); w = 1 / d.gene.map(d.gene.value_counts()).to_numpy(float)
    P = [(np.where(z["cS2G|FULL"] < 0, near, z["cS2G|FULL"])[k], np.where(z["cS2G|noGTEX"] < 0, near, z["cS2G|noGTEX"])[k])] if a is None else [(z[f"L2G|FULL|{x}"][k], z[f"L2G|{a}|{x}"][k]) for x in range(101, 121)]
    u, b = np.unique(d.block, return_inverse=True); D = np.mean([((g[f] == q) * 1. - (g[n] == q)) - ((g[f] == y) * 1. - (g[n] == y)) for f, n in P], axis=0); inf = np.mean([f != n for f, n in P], axis=0) * (q != y); H = []
    for _ in range(40):
        x = D * rng.choice([-1, 1], len(u))[b]; A, B = np.bincount(b, w * x), np.bincount(b, w); W = rng.multinomial(len(u), np.ones(len(u)) / len(u), 500); t = 100 * (W @ A) / (W @ B); H.append((np.percentile(t, 97.5) - np.percentile(t, 2.5)) / 2)
    h = float(np.mean(H)); e = EXP.get(nm, 3.0); cap = 100 * float((w * np.abs(D)).sum() / w.sum()); R[nm] = {"loci": int(k.sum()), "genes": int(d.gene.nunique()), "blocks": len(u), "informative loci (pick changes and labels differ, mean over seeds)": round(float(inf.sum()), 1), "informative genes": round(float(sum(inf[d.gene.to_numpy() == v].max() for v in d.gene.unique())), 1), "half-width": round(h, 2), "ceiling (every change goes one way)": round(cap, 2), "ceiling / half-width": round(cap / h, 2), "expected": e, "ratio": round(e / h, 2), "ratio, half": round(e / 2 / h, 2)}
json.dump(R, open(O / "forecast.json", "w"), indent=1); print(pd.DataFrame(R).T.to_string())
