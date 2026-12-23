"""v139_04 — Amendment 47, POST HOC (written after the registered outcome was read): does pQTL evidence carry the primary result, on how many genes does it rest, how narrowly does it pass the 25% condition? No word. Writes results/v139_gwas_same_loci/posthoc.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v139_gwas_same_loci/ (F63); amendments named in its code: Amendment 47.
  Run: .venv/bin/python code/4_consequences/v139_gwas_same_loci/v139_04_posthoc.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v139/v139_04_posthoc.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v139_02_analysis as M  # noqa: E402

D = M.Data(); L = D.L; a = json.load(open(M.O / "analysis.json")); P = a["cells"][M.PRIMARY]["registered"]; R = {"primary, lower end at a share of 25%": P["by coincidental share"]["0.25"]["ci"][0]}; y, gene, bl = L.gene.to_numpy(str), L.gene.to_numpy(), L.block.to_numpy(); k = L.call_any.notna().to_numpy(); p = (L.n_pqtl > 0).to_numpy(); s = lambda r: {x: r[x] for x in ("loci", "genes", "blocks", "A", "B", "O")}  # noqa: E731
R["primary, loci without a pQTL call"], R["primary, loci with a pQTL call"] = s(M.cell(D, "any", "no_Q", k & ~p)), s(M.cell(D, "any", "no_Q", k & p))
q = L.call_any.fillna("").to_numpy(str); O = (D.gains("no_Q", q) - D.gains("no_Q", y)).mean(0); t = pd.DataFrame({"g": gene[k], "o": O[k]}).groupby("g").o.mean().sort_values(); R["genes"] = {"above 0": int((t > 0.05).sum()), "below 0": int((t < -0.05).sum()), "about 0": int((abs(t) <= 0.05).sum())}; R["largest contributors (points)"] = {str(D.L.set_index("gene").index[0] if False else g): round(100 * v / len(t), 2) for g, v in t[::-1].head(8).items()}
for n in (1, 3, 5, 8, 10, 15):
    r = M.cell(D, "any", "no_Q", k & ~np.isin(gene, t.index[::-1][:n]), nb=4000)["O"]; R[f"without the {n} genes that favour us most"] = r
for nm, (s_, arm) in M.CELLS.items():
    if nm in ("L2G, eQTL", "L2G, sQTL"):
        R[f"{nm}, loci without a pQTL call"] = s(M.cell(D, s_, arm, L[f"call_{s_}"].notna().to_numpy() & ~p))
# the two primary-type estimates when each block counts once
w = pd.DataFrame({"b": bl[k], "o": O[k]}).groupby("b").o.mean(); rng = np.random.default_rng(1); x = [w.to_numpy()[rng.integers(len(w), size=len(w))].mean() * 100 for _ in range(5000)]; R["primary, each block once"] = {"est": 100 * float(w.mean()), "ci": [float(np.percentile(x, v)) for v in (2.5, 97.5)], "blocks": len(w)}
json.dump(R, open(M.O / "posthoc.json", "w"), indent=1); f = lambda v: f"{v['est']:+.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"  # noqa: E731
for n, v in R.items():
    print(n, "|", (f(v) if isinstance(v, dict) and "ci" in v else {i: f(j) if isinstance(j, dict) else j for i, j in v.items()} if isinstance(v, dict) else v))
