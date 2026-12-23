"""v141_06 — Amendment 49, Part 2 projection to the whole 26.12 release, ARITHMETIC written after the outcome was opened (registered as a stated model, not
coded before): QTL-dependent picks at released >= 0.5 in the release (label-free, tops_2612) x share of such picks that QTL features make wrong (breaks) or
fix, measured at the A + B panel loci at >= 0.5 (analysis.json, PART 2); Wilson 95% intervals on the shares (rows, not genes: a simplification).
Model: panel loci stand for all GWAS loci. Writes results/v141_released_l2g/projection.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v141_released_l2g/ (F69); amendments named in its code: Amendment 49, Amendment 36.
  Run: .venv/bin/python code/4_consequences/v141_released_l2g/v141_06_projection.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v141/v141_06_projection.py
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

O = Path(__file__).resolve().parents[3] / "results/v141_released_l2g"


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return p, c - h, c + h


T = pd.read_parquet(O / "tops_2612.parquet", columns=["gene_FULL", "score_rel", "gene_noQ"]); n = int(((T.score_rel >= .5) & (T.gene_noQ != T.gene_FULL)).sum())
A = json.load(open(O / "analysis.json"))["2612"]["PART 2"]; b = sum(A[p]["all loci"]["at released >= 0.5: breaks / fixes / dependent"][0] for p in ("A", "B")); f = sum(A[p]["all loci"]["at released >= 0.5: breaks / fixes / dependent"][1] for p in ("A", "B")); d = sum(A[p]["all loci"]["at released >= 0.5: breaks / fixes / dependent"][2] for p in ("A", "B"))
out = {"QTL-dependent picks at released >= 0.5 in 26.12 (credible sets)": n, "panel loci at >= 0.5: breaks, fixes, dependent": [b, f, d]}
for nm, k in (("made wrong by QTL features", b), ("fixed by QTL features", f)):
    p, lo, hi = wilson(k, d); out[nm] = {"share of dependent picks": [round(p, 3), round(lo, 3), round(hi, 3)], "projected credible sets": [round(n * p), round(n * lo), round(n * hi)]}
json.dump(out, open(O / "projection.json", "w"), indent=1); print(json.dumps(out, indent=1))
