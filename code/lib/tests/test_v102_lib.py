"""Boundary and wrong-input tests for code/1_core/v100_v104_corrected_pipeline/v102_lib.py. Run: .venv/bin/python code/lib/tests/test_v102_lib.py

Reproduction (see reproduce/manifest.yaml):
  Result: shared helpers (splits, statistics, tests), imported by the stages.
  Imported by other steps; not run on its own.
  Former path: scripts/lib/tests/test_v102_lib.py
End of reproduction notes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))
import v102_lib as V  # noqa: E402

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name)


def raises(name, exc, fn):
    try:
        fn()
    except exc:
        check(name, True); return
    except Exception as e:
        check(f"{name} (got {type(e).__name__})", False); return
    check(name + " (no exception)", False)


c = V.correctness([["A"], ["A", "B"], [], ["C"], ["A"]], ["A", "A", "A", "A", None])
check("correctness: hit=1, tie of 2 = 0.5, no pick = NaN, miss = 0, unlabelled = NaN",
      c[0] == 1 and c[1] == 0.5 and np.isnan(c[2]) and c[3] == 0 and np.isnan(c[4]))
y = np.array([1, 0, 1, 1, np.nan]); lab = np.array([True, True, True, False, True])
est, ess = V.hajek(y, np.full(5, 0.5), lab, cap_q=None)
check("hajek with equal propensities = labelled mean (NaN rater excluded)", abs(est - 2 / 3) < 1e-12 and abs(ess - 3) < 1e-12)
est2, _ = V.hajek(np.array([1.0, 0.0]), np.array([0.1, 0.9]), np.array([True, True]), cap_q=None)
check("hajek up-weights the low-propensity locus", abs(est2 - (10 / (10 + 1 / 0.9))) < 1e-12)
est3, _ = V.hajek(np.array([1.0, 0.0, 0.0]), np.array([0.001, 0.5, 0.5]), np.array([True, True, True]), cap_q=0.5)
check("weight cap at the median limits an extreme weight", est3 < 0.5)
check("hajek with no usable locus returns NaN", np.isnan(V.hajek(np.array([np.nan]), np.array([0.5]), np.array([True]))[0]))
cl = V.gene_clusters([["a", "b"], ["b", "c"], ["d"], [], ["c"]])
check("gene_clusters: transitive merge, empty list alone", cl[0] == cl[1] == cl[4] and cl[2] != cl[0] and cl[3] not in (cl[0], cl[2]))
m = list(V.boot_multiplicities(np.array([0, 0, 1, 2]), 200, 1))
check("bootstrap multiplicities: members of a cluster share counts; clusters drawn per replicate = 3",
      all(x[0] == x[1] for x in m) and all(x[0] + x[2] + x[3] == 3 for x in m))
raises("propensity rejects < 5 labelled loci", ValueError, lambda: V.propensity(np.random.rand(50, 3), np.array([True] * 3 + [False] * 47)))
L = pd.DataFrame({"trait_class": ["a"] * 6, "lead_maf": [0.1, np.nan, 0.2, 0.3, 0.4, 0.5], "d_nearest_tss": [0, 10, 100, 1000, 5, 6],
                  "n_candidates": [1, 2, 3, 4, 5, 6], "gene_density_100kb": [1, 2, 3, 4, 5, 6], "cs_size": [1, 2, 3, 4, 5, 6],
                  "cs_width": [0, 1, 2, 3, 4, 5]})
X = V.features(L)
check("features: missing MAF imputed with indicator, standardized", X.shape[0] == 6 and np.allclose(X.mean(0), 0, atol=1e-9))
bad = L.copy(); bad.loc[0, "d_nearest_tss"] = np.nan
raises("features rejects NaN geometry", ValueError, lambda: V.features(bad))
print("ALL_OK" if ok else "SOME_FAILED"); sys.exit(0 if ok else 1)
