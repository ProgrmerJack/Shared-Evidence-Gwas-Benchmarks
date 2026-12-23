"""Tests for code/lib/evalstats.py: re-derivation against sklearn/scipy, ties, boundaries, wrong inputs.
Run: .venv/bin/python code/lib/tests/test_evalstats.py   (exit 0 = all pass)

Reproduction (see reproduce/manifest.yaml):
  Result: shared helpers (splits, statistics, tests), imported by the stages.
  Former path: scripts/lib/tests/test_evalstats.py
End of reproduction notes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code"))
from lib.evalstats import (boot_mean_ci, cluster_boot_weights, mcnemar_exact, mcnemar_expected,  # noqa: E402
                           mde80_paired, per_locus_ap, top1_per_locus, weighted_ap, weighted_auroc, wilson)

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


def raises(name, exc, fn):
    try:
        fn()
    except exc:
        check(name, True); return
    except Exception as e:
        check(f"{name} (got {type(e).__name__})", False); return
    check(name + " (no exception)", False)


# top-1 with ties
fr = pd.DataFrame({"locus": ["A", "A", "A", "B", "B", "C", "C"], "y": [1, 0, 0, 0, 1, 1, 1],
                   "s": [0.9, 0.9, 0.1, 0.2, 0.8, 0.5, 0.5]})
t = top1_per_locus(fr, "s")
check("top1: tie between a positive and a negative -> 0.5", t["A"] == 0.5)
check("top1: unique max -> 1", t["B"] == 1.0)
check("top1: tie between two positives -> 1", t["C"] == 1.0)
raises("top1 rejects NaN scores", ValueError, lambda: top1_per_locus(fr.assign(s=[np.nan] + [1] * 6), "s"))
raises("top1 rejects a locus without positive", ValueError,
       lambda: top1_per_locus(pd.DataFrame({"locus": ["A", "A"], "y": [0, 0], "s": [1, 2]}), "s"))

# AP / AUROC vs sklearn, with ties and with integer weights (= row replication)
rng = np.random.default_rng(0)
for trial in range(5):
    n = 400
    sc = np.round(rng.random(n), 1 + trial % 2)  # coarse rounding -> many ties
    yy = (rng.random(n) < 0.2).astype(float)
    one = np.ones((1, n))
    check(f"AP == sklearn (trial {trial}, ties)", abs(weighted_ap(sc, yy, one)[0] - average_precision_score(yy, sc)) < 1e-12)
    check(f"AUROC == sklearn (trial {trial}, ties)", abs(weighted_auroc(sc, yy, one)[0] - roc_auc_score(yy, sc)) < 1e-12)
    w = rng.integers(0, 4, n).astype(float)
    rep = np.repeat(np.arange(n), w.astype(int))
    check(f"weighted AP == AP on replicated rows (trial {trial})",
          abs(weighted_ap(sc, yy, w[None])[0] - average_precision_score(yy[rep], sc[rep])) < 1e-12)
    check(f"weighted AUROC == sklearn sample_weight (trial {trial})",
          abs(weighted_auroc(sc, yy, w[None])[0] - roc_auc_score(yy, sc, sample_weight=w)) < 1e-12)
raises("AP rejects a resample with no positive weight", ValueError, lambda: weighted_ap(sc, yy, np.zeros((1, n))))

pl = per_locus_ap(pd.DataFrame({"locus": ["A", "A", "A", "B", "B"], "y": [1, 0, 0, 1, 1], "s": [0.1, 0.5, 0.2, 0.3, 0.4]}), "s")
check("per-locus AP: skips all-positive locus, value matches sklearn", list(pl.index) == ["A"] and
      abs(pl["A"] - average_precision_score([1, 0, 0], [0.1, 0.5, 0.2])) < 1e-12)

# McNemar
check("McNemar 79/19 == scipy binomtest", abs(mcnemar_exact(79, 19) - stats.binomtest(19, 98, 0.5).pvalue) < 1e-14)
check("McNemar 0/0 -> 1", mcnemar_exact(0, 0) == 1.0)
raises("McNemar rejects negative counts", ValueError, lambda: mcnemar_exact(-1, 2))
a = np.array([1, 1, 0, 0, 1, 0.5]); b = np.array([0, 1, 1, 0, 0, 0])
m = mcnemar_expected(a, b)
check("McNemar expected counts (with a tie)", m["b10_expected"] == 2.5 and m["b01_expected"] == 1.0)
raises("mcnemar_expected rejects values outside [0,1]", ValueError, lambda: mcnemar_expected([1.2], [0]))

# Wilson boundaries
check("Wilson k=0 lower 0", abs(wilson(0, 10)[0]) < 1e-12)
check("Wilson k=n upper 1", abs(wilson(10, 10)[1] - 1) < 1e-12)
raises("Wilson rejects k>n", ValueError, lambda: wilson(11, 10))

# cluster bootstrap
cl = np.array(["c1", "c1", "c2", "c3", "c3", "c3", "c4"]); strata = np.array([0, 0, 0, 1, 1, 1, 1])
W = cluster_boot_weights(cl, 500, 1, strata=strata)
same = all((W[:, 0] == W[:, 1]).tolist()) and all((W[:, 3] == W[:, 4]).tolist()) and all((W[:, 4] == W[:, 5]).tolist())
check("cluster bootstrap: units of one cluster share weights", same)
# stratum 0 has clusters c1 (2 units), c2 (1 unit): number of drawn clusters = 2 per resample
drawn0 = W[:, 0] + W[:, 2]  # c1 count + c2 count
check("cluster bootstrap: stratum 0 draws exactly 2 clusters", np.all(drawn0 == 2))
drawn1 = W[:, 3] + W[:, 6]
check("cluster bootstrap: stratum 1 draws exactly 2 clusters", np.all(drawn1 == 2))
est, ci = boot_mean_ci(np.full(7, 0.3), W)
check("bootstrap of a constant -> degenerate CI", abs(est - 0.3) < 1e-12 and abs(ci[0] - 0.3) < 1e-12 and abs(ci[1] - 0.3) < 1e-12)
raises("bootstrap rejects NaN", ValueError, lambda: boot_mean_ci(np.r_[np.nan, np.zeros(6)], W))
# coverage sanity: iid units (each its own cluster), mean CI ~ normal CI
v = rng.normal(0, 1, 400)
W2 = cluster_boot_weights(np.arange(400), 4000, 2)
e2, c2 = boot_mean_ci(v, W2)
se = v.std(ddof=1) / np.sqrt(400)
check("bootstrap CI ~ normal CI for iid data (within 15%)", abs((c2[1] - c2[0]) / (2 * 1.96 * se) - 1) < 0.15)
check("MDE80 = 2.8*sd/sqrt(n)", abs(mde80_paired([1, 0, -1, 0]) - 2.8 * np.std([1, 0, -1, 0], ddof=1) / 2) < 1e-12)

print("ALL_OK" if ok else "SOME_FAILED")
sys.exit(0 if ok else 1)
