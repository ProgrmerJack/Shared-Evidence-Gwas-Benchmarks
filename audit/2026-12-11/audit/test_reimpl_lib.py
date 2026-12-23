"""Boundary-case and wrong-input checks for the audit re-implementation helpers."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "<audit copy of the repository>/audit")
from reimpl_lib import wilson, mcnemar_exact, top1, kfold_assign, connected_gene_components
from sklearn.model_selection import KFold
from scipy import stats
ok = True
def check(name, cond):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name)
# 1. fold assignment equals sklearn KFold(shuffle=True) for several n and seeds (re-derivation a second way)
for n in [5, 7, 170, 381, 1000]:
    for seed in [0, 42]:
        g = np.array([f"g{i:04d}" for i in range(n)])
        mine = kfold_assign(g, 5, seed)
        sk = {}
        for k, (_, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(g)):
            for i in te: sk[g[i]] = k
        check(f"kfold_assign==sklearn n={n} seed={seed}", mine == sk)
# 2. McNemar: boundaries and agreement with scipy binomtest
check("mcnemar b=c=0 -> 1", mcnemar_exact(0, 0) == 1.0)
check("mcnemar 79/19 == binomtest", abs(mcnemar_exact(79, 19) - stats.binomtest(19, 98, 0.5).pvalue) < 1e-15)
check("mcnemar symmetric", mcnemar_exact(5, 30) == mcnemar_exact(30, 5))
try: mcnemar_exact(-1, 3); check("mcnemar rejects negative", False)
except ValueError: check("mcnemar rejects negative", True)
# 3. Wilson: boundary k=0, k=n; wrong input
lo, hi = wilson(0, 10); check("wilson k=0 lower==0", abs(lo) < 1e-12 and hi > 0)
lo, hi = wilson(10, 10); check("wilson k=n upper==1", abs(hi - 1) < 1e-12)
lo, hi = wilson(242, 381); check("wilson 242/381 = [0.5857,0.6819]", round(lo, 4) == 0.5857 and round(hi, 4) == 0.6819)
for bad in [(5, 0), (11, 10), (-1, 10)]:
    try: wilson(*bad); check(f"wilson rejects {bad}", False)
    except ValueError: check(f"wilson rejects {bad}", True)
# 4. top1: ties handled explicitly; locus without positive rejected; NaN scores rejected
fr = pd.DataFrame({"locus": ["A", "A", "A", "B", "B"], "y": [1, 0, 0, 0, 1], "s": [0.9, 0.9, 0.1, 0.2, 0.8]})
c, t, e = top1(fr, "s"); check("top1 tie -> expected 0.5, tie count 2", c["A"] == 0.5 and t["A"] == 2 and c["B"] == 1.0)
try: top1(pd.DataFrame({"locus": ["A", "A"], "y": [0, 0], "s": [1, 2]}), "s"); check("top1 rejects no-positive locus", False)
except ValueError: check("top1 rejects no-positive locus", True)
try: top1(pd.DataFrame({"locus": ["A", "A"], "y": [1, 0], "s": [np.nan, 2]}), "s"); check("top1 rejects NaN", False)
except ValueError: check("top1 rejects NaN", True)
# 5. connected components: genes co-positive at a locus are merged, transitively
fr = pd.DataFrame({"locus": ["L1", "L1", "L2", "L2", "L3", "L4"], "gene": ["a", "b", "b", "c", "d", "e"], "y": [1, 1, 1, 1, 1, 0]})
gc, lc = connected_gene_components(fr)
check("components merge a-b-c", gc["a"] == gc["b"] == gc["c"] and gc["d"] != gc["a"] and lc["L1"] == lc["L2"])
check("negative-only gene not a component", "e" not in gc)
print("ALL_OK" if ok else "SOME_FAILED"); sys.exit(0 if ok else 1)
