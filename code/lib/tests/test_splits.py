"""Tests for code/lib/splits.py: multi-positive loci, transitive components, deliberately wrong
inputs, and agreement with the independent audit implementation on the real FinnGen benchmark.
Run: .venv/bin/python code/lib/tests/test_splits.py   (exit 0 = all pass)

Reproduction (see reproduce/manifest.yaml):
  Result: shared helpers (splits, statistics, tests), imported by the stages.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates.
  Former path: scripts/lib/tests/test_splits.py
End of reproduction notes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "audit/2026-12-11/audit"))
from lib.splits import (LeakageError, assert_gene_blocked, gene_components, leak_report, make_folds,  # noqa: E402
                        Fold)
import reimpl_lib  # noqa: E402  (independent audit implementation, read-only)

ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name)


def raises(name, exc, fn):
    try:
        fn()
    except exc:
        check(name, True)
        return
    except Exception as e:  # wrong exception type
        check(f"{name} (got {type(e).__name__}: {e})", False)
        return
    check(name + " (no exception)", False)


# ------------------------------------------------------------------ toy benchmark with multi-positive loci
# L1: a,b positive; L2: b,c positive (-> a,b,c one component, transitively); L3: d positive, a is a
# NEGATIVE candidate there; L4..L9 single positives e..j; L10: e positive again (e recurs).
rows = [("L1", "a", 1), ("L1", "b", 1), ("L1", "x", 0),
        ("L2", "b", 1), ("L2", "c", 1), ("L2", "y", 0),
        ("L3", "d", 1), ("L3", "a", 0),
        ("L4", "e", 1), ("L4", "z", 0), ("L5", "f", 1), ("L5", "x", 0), ("L6", "g", 1), ("L6", "y", 0),
        ("L7", "h", 1), ("L7", "z", 0), ("L8", "i", 1), ("L8", "x", 0), ("L9", "j", 1), ("L9", "c", 0),
        ("L10", "e", 1), ("L10", "w", 0)]
toy = pd.DataFrame(rows, columns=["locus", "gene", "y"])
toy["chrom"] = toy["locus"].map(lambda l: "1" if l in ("L1", "L2", "L3") else "2" if l in ("L4", "L10") else "3")
toy["trait"] = toy["locus"].map(lambda l: "T1" if l in ("L1", "L3", "L5", "L7", "L9") else "T2")

gc, lc = gene_components(toy)
check("components: a,b,c merged transitively", gc["a"] == gc["b"] == gc["c"] == "a")
check("components: L1 and L2 share a component", lc["L1"] == lc["L2"])
check("components: recurring gene e joins L4 and L10", lc["L4"] == lc["L10"] == "e")
check("components: negative-only genes are not components", "x" not in gc and "z" not in gc)
check("components: ids independent of row order",
      gene_components(toy.sample(frac=1, random_state=3).reset_index(drop=True)) == (gc, lc))

for seed in range(20):
    folds = make_folds(toy, "LOGO", seed=seed)
    for f in folds:
        te_loci = set(toy.loc[f.test, "locus"])
        if "L1" in te_loci or "L2" in te_loci:
            if not {"L1", "L2"} <= te_loci:
                check(f"seed {seed}: L1/L2 tested together", False)
            tr_genes = set(toy.loc[f.train, "gene"])
            if tr_genes & {"a", "b", "c"}:
                check(f"seed {seed}: genes a,b,c (incl. a as a negative at L3) absent from training", False)
            if "L9" in set(toy.loc[f.train, "locus"]) and "c" in set(toy.loc[f.train, "gene"]):
                check(f"seed {seed}: c-row of L9 dropped", False)
check("LOGO toy: 20 seeds, multi-positive blocking holds (no FAIL lines above)", ok)

# the old .first() grouping leaks on the toy data: L2 keyed by 'b' would put 'c'... build that fold by hand
first = toy[toy.y == 1].groupby("locus", sort=False)["gene"].first()  # L1->a, L2->b
te = toy["locus"].isin(["L1"]).to_numpy()
tr = (~te) & ~toy["gene"].isin(["a"]).to_numpy()  # old rule: drop only the keyed gene 'a'
raises("assert_gene_blocked rejects the .first() fold (b of L1 still trained at L2)", LeakageError,
       lambda: assert_gene_blocked(toy, tr, te))
rep = leak_report(toy, [Fold("old", tr, te)])
check("leak_report counts the .first() leak", rep["positive_gene_seen_as_positive_in_train"] == 1)

# LOCO / LOTO / LOLO structure
lf = make_folds(toy, "LOCO")
check("LOCO: one fold per chromosome", [f.name for f in lf] == ["LOCO_1", "LOCO_2", "LOCO_3"])
check("LOCO: recurring gene e (same chromosome) never in train when tested",
      leak_report(toy, lf)["positive_gene_seen_as_positive_in_train"] == 0)
lt = make_folds(toy, "LOTO")
check("LOTO: two folds", len(lt) == 2)
check("LOTO does not block gene identity (e recurs across T2 only; a/b/c cross-trait)",
      leak_report(toy, lt)["positive_gene_seen_as_positive_in_train"] > 0)
lo = make_folds(toy, "LOLO", seed=0)
check("LOLO: every locus tested once", sorted(set().union(*[set(toy.loc[f.test, 'locus']) for f in lo])) == sorted(toy.locus.unique()))

# ------------------------------------------------------------------ deliberately wrong inputs
bad = toy.copy(); bad.loc[bad.locus == "L5", "y"] = 0
raises("rejects a locus with no positive", ValueError, lambda: make_folds(bad, "LOGO"))
bad = toy.copy(); bad.loc[0, "gene"] = np.nan
raises("rejects NaN gene", ValueError, lambda: make_folds(bad, "LOLO"))
bad = toy.copy(); bad.loc[0, "y"] = 2
raises("rejects non-0/1 labels", ValueError, lambda: make_folds(bad, "LOLO"))
bad = toy.copy(); bad.loc[0, "chrom"] = "9"
raises("LOCO rejects a locus on two chromosomes", ValueError, lambda: make_folds(bad, "LOCO"))
raises("rejects unknown scheme", ValueError, lambda: make_folds(toy, "LOSO"))
raises("rejects fewer groups than folds", ValueError, lambda: make_folds(toy[toy.locus.isin(["L1", "L2", "L3"])], "LOLO"))
raises("LOTO without trait column", ValueError, lambda: make_folds(toy.drop(columns="trait"), "LOTO"))
dup = pd.concat([toy, toy.iloc[[0]]])
raises("rejects a non-unique index", ValueError, lambda: make_folds(dup, "LOLO"))

# ------------------------------------------------------------------ real FinnGen benchmark vs the audit implementation
D = REPO / "results/00_intermediates"
s = pd.read_csv(D / "benchmark/tables/benchmark_scored.tsv", sep="\t")
f = s[s["label"].isin(["positive", "negative"])].copy()
f["y"] = (f["label"] == "positive").astype(int)
f = f.rename(columns={"locus_id": "locus", "gene_name": "gene", "chromosome": "chrom", "trait_code": "trait"})
f = f[f["locus"].isin(f.loc[f.y == 1, "locus"])].reset_index(drop=True)
gc, lc = gene_components(f)
agc, alc = reimpl_lib.connected_gene_components(f)
part_mine = sorted(sorted(k for k, v in lc.items() if v == c) for c in set(lc.values()))
part_audit = sorted(sorted(k for k, v in alc.items() if v == c) for c in set(alc.values()))
check(f"FinnGen: locus partition into components equals audit ({len(part_mine)} components)", part_mine == part_audit)
check("FinnGen: 381 loci, 117 components", f.locus.nunique() == 381 and len(part_mine) == 117)
for seed in (0, 7, 42):
    lolo = make_folds(f, "LOLO", seed=seed)
    mine = {l: k for k, fo in enumerate(lolo) for l in set(f.loc[fo.test, "locus"])}
    ref = reimpl_lib.kfold_assign(np.array(sorted(f.locus.unique())), 5, seed)
    check(f"FinnGen LOLO seed {seed}: fold assignment equals audit kfold_assign", mine == ref)
    logo = make_folds(f, "LOGO", seed=seed)
    check(f"FinnGen LOGO seed {seed}: strict, no positive gene of a test locus in training",
          leak_report(f, logo)["positive_gene_seen_in_any_train_row"] == 0)
    check(f"FinnGen LOLO seed {seed}: leak present (positive genes of test loci seen as positives in training)",
          leak_report(f, lolo)["positive_gene_seen_as_positive_in_train"] > 100)
# the deposited .first() LOGO (v60/v61 rule) leaks on the real data
kf_first = f[f.y == 1].groupby("locus")["gene"].first().to_dict()
from sklearn.model_selection import KFold
groups = np.sort(list(set(kf_first.values())))
old = []
for _, tei in KFold(5, shuffle=True, random_state=42).split(groups):
    teg = set(groups[tei]); tl = {l for l, g in kf_first.items() if g in teg}
    te = f["locus"].isin(tl).to_numpy(); tr = (~te) & ~f["gene"].isin(teg).to_numpy()
    old.append(Fold("old", tr, te))
r_old = leak_report(f, old)
check(f"FinnGen deposited .first() LOGO leaks ({r_old['positive_gene_seen_as_positive_in_train']} test loci)",
      r_old["positive_gene_seen_as_positive_in_train"] > 0)
lt = make_folds(f, "LOTO")
check("FinnGen LOTO: 4 trait folds", len(lt) == 4)
lc_ = make_folds(f, "LOCO")
check("FinnGen LOCO: no positive gene of a test locus in training (gene on one chromosome)",
      leak_report(f, lc_)["positive_gene_seen_in_any_train_row"] == 0)

print("ALL_OK" if ok else "SOME_FAILED")
sys.exit(0 if ok else 1)
