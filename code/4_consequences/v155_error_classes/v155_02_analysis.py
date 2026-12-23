"""v155_02 — repeat rates of the wrong single GTEx calls per error class (classes of v155_01, rules in v155_lib). Per set and pooled, per class: (i) where the other cohorts name exactly one gene, share naming the same wrong gene;
(ii) over all wrong calls of the class, share where the others name the called gene alone or among several. Contrasts of (i), paired draws: class c minus class e (the two classes with most denominators; class e is low partly by
construction, see forecast.json) and class c minus classes a and b together (fixed before any repeat rate). Words: 'repeat rates differ between the classes' if the interval of the difference excludes 0; 'no difference of 20 points
or more between the classes' if it lies within -20 to +20; otherwise 'undecided'. Each gene weight 1 within the rows of a quantity; v136_05.Boot (5,000 replicates). Writes results/v155_error_classes/analysis.json.
Run: RUN_LOG_DIR=logs/v155 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v155_02_analysis .venv/bin/python code/4_consequences/v155_error_classes/v155_02_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v155_lib as L  # noqa: E402

A = L.A; MIN = 15


def word(q):
    lo, hi = q["ci95"]; return "repeat rates differ between the classes" if lo > 0 or hi < 0 else "no difference of 20 points or more between the classes" if lo >= -20 and hi <= 20 else "undecided"


def block(D):
    D = D.reset_index(drop=True); B = A.Boot(D); one, same, has = D.o_one.to_numpy(), D.o_same_alone.to_numpy(), D.o_has.to_numpy(); o = {"wrong calls": len(D), "all classes: (i) same wrong gene where the others name one gene": A.ci(B.m(same, one)), "all classes: (ii) the others name the called gene": A.ci(B.m(has)), "classes": {}}
    for c, nm in L.CLASSES.items():
        k = (D.cls == c).to_numpy(); r = {"label": nm, "calls": int(k.sum()), "others name one gene": int((k & one).sum())}
        if (k & one).sum() >= MIN:
            r["(i) same wrong gene where the others name one gene, %"] = A.ci(B.m(same, k & one))
        if k.sum() >= MIN:
            r["(ii) the others name the called gene, %"] = A.ci(B.m(has, k)); r["others silent, %"] = A.ci(B.m(D.o_silent.to_numpy(), k))
        o["classes"][c] = r
    for nm, g1, g2 in (("class c minus class e", "c", "e"), ("class c minus classes a and b", "c", "ab")):
        k1, k2 = D.cls.isin(list(g1)).to_numpy() & one, D.cls.isin(list(g2)).to_numpy() & one
        if k1.sum() >= MIN and k2.sum() >= MIN:
            q = A.ci(B.m(same, k1) - B.m(same, k2)); o[nm] = {"rows": [int(k1.sum()), int(k2.sum())], "difference of (i), points": q, "word": word(q)}
    return o


def selftest():
    q = lambda a, b: {"est": (a + b) / 2, "ci95": [a, b]}  # noqa: E731
    assert [word(q(*x)) for x in ((1, 30), (-40, -2), (-10, 15), (-25, 10))] == ["repeat rates differ between the classes"] * 2 + ["no difference of 20 points or more between the classes", "undecided"]; print("words: self-test passed")


def main():
    selftest(); P = pd.read_parquet(L.OUT / "classes.parquet"); res = {}
    for s in L.SETS:
        D = P[P.set == s].copy(); D["block"], D["gene"] = D.block_set, D.gene_set; res[s] = block(D); print(s, json.dumps({k: v for k, v in res[s].items() if k.startswith("class c")}), flush=True)
    res["pooled"] = block(P); print("pooled", json.dumps({k: v for k, v in res["pooled"].items() if k.startswith("class c")}), flush=True)
    res["decision"] = {k: res["pooled"][k]["word"] for k in ("class c minus class e", "class c minus classes a and b") if k in res["pooled"]}; json.dump(res, open(L.OUT / "analysis.json", "w"), indent=1); print("finished")


if __name__ == "__main__":
    main()
