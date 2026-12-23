"""v156_02 — error rate, repeat rate and cS2G overstatement by secretion stratum (definitions in v156_lib), each set alone and both pooled (PRIMARY). Difference not secreted minus secreted with paired draws of one bootstrap over all signals
(v136_05.Boot, 5,000 replicates, each gene weight 1 within the rows of a quantity). Words fixed before running (forecast.json). Also the estimates reweighted to the GWAS-locus gene mix (secreted share from counts.json).
Writes results/v156_secreted/analysis.json.
Run: RUN_LOG_DIR=logs/v156 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v156_02_analysis .venv/bin/python code/4_consequences/v156_secreted/v156_02_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v156_lib as S  # noqa: E402

A = S.A


def w_over(q):
    return "the overstatement holds in this stratum" if q["ci95"][0] > 0 else "the overstatement is not shown in this stratum"


def w_diff(q, m):
    lo, hi = q["ci95"]; return "the strata differ" if lo > 0 or hi < 0 else f"no difference of {m:g} points or more between the strata" if lo >= -m and hi <= m else "undecided"


def selftest():
    q = lambda a, b: {"est": (a + b) / 2, "ci95": [a, b]}  # noqa: E731
    assert w_over(q(.1, 4)).endswith("holds in this stratum") and w_over(q(-.1, 4)).endswith("not shown in this stratum")
    assert [w_diff(q(*x), 3.3) for x in ((.2, 5), (-3, 3), (-4, 2))] == ["the strata differ", "no difference of 3.3 points or more between the strata", "undecided"]; print("words: self-test passed")


def block(X, O, p):
    X = X.reset_index(drop=True); B = A.Boot(X); sec, non = (X.stratum == "secreted").to_numpy(), (X.stratum == "not secreted").to_numpy(); wr, one, same = X.wrong.to_numpy(), X.o_one.to_numpy(), X.o_same.to_numpy(); o = {}
    for nm, v, k, m in (("error rate, %", wr, np.ones(len(X), bool), 10), ("repeat rate where GTEx is wrong and the others name one gene, %", same, wr & one, 10), ("cS2G overstatement, points", O, np.ones(len(X), bool), 3.3)):
        a, b = B.m(v, k & sec), B.m(v, k & non); r = {"rows (secreted, not secreted)": [int((k & sec).sum()), int((k & non).sum())], "secreted": A.ci(a), "not secreted": A.ci(b), "difference (not secreted - secreted)": A.ci(b - a)}
        r["word for the difference"] = w_diff(r["difference (not secreted - secreted)"], m); r["reweighted to the GWAS-locus gene mix"] = A.ci(p * a + (1 - p) * b); r["all signals"] = A.ci(B.m(v, k))
        if nm.startswith("cS2G"):
            r["word, secreted"], r["word, not secreted"] = w_over(r["secreted"]), w_over(r["not secreted"])
        o[nm] = r
    return o


def main():
    selftest(); H = S.hpa(); P, O = S.both(H); p = json.load(open(S.OUT / "counts.json"))["GWAS-locus gene mix"]["secreted share"]; res = {"GWAS-locus secreted share": p}
    for nm in (*S.SETS, "pooled"):
        k = np.ones(len(P), bool) if nm == "pooled" else (P.set == nm).to_numpy(); X = P[k].copy()
        if nm != "pooled":
            X["gene"], X["block"] = X.gene_set, X.block_set
        res[nm] = block(X, O[k], p); print(nm, json.dumps({q: {x: y for x, y in v.items() if x.startswith(("word", "difference"))} for q, v in res[nm].items()}), flush=True)
    c = res["pooled"]["cS2G overstatement, points"]; res["decision"] = {"overstatement, not secreted": c["word, not secreted"], "overstatement, secreted": c["word, secreted"], "difference": c["word for the difference"], "error rate difference": res["pooled"]["error rate, %"]["word for the difference"]}
    json.dump(res, open(S.OUT / "analysis.json", "w"), indent=1); print(json.dumps(res["decision"], indent=1)); print("finished")


if __name__ == "__main__":
    main()
