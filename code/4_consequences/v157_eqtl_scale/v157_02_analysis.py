"""v157_02 — error rate and repeat rate of single calls by eQTL map size (blood/immune bulk datasets, tercile bins of v157_01), and single-cell against bulk. Rows = (dataset, signal) single calls; each encoding gene weight 1
within the rows of a quantity (so a gene called by many datasets counts once); blocks of signals (1 Mb, both sets pooled) resampled with v136_05.Boot (5,000 replicates); differences with paired draws.
PRIMARY: error rate, large minus small, both sets pooled. Also middle minus small; the same restricted to signals with a single call in every bin; repeat rate of wrong GTEx calls (GTEx datasets left out); single-cell minus bulk
(blood/immune) and OneK1K minus bulk; each set alone; a per-dataset table (descriptive: gene-weighted error rate per dataset and the Spearman correlation with sample size over datasets with at least 30 single calls; no word).
Words fixed before running (forecast.json). Writes results/v157_eqtl_scale/analysis.json.
Run: RUN_LOG_DIR=logs/v157 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v157_02_analysis .venv/bin/python code/4_consequences/v157_eqtl_scale/v157_02_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v157_lib as L  # noqa: E402

A = L.A


def word(q, kind):
    lo, hi = q["ci95"]; less, more = {"err": ("larger maps err less", "larger maps err more"), "rep": ("larger maps repeat GTEx errors less", "larger maps repeat GTEx errors more"), "sc": ("single-cell maps err less", "single-cell maps err more")}[kind]
    return less if hi < 0 else more if lo > 0 else "no detectable change" if lo >= -10 and hi <= 10 else "undecided"


def selftest():
    q = lambda a, b: {"est": (a + b) / 2, "ci95": [a, b]}  # noqa: E731
    assert [word(q(*x), "err") for x in ((-5, -1), (1, 4), (-4, 6), (-12, 3))] == ["larger maps err less", "larger maps err more", "no detectable change", "undecided"]; print("words: self-test passed")


def block(D):
    D = D.reset_index(drop=True); B = A.Boot(D); wr = D.wrong.to_numpy(); bn = D.bin.to_numpy(); o = {"rows": len(D)}
    m = {b: B.m(wr, bn == b) for b in ("small", "middle", "large")}; o["error rate, %"] = {b: A.ci(v) for b, v in m.items()}
    o["PRIMARY: error rate, large - small"] = q = A.ci(m["large"] - m["small"]); q["word"] = word(q, "err"); o["error rate, middle - small"] = q = A.ci(m["middle"] - m["small"]); q["word"] = word(q, "err")
    per = D[bn != ""].groupby(["set", "studyLocusId"]).bin.nunique(); allb = pd.MultiIndex.from_frame(D[["set", "studyLocusId"]]).isin(per.index[per == 3]); mr = {b: B.m(wr, (bn == b) & allb) for b in ("small", "large")}
    o["restricted to signals with a single call in every bin"] = {"signals": int((per == 3).sum()), "error rate, small": A.ci(mr["small"]), "error rate, large": A.ci(mr["large"]), "large - small": A.ci(mr["large"] - mr["small"])}; o["restricted to signals with a single call in every bin"]["word"] = word(o["restricted to signals with a single call in every bin"]["large - small"], "err")
    rk = D.gtex_wrong.to_numpy() & (D.projectId != "GTEx").to_numpy(); sm = D.same_as_gtex.to_numpy(); mp = {b: B.m(sm, rk & (bn == b)) for b in ("small", "middle", "large")}; o["repeat rate of wrong GTEx calls, %"] = {b: A.ci(v) for b, v in mp.items()}; o["repeat rate, large - small"] = q = A.ci(mp["large"] - mp["small"]); q["word"] = word(q, "rep")
    bi = D.blood_immune.fillna(False).astype(bool).to_numpy(); bulk, sc, ok = bi & (D.study_type == "bulk").to_numpy(), bi & (D.study_type == "single-cell").to_numpy(), bi & (D.projectId == "OneK1K").to_numpy(); eb, es, eo = B.m(wr, bulk), B.m(wr, sc), B.m(wr, ok)
    o["error rate, blood/immune bulk / single-cell / OneK1K, %"] = [A.ci(eb), A.ci(es), A.ci(eo)]; o["single-cell - bulk"] = q = A.ci(es - eb); q["word"] = word(q, "sc"); o["OneK1K - bulk"] = q = A.ci(eo - eb); q["word"] = word(q, "sc"); return o


def main():
    selftest(); D = pd.read_parquet(L.OUT / "calls.parquet"); D = D[D.single].reset_index(drop=True); res = {"PRIMARY: both sets pooled": block(D)}
    for s in L.SETS:
        X = D[D.set == s].copy(); X["gene"], X["block"] = X.gene_set, X.block_set; res[s] = block(X)
    b = D[D.bin != ""].groupby(["dataset", "gene"]).agg(n=("n", "first"), w=("wrong", "mean")).reset_index(); t = b.groupby("dataset").agg(n=("n", "first"), single_call_genes=("gene", "size"), error_rate_pct=("w", lambda v: 100 * float(v.mean()))).reset_index().sort_values("n")
    big = t[t.single_call_genes >= 30]; res["per dataset (blood/immune bulk; gene-weighted error rate; descriptive)"] = {"rows": t.to_dict("records"), "Spearman rho, sample size vs error rate (datasets with >= 30 single-call genes)": float(big.n.rank().corr(big.error_rate_pct.rank())), "datasets in the correlation": int(len(big))}
    p = res["PRIMARY: both sets pooled"]; res["decision"] = {"error rate, large - small": p["PRIMARY: error rate, large - small"]["word"], "restricted": p["restricted to signals with a single call in every bin"]["word"], "repeat": p["repeat rate, large - small"]["word"], "single-cell - bulk": p["single-cell - bulk"]["word"], "OneK1K - bulk": p["OneK1K - bulk"]["word"]}
    json.dump(res, open(L.OUT / "analysis.json", "w"), indent=1); print(json.dumps(res["decision"], indent=1)); print("finished")


if __name__ == "__main__":
    main()
