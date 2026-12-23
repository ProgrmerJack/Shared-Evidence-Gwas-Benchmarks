"""v156_01 — label-free counts by stratum, the go/no-go and the decidability line; no error rate, repeat rate or gain is computed here.
Per set and pooled, per stratum (secreted / not secreted / not in HPA): single GTEx calls, genes, blocks. Go/no-go (fixed before running): at least 150 blocks
(clusters of genes within 1 Mb, the resampling unit) among the not-secreted single-call signals of the PRIMARY pooled unit. Decidability: half-widths of the cS2G overstatement per stratum from the stored intervals
(F61 1.50 at 1,568 signals; F65 1.79 at 2,221; read from v152 counts.json) scaled by the square root of the signal ratio and pooled by inverse variance (optimistic: ignores shared genes); expected effect in the not-secreted stratum = the stored
overstatement (about 3.3); effect worth a sentence for the difference between strata = 3.3 (the overstatement vanishing in one stratum). Error rate: stored half-width 3.17 at 1,568 (F61, 37.9 [34.7, 41.1]), effect worth a sentence 10 points.
GWAS-locus gene mix: share of secreted genes among the distinct labelled genes of results/v129_true_value/panel.parquet (defined here, before any outcome by stratum).
Writes results/v156_secreted/counts.json.
Run: RUN_LOG_DIR=logs/v156 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v156_01_counts .venv/bin/python code/4_consequences/v156_secreted/v156_01_counts.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v156_lib as S  # noqa: E402

GATE = 150; _ST = json.load(open(S.REPO / "results/v152_second_source/counts.json"))["stored"]; HW = {S.SETS[0]: (_ST["F61"]["half_width"], 1568), S.SETS[1]: (_ST["F65"]["half_width"], 2221)}; EFF, EFF_ERR, HW_ERR = 3.3, 10.0, (3.17, 1568)


def main():
    H = S.hpa(); P, _ = S.both(H); res = {"HPA": {"genes": int(len(H)), "secreted": int(H.secreted.sum())}, "sets": {}}
    for nm in (*S.SETS, "pooled"):
        X = P if nm == "pooled" else P[P.set == nm].assign(gene=lambda d: d.gene_set, block=lambda d: d.block_set); r = {}
        for st in ("secreted", "not secreted", "not in HPA"):
            k = X.stratum == st; r[st] = {"single GTEx calls": int(k.sum()), "genes": int(X.gene[k].nunique()), "blocks": int(X.block[k].nunique())}
        res["sets"][nm] = r
    hw = {}
    for st in ("secreted", "not secreted"):
        h = {s: HW[s][0] * np.sqrt(HW[s][1] / res["sets"][s][st]["single GTEx calls"]) for s in S.SETS}; hw[st] = {**h, "pooled": float(1 / np.sqrt(sum(1 / v ** 2 for v in h.values())))}
    he = {st: HW_ERR[0] * np.sqrt(HW_ERR[1] / res["sets"]["pooled"][st]["single GTEx calls"]) for st in ("secreted", "not secreted")}
    res["decidability"] = {"predicted half-width of the overstatement": hw, "ratio, overstatement in the not-secreted stratum (pooled)": EFF / hw["not secreted"]["pooled"], "ratio, difference between strata (pooled)": EFF / float(np.hypot(hw["secreted"]["pooled"], hw["not secreted"]["pooled"])),
                           "predicted half-width of the error rate (pooled)": he, "ratio, error-rate difference of 10 points": EFF_ERR / float(np.hypot(*he.values()))}
    nb = res["sets"]["pooled"]["not secreted"]["blocks"]; res["go/no-go"] = {"rule": f"at least {GATE} blocks among not-secreted single-call signals (pooled)", "blocks": nb, "go": bool(nb >= GATE)}
    pan = pd.read_parquet(S.REPO / "results/v129_true_value/panel.parquet", columns=["gene"]); g = pd.Index(pan.gene.dropna().unique()); inh = g[g.isin(H.index)]; res["GWAS-locus gene mix"] = {"labelled genes (v129 panel)": int(len(g)), "in HPA": int(len(inh)), "secreted share": float(H.secreted.loc[inh].mean())}
    S.OUT.mkdir(exist_ok=True); json.dump(res, open(S.OUT / "counts.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
