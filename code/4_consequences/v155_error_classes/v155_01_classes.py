"""v155_01 — classes of the wrong single GTEx calls (rules of v155_lib, fixed before any repeat rate is computed) and the decidability line. No repeat rate (outcome) is computed here.
Per set and pooled: number of wrong calls per class with gene-weighted shares and block-bootstrap intervals (v136_05.Boot); subcounts; unclassifiable share and the go/no-go (more than 40% unclassifiable -> one sentence, no breakdown);
per class the number of wrong calls where the other cohorts name exactly one gene (denominator of repeat rate (i)) and where they name any gene.
Decidability of the contrast of repeat rate (i) between classes: smallest difference worth a sentence 20 points (a choice, not a stored estimate); half-width per class = stored F62 half-width (71.5 [65.0, 77.9] at 228 loci)
scaled by the square root of 228 / class denominator; half-width of a difference = root sum of squares. Writes results/v155_error_classes/{classes.parquet, counts.json}.
Run: RUN_LOG_DIR=logs/v155 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v155_01_classes .venv/bin/python code/4_consequences/v155_error_classes/v155_01_classes.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v155_lib as L  # noqa: E402

A = L.A; EFFECT = 20.0; F62_HW, F62_N = (77.9 - 65.0) / 2, 228


def summary(D):
    B = A.Boot(D.reset_index(drop=True)); o = {"wrong calls": len(D), "genes": int(D.gene.nunique()), "blocks": int(pd.Series(D.block).nunique()), "classes": {}}
    for c, nm in L.CLASSES.items():
        k = (D.cls == c).to_numpy(); r = {"label": nm, "calls": int(k.sum()), "share, % (gene-weighted)": A.ci(B.m(k)), "others name exactly one gene": int((k & D.o_one).sum()), "others name any gene": int((k & ~D.o_silent).sum())}
        if c == "b":
            r["of which an overlapping GTEx eQTL set exists"] = int((k & D.gtex_overlap).sum())
        if c == "a":
            r["of which the encoding gene has no cis eQTL credible set anywhere in the release"] = int((k & ~D.any_cis_set).sum())
        if c == "c":
            r["distance of the nearest set of the encoding gene, kb (median)"] = float(np.nanmedian(D.d_near_kb[k])) if k.any() else None
        n = r["others name exactly one gene"]; r["predicted half-width of repeat rate (i), points"] = float(F62_HW * np.sqrt(F62_N / n)) if n else None; o["classes"][c] = r
    o["unclassifiable, %"] = 100 * float((D.cls == "d").mean()); o["go (unclassifiable <= 40%)"] = bool(o["unclassifiable, %"] <= 40); return o


def main():
    Ds = []
    for w in (0, 1):
        out, D = L.wrong(w); E = L.eqtl_sets(set(D.truth)); D = L.others(out, L.classify(out, D, E)); D["block_set"] = D.block; D["gene_set"] = D.gene; Ds.append(D); print(L.SETS[w], len(D), D.cls.value_counts().to_dict(), flush=True)
    P = L.pooled(Ds); res = {"rules": L.__doc__, "sets": {L.SETS[0]: summary(Ds[0]), L.SETS[1]: summary(Ds[1]), "pooled": summary(P)}}
    pc = res["sets"]["pooled"]["classes"]; big = sorted((c for c in "abce" if pc[c]["predicted half-width of repeat rate (i), points"]), key=lambda c: -pc[c]["others name exactly one gene"])[:2]
    if len(big) == 2:
        h = np.hypot(pc[big[0]]["predicted half-width of repeat rate (i), points"], pc[big[1]]["predicted half-width of repeat rate (i), points"]); res["decidability"] = {"contrast": f"repeat rate (i), class {big[0]} minus class {big[1]} (the two classes with most denominators, pooled)", "effect worth a sentence, points": EFFECT, "predicted half-width": float(h), "ratio": float(EFFECT / h)}
    res["go"] = res["sets"]["pooled"]["go (unclassifiable <= 40%)"] and res["sets"][L.SETS[0]]["go (unclassifiable <= 40%)"]
    L.OUT.mkdir(exist_ok=True); P.drop(columns=["li", "rt", "rc"], errors="ignore").to_parquet(L.OUT / "classes.parquet", index=False); json.dump(res, open(L.OUT / "counts.json", "w"), indent=1); print(json.dumps({k: res[k] for k in ("decidability", "go") if k in res}, indent=1))


if __name__ == "__main__":
    main()
