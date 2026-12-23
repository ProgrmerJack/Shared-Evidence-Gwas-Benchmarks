"""v157_01 — label-free counts, size bins, the go/no-go and the decidability line; no error or repeat rate is computed here.
Writes results/v157_eqtl_scale/{calls.parquet (dataset x signal rows with at least one gene named), datasets.tsv (blood/immune bulk datasets and their bin), counts.json}.
Bins: terciles of sample size among blood/immune bulk datasets with any colocalisation row at the signals (v157_lib.bins). Go/no-go (fixed before running): at least 150 blocks (1 Mb clusters of signals, the resampling
unit) with a single call in EACH size bin, both sets pooled. Decidability of 'larger maps err less' (large minus small bin): effect worth a sentence 10 points; half-width per bin = stored half-width of the GTEx error rate
(F61: 3.17 at 930 genes) scaled by the square root of 930 / genes with a single call in the bin; half-width of the difference = root sum of squares (optimistic: ignores that bins share signals, which also makes the paired
difference less noisy). Also counts for bulk versus single-cell blood/immune datasets, OneK1K alone, and signals with a single call in every bin (the restricted comparison).
Run: RUN_LOG_DIR=logs/v157 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v157_01_counts .venv/bin/python code/4_consequences/v157_eqtl_scale/v157_01_counts.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v157_lib as L  # noqa: E402

GATE = 150; EFFECT = 10.0; HW, HW_G = 3.17, 930


def cnt(D, k):
    s = k & D.single.to_numpy(); return {"datasets": int(D.dataset[k].nunique()), "dataset-signal rows naming a gene": int(k.sum()), "single calls": int(s.sum()), "signals with a single call": int(D[s].drop_duplicates(["set", "studyLocusId"]).shape[0]), "genes": int(D.gene[s].nunique()), "blocks": int(pd.Series(D.block[s]).nunique()),
            "single calls at signals with a wrong single GTEx call (repeat denominator)": int((s & D.gtex_wrong.to_numpy() & (D.projectId != "GTEx").to_numpy()).sum())}


def main():
    D, S, present = L.both(); B, q = L.bins(S, present); D["bin"] = np.where(D.blood_immune.fillna(False).astype(bool) & (D.study_type == "bulk"), L.size_bin(D.n.to_numpy(float), q), "")
    x = S[S.QTD.notna() & S.n_meta_same_QTD.notna()].drop_duplicates("QTD"); res = {"definitions": L.__doc__, "sample size: Open Targets nSamples equal to the r8 metadata at the same QTD id, share of datasets": float((x.n == x.n_meta_same_QTD).mean()),
          "sample size: projects where they differ (Open Targets median, r8 median)": {p: [float(g.n.median()), float(g.n_meta_same_QTD.median())] for p, g in x[x.n != x.n_meta_same_QTD].groupby("projectId")},
          "tercile cut points (sample size)": q, "blood/immune bulk datasets": int(len(B)), "bins": {}}
    for b in ("small", "middle", "large"):
        res["bins"][b] = cnt(D, (D.bin == b).to_numpy())
    bi = D.blood_immune.fillna(False).astype(bool).to_numpy(); res["blood/immune bulk, all"] = cnt(D, bi & (D.study_type == "bulk").to_numpy()); res["blood/immune single-cell, all"] = cnt(D, bi & (D.study_type == "single-cell").to_numpy()); res["OneK1K"] = cnt(D, (D.projectId == "OneK1K").to_numpy() & bi)
    s = D[D.single & (D.bin != "")]; per = s.groupby(["set", "studyLocusId"]).bin.nunique(); res["signals with a single call in every bin"] = int((per == 3).sum())
    hw = {b: HW * np.sqrt(HW_G / res["bins"][b]["genes"]) for b in res["bins"]}; h = float(np.hypot(hw["large"], hw["small"])); res["decidability"] = {"predicted half-width per bin": hw, "predicted half-width, large - small": h, "effect worth a sentence": EFFECT, "ratio": EFFECT / h}
    nb = [res["bins"][b]["blocks"] for b in res["bins"]]; res["go/no-go"] = {"rule": f"at least {GATE} blocks with a single call in each size bin (pooled)", "blocks per bin": nb, "go": bool(min(nb) >= GATE)}
    L.OUT.mkdir(exist_ok=True); D.drop(columns=["genes"]).assign(genes=D.genes.map(lambda v: ";".join(v))).to_parquet(L.OUT / "calls.parquet", index=False); B.assign(bin=L.size_bin(B.n.to_numpy(float), q)).sort_values("n").to_csv(L.OUT / "datasets.tsv", sep="\t", index=False)
    json.dump(res, open(L.OUT / "counts.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "definitions"}, indent=1))


if __name__ == "__main__":
    main()
