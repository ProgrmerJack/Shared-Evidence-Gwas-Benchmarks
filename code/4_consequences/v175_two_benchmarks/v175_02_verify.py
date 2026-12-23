"""v175_02 — separate recomputation of v175_01 (which training set two benchmarks prefer), written with plain group-by steps; shares no code with it. Per gene: mean credit over its loci and fits, then the mean over genes; interval from draws of 1 Mb regions
rebuilt here with a gene kept whole in the region of its first locus (4,000 draws; fits not resampled, so intervals may be slightly narrower). Compares estimates (0.05 points) and interval ends (1.0 point). Writes results/v175_two_benchmarks/verify.json; exit 1 on a difference.
Run: .venv/bin/python -P code/4_consequences/v175_two_benchmarks/v175_02_verify.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3] / "results"; O = R / "v175_two_benchmarks"; S = json.load(open(O / "analysis.json")); z = np.load(R / "v132_training_cost/picks_all_loci_xgb_seeds.npz"); arm = {str(a): i for i, a in enumerate(z["arms"])}; pos = {str(s): i for i, s in enumerate(z["studyLocusId"])}; gene = z["gene"].astype(str)
D = pd.read_parquet(R / "v132_training_cost/rows.parquet", columns=["studyLocusId", "chromosome", "position", "gene", "type"]); D = D[D.studyLocusId.isin(pos) & D.type.isin(["EQTL", "SQTL", "PQTL", "BURDEN", "CRISPRI", "METAB"])].copy(); i = D.studyLocusId.map(pos).to_numpy()


def credit(names):
    out = np.zeros(len(D))
    for f in range(z["pick"].shape[0]):
        a = np.array([arm[n] for n in names]); out += gene[z["start"][i] + z["pick"][f, a, i]] == D.gene.to_numpy(str)
    return 100 * out / z["pick"].shape[0]


free = D.type.isin(["BURDEN", "CRISPRI", "METAB"]).to_numpy(); D["q"] = credit(["QTL"] * len(D)); D["f"] = credit([f"LITTLE_{t}" if k else "LITTLE_ALL" for t, k in zip(D.type, free)]); r = np.random.default_rng(11); V = {"rows": {}}; w = [0, 0]
for nm, k in (("labels built from QTL calls", ~free), ("labels without QTL evidence", free)):
    x = D[k].sort_values(["chromosome", "position"]); c = x.chromosome.astype(str).to_numpy(); p = x.position.to_numpy(); x["b"] = np.r_[0, np.cumsum((c[1:] != c[:-1]) | (p[1:] - p[:-1] >= 1_000_000))]; g = x.groupby("gene").agg(q=("q", "mean"), f=("f", "mean"), b=("b", "first")); g["d"] = g.q - g.f; B = g.groupby("b")[["q", "f", "d"]].sum(); n = g.groupby("b").size().to_numpy(); M = r.multinomial(len(B), np.ones(len(B)) / len(B), 4000)
    for col, lab in (("q", "trained on QTL-built labels"), ("f", "trained on labels without QTL evidence"), ("d", "difference")):
        e = g[col].mean(); ci = np.percentile(M @ B[col].to_numpy() / (M @ n), [2.5, 97.5]); s = S[nm][lab]; w = [max(w[0], abs(e - s["est"])), max(w[1], *abs(ci - s["ci95"]))]; V["rows"][f"{nm} | {lab}"] = [round(float(v), 2) for v in (e, *ci)]
V |= {"largest difference in an estimate": round(float(w[0]), 4), "largest difference in an interval end": round(float(w[1]), 2), "stored without an interval in F59 (own_benchmark)": [90.69, 65.19]}; ok = w[0] < .05 and w[1] < 1.0; V["VERIFIED"] = bool(ok); json.dump(V, open(O / "verify.json", "w"), indent=1); print(json.dumps(V, indent=1)); sys.exit(not ok)
