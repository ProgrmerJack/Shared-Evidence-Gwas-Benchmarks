"""v171_04 — separate recomputation of v171_03 (overstatement of GTEx evidence in cS2G by the number of cohorts that support the label). Imports nothing from v152, v136 or v171 code: picks are read from picks_cs2g.npz as candidate rows of cand.parquet
(sorted as stored), credit is 1 when the picked gene is the judge's gene, own weights, 1 Mb blocks and bootstrap (4,000 draws). Compares estimates (0.05 points) and interval ends (0.6 points). Writes results/v171_agreement/labels_verify.json; exit 1 on a difference.
Run: .venv/bin/python -P code/4_consequences/v171_agreement/v171_04_labels_verify.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3] / "results"; O = R / "v171_agreement"; S = pd.read_parquet(O / "support.parquet"); F = []
for s, d in ((S.set.unique()[0], "v136_real_errors"), (S.set.unique()[1], "v138_replication")):
    d = "v136_real_errors" if s.startswith("first") else "v138_replication"; k = pd.read_parquet(R / d / "cand.parquet"); z = np.load(R / d / "picks_cs2g.npz"); k = k.sort_values(["studyLocusId", "gene"], ignore_index=True) if not k.studyLocusId.is_monotonic_increasing else k.reset_index(drop=True)
    g = k.gene.to_numpy(str); l = k.studyLocusId.to_numpy(str); sl = z["sl"].astype(str); p1, p0 = z["FULL"], z["noGTEX"]; assert (l[p1[p1 >= 0]] == sl[p1 >= 0]).all() and (l[p0[p0 >= 0]] == sl[p0 >= 0]).all(), "picks are not rows of the sorted candidate table"
    x = S[S.set == s].merge(pd.DataFrame({"studyLocusId": sl, "with": g[p1], "without": g[p0]}), on="studyLocusId"); F.append(x)
D = pd.concat(F).sort_values(["chromosome", "position"], ignore_index=True); D["c"] = D.chromosome.astype(str); D = D.sort_values(["c", "position"], ignore_index=True); D["b"] = ((D.c != D.c.shift()) | (D.position - D.position.shift() > 1_000_000)).cumsum() - 1; D["gg"] = D.set + D.gene
D["a"] = (D["with"] == D.called) * 1. - (D["without"] == D.called); D["t"] = (D["with"] == D.gene) * 1. - (D["without"] == D.gene); n = D.b.max() + 1; W = np.random.default_rng(8).multinomial(n, np.ones(n) / n, 4000); st = json.load(open(O / "labels.json")); V = {"signals": len(D), "rows": {}}; w1 = [0, 0]
for nm, k in {"0": D.support == 0, "1": D.support == 1, "2-3": D.support.between(2, 3), "4-7": D.support.between(4, 7), "8 or more": D.support >= 8, "all": D.support >= 0, "4 or more": D.support >= 4, "fewer than 4": D.support < 4}.items():
    x = D[k]; w = 1 / x.groupby("gg").gg.transform("size"); m = np.bincount(x.b, w, n); V["rows"][nm] = {"signals": [len(x), st[nm]["signals"]]}
    for lab, y in (("gain by the label from the call", x.a), ("gain by the encoding gene", x.t), ("overstatement", x.a - x.t)):
        t = np.bincount(x.b, w * y, n); e = 100 * t.sum() / m.sum(); ci = np.percentile(100 * (W @ t) / (W @ m), [2.5, 97.5]); q = st[nm][lab]; w1 = [max(w1[0], abs(e - q["est"])), max(w1[1], *abs(ci - q["ci95"]))]; V["rows"][nm][lab] = [round(float(v), 2) for v in (e, *ci)]
V |= {"largest difference in an estimate": round(float(w1[0]), 4), "largest difference in an interval end": round(float(w1[1]), 3)}; ok = all(r["signals"][0] == r["signals"][1] for r in V["rows"].values()) and w1[0] < .05 and w1[1] < .6; V["VERIFIED"] = bool(ok); json.dump(V, open(O / "labels_verify.json", "w"), indent=1); print(json.dumps({a: b for a, b in V.items() if a != "rows"}, indent=1)); sys.exit(not ok)
