"""v154_02 — does a benchmark built from the GTEx calls pick the wrong winner between two methods? At the single GTEx calls of each known-truth set (v154_lib), for each fixed pair (M1, M2):
d_a = top-1 accuracy of M1 minus M2 judged by the call-built label (the called gene); d_b = the same judged by the encoding gene; DiD = d_a - d_b. Points; each encoding gene weight 1; paired draws of the block bootstrap
of v136_05.Boot (5,000 replicates; seeds of L2G resampled as in v136). Words per pair (v154_lib.word, fixed before running): 'winner flips' (the two intervals exclude 0 on opposite sides), 'ranking changes sign,
undecided' (point estimates of opposite sign, not both intervals clear), 'same winner' (both intervals exclude 0 on the same side), 'undecided'. PRIMARY: silence filled by the nearest gene body; secondary: silence earns nothing.
Also the accuracy of each method under each judge. Writes results/v154_wrong_winner/analysis.json.
Run: RUN_LOG_DIR=logs/v154 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v154_02_analysis .venv/bin/python code/4_consequences/v154_wrong_winner/v154_02_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v154_lib as W  # noqa: E402

A = W.A


def pair(D, M, p, fill):
    r = W.rows_for(D, p); Q = D[r].reset_index(drop=True); B = A.Boot(Q); c, t = Q.called.to_numpy(object), Q.truth.to_numpy(object); sub = {m: (M[m][0][r], M[m][1][r]) for m in p}
    a1, a2, b1, b2 = W.credit(sub, p[0], c, fill), W.credit(sub, p[1], c, fill), W.credit(sub, p[0], t, fill), W.credit(sub, p[1], t, fill); da, db = B.m(a1 - a2), B.m(b1 - b2); wr = (Q.called != Q.truth).to_numpy()
    o = {"signals": len(Q), "genes": int(Q.gene.nunique()), "wrong calls": int(wr.sum()), f"accuracy of {p[0]}, call-built label": A.ci(B.m(a1)), f"accuracy of {p[1]}, call-built label": A.ci(B.m(a2)), f"accuracy of {p[0]}, encoding gene": A.ci(B.m(b1)), f"accuracy of {p[1]}, encoding gene": A.ci(B.m(b2)),
         "d_a: M1 - M2 judged by the call-built label": A.ci(da), "d_b: M1 - M2 judged by the encoding gene": A.ci(db), "DiD = d_a - d_b": A.ci(da - db)}
    o["word"] = W.word(o["d_a: M1 - M2 judged by the call-built label"], o["d_b: M1 - M2 judged by the encoding gene"]); return o


def main():
    W.selftest(); res = {"pairs fixed before running": [" vs ".join(p) for p in W.PAIRS], "FLAMES": "v136 picks WITHOUT MAGMA (not the published method); first set only", "L2G": "v136/v138 refit without pQTL features (arm BASE, 20 seeds); replication: 890 EPIC / MESA signals with L2G picks"}
    for nm, fill in (("PRIMARY: silence filled by the nearest gene", True), ("silence earns nothing", False)):
        res[nm] = {}
        for which in (0, 1):
            D, M = W.load(which); s = W.SETS[which]; res[nm][s] = {}
            for p in W.PAIRS:
                if W.available(M, p):
                    res[nm][s][" vs ".join(p)] = o = pair(D, M, p, fill); print(nm, s, p, o["word"], json.dumps(o["DiD = d_a - d_b"]), flush=True)
    pr = res["PRIMARY: silence filled by the nearest gene"]; res["decision"] = {s: {p: v["word"] for p, v in pr[s].items()} for s in pr}; res["any flip (primary)"] = any(w == "winner flips" for d in res["decision"].values() for w in d.values())
    W.OUT.mkdir(exist_ok=True); json.dump(res, open(W.OUT / "analysis.json", "w"), indent=1); print(json.dumps(res["decision"], indent=1)); print("finished")


if __name__ == "__main__":
    main()
