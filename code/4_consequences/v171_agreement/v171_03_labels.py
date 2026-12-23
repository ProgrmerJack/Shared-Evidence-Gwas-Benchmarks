"""v171_03 — if a benchmark must be built from colocalisation calls, does it help to keep only calls that several other eQTL cohorts support? Overstatement of GTEx evidence in cS2G (gain by the label built from the GTEx call minus gain by the
encoding gene, F61/F65), by the number of other eQTL Catalogue projects that name the same gene (bins of v171_01, fixed there on label-free counts). Same signals, picks, weights and bootstrap as v152; both protein sets pooled.
PRIMARY: the overstatement on labels supported by 4 or more projects (the bins where v171_01 finds the call better than the nearest gene) and its difference from labels supported by fewer. Read after v171_01, so this is an exploratory
follow-up; the expected half-width is about 2.5 points, enough for a fall from +4 to +1 but not for small ones. Writes results/v171_agreement/labels.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v171_agreement/ (F97).
  Inputs: as v171_01, and results/{v136_real_errors,v138_replication}/picks_cs2g.npz.
  Run: .venv/bin/python -P code/4_consequences/v171_agreement/v171_03_labels.py (memory cap 5 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v171_01_agreement import A, EDGES, OUT, V  # noqa: E402

S = pd.read_parquet(OUT / "support.parquet").set_index(["set", "studyLocusId"]); P, X = [], []
for w in (0, 1):
    out, K, D = V.gtex_single(w); Z = V.picks(out); g = A.gains(Z, D.assign(rc=D.rc), V.CELL); t = A.gains(Z, D.assign(rc=D.rt), V.CELL); D["set"] = V.SETS[w]; P.append(D); X.append((g["c1"] - g["c0"], t["c1"] - t["c0"]))
P = pd.concat(P, ignore_index=True); a, b = (np.concatenate([x[i] for x in X]) for i in (0, 1)); P["support"] = S.support.reindex(pd.MultiIndex.from_arrays([P.set, P.studyLocusId])).to_numpy(); P["gene"] = P.set + "|" + P.gene; P["block"] = V.pooled_blocks(P); B = A.Boot(P); R = {}
row = lambda k: {"signals": int(k.sum()), "genes": int(P.gene[k].nunique()), "gain by the label from the call": A.ci(B.m(a, k)), "gain by the encoding gene": A.ci(B.m(b, k)), "overstatement": A.ci(B.m(a - b, k))}  # noqa: E731
s = P.support.to_numpy()
for lo, hi, nm in EDGES:
    R[nm] = row((s >= lo) & (s <= hi))
R["all"] = row(s >= 0); R["4 or more"], R["fewer than 4"] = row(s >= 4), row(s < 4); R["4 or more minus fewer"] = A.ci(B.m(a - b, s >= 4) - B.m(a - b, s < 4)); json.dump(R, open(OUT / "labels.json", "w"), indent=1); f = lambda q: f"{q['est']:+.1f} [{q['ci95'][0]:.1f}, {q['ci95'][1]:.1f}]"  # noqa: E731
for k, v in R.items():
    print(k, f(v) if "est" in v else (v["signals"], v["genes"], "call", f(v["gain by the label from the call"]), "encoding", f(v["gain by the encoding gene"]), "over", f(v["overstatement"])))
print("finished")
