"""v127_05 — POST HOC for Amendment 34, written after the L2G outcome was known. (1) The nearest gene body on the same test genes. (2) The L2G cost when the developer may only choose among settings that a careful developer would consider:
 jointly fitted models that contain the position features (18 of 228); the full feature set only (3 regularisations); blends with at least 20% weight on position. Same arms, draws and bootstrap as v127_03. Writes results/v127_selection_cost/posthoc.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v127_selection_cost/ (F49, F51); amendments named in its code: Amendment 34, Amendment 7.
  Run: .venv/bin/python code/4_consequences/v127_selection_cost/v127_05_posthoc.py  (log logs/v127_05.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v127/v127_05_posthoc.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v127_03_select as S  # noqa: E402


def main():
    out = {"nearest_body": {}, "restricted": {}}; R = pd.read_parquet(S.OUT / "rows.parquet")
    for fam in ("cs2g", "l2g"):
        U = pd.read_parquet(S.OUT / f"units_{fam}.parquet"); q = pd.read_parquet(S.OUT / f"unit_rows_{fam}.parquet", columns=["type", "studyLocusId", "gene", "ui"]).merge(R[["type", "studyLocusId", "gene", "body"]], on=["type", "studyLocusId", "gene"], how="inner", validate="one_to_one"); q["c"] = [(g in b) / len(b) for g, b in zip(q.gene, q.body)]; b = q.groupby("ui").c.mean(); z = np.load(S.OUT / f"unit_credit_{fam}.npz", allow_pickle=False); a = z["arms"].tolist(); cl = U.cl.to_numpy(); o = out["nearest_body"][fam] = {}
        for n, ts in {"PRIMARY": S.PRIMARY, **{t: [t] for t in z["tests"].tolist()}}.items():
            k = np.nonzero(U.type.isin(ts).to_numpy())[0]; v = b.loc[k].to_numpy(); x = {m: sum(np.nan_to_num(z[t][a.index(m)][k]) for t in ts) for m in ("LITTLE", "SHARED", "PUBLISHED")}; c = np.unique(cl[k], return_inverse=True)[1]; rng = np.random.default_rng(4); w = np.array([np.bincount(rng.integers(0, c.max() + 1, c.max() + 1), minlength=c.max() + 1)[c] for _ in range(4000)]); o[n] = {"accuracy": 100 * float(v.mean()), **{f"{m} - body": {"est": 100 * float((x[m] - v).mean()), "ci95_tuning_fixed": [100 * float(p) for p in np.percentile((w @ (x[m] - v)) / w.sum(1), [2.5, 97.5])]} for m in x}}
    z, g, U, _ = S.load("l2g"); G = pd.read_parquet(S.OUT / "grid_l2g.parquet"); j = (G.kind == "joint").to_numpy()
    for n, k in {"joint models with position features": j & ~G.features.isin(["VEP", "QTL", "VEP+QTL"]).to_numpy(), "full feature set, regularisation only": j & (G.features == "ALL").to_numpy(), "blends with at least 20% position": ~j & (G.w_position >= 0.2).to_numpy()}.items():
        k = k.copy(); k[0] = True; i = np.nonzero(k)[0]; arms = ["LITTLE", "SHARED", "MATCHED"]; r = S.run(z["C"][:, i], U, "l2g", [*S.PRIMARY, "EQTL", "SQTL", "PQTL"], arms, {}, S.SEED); s = S.summary(U, *r[:4], {"PRIMARY": S.PRIMARY, "OPPOSITE": S.FAM["l2g"]["opp"]}, [("LITTLE", "SHARED"), ("LITTLE", "MATCHED"), ("SHARED", "PUBLISHED")], {}); top = {x: {f"{G.features[i[q]]}/{G.reg[i[q]]}" + ("" if j[i[q]] else f" pos {G.w_position[i[q]]} vep {G.w_variant_effect[i[q]]} qtl {G.w_qtl[i[q]]}"): float(v) for q, v in sorted(enumerate(np.mean([r[4][t][m] for t in S.PRIMARY], 0)), key=lambda y: -y[1])[:4]} for m, x in enumerate(arms)}
        out["restricted"][n] = {"settings": int(len(i)), **{q: s[q]["credit"] for q in s}, "most_chosen": top}
    json.dump(out, open(S.OUT / "posthoc.json", "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
