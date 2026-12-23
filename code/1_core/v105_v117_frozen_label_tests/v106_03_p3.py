"""v106_03 — P3 (Amendment 10): pairwise source concordance at co-covered loci (both sources call exactly one gene),
gene-cluster bootstrap CI (2,000, seed 20261215), independent-pick null, single-shared-causal-gene prediction with
uncertainty from the B SEs (2,000 normal draws, seed 20261216), registered decision for the primary pair, agreement by
candidate-count tertile for the three named pairs. Writes results/v106/p3.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v106/ (F22, F24); amendments named in its code: Amendment 10, Amendment 13, Amendment 9, Amendment 11.
  Inputs from earlier results (paths written in this file or its imports): v102.
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v106_03_p3.py  (logged runtime 6 s, logs/A21/v106_03.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v106_03_p3.py
End of reproduction notes.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v102_lib as V  # noqa: E402
from v106_00_p3_counts import SRC, load, qs  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v106"
NAMED = ["pqtl_coloc|coding_ind", "pqtl_coloc|burden", "coding_ind|burden"]
N_BOOT = 2000


def decide(ci, pred):
    if ci[1] < pred:
        return "multiple effectors"
    if ci[0] > pred:
        return "agreement exceeds the single-gene prediction"
    return "single shared effector"


def main():
    res = {}
    for u in ("UKB", "FinnGen"):
        L = load(u)
        q, theta, r, se, ok = qs(u)
        genes = [set(a) | set(b) | set(c) | set().union(*[set(L[f"call_{s}"].iat[i]) for s in SRC])
                 for i, (a, b, c) in enumerate(zip(L.nearest1.apply(list), L.nearest2.apply(list), L.l2g_top.apply(list)))]
        cl = V.gene_clusters([list(g) for g in genes])
        mults = list(V.boot_multiplicities(cl, N_BOOT, 20261215))
        n = L.n_candidates.to_numpy(float)
        one = {s: (L[f"call_{s}"].str.len() == 1).to_numpy() for s in SRC}
        call = {s: np.array([c[0] if len(c) == 1 else None for c in L[f"call_{s}"]], dtype=object) for s in SRC}
        rng = np.random.default_rng(20261216)
        rdraw = {s: rng.normal(r[s], se[s] if se[s] else 0.0, N_BOOT) for s in r}
        okmax = np.max(np.column_stack([rdraw[s] for s in ok]), axis=1)
        qdraw = {s: np.minimum(1.0, np.clip(rdraw[s], 0, None) / okmax) for s in r}
        tert = np.digitize(n, [5.5, 12.5])  # <=5, 6-12, >12
        out = {}
        for a, b in itertools.combinations(SRC, 2):
            m = one[a] & one[b]
            if m.sum() < 5:
                continue
            same = (call[a] == call[b]) & m
            obs = same[m].mean()
            bs = np.array([np.sum(w[m] * same[m]) / np.sum(w[m]) for w in mults if np.sum(w[m]) > 0])
            ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            nn = n[m]
            null = float(np.mean(1 / nn))
            pred = float(np.mean(q[a] * q[b] + (1 - q[a]) * (1 - q[b]) / np.maximum(nn - 1, 1)))
            pd_ = np.array([np.mean(qdraw[a][k] * qdraw[b][k] + (1 - qdraw[a][k]) * (1 - qdraw[b][k]) / np.maximum(nn - 1, 1))
                            for k in range(N_BOOT)])
            e = {"n": int(m.sum()), "agree": round(float(obs), 4), "ci95": [round(x, 4) for x in ci], "null": round(null, 4),
                 "pred_single_causal": round(pred, 4), "pred_ci95": [round(float(np.percentile(pd_, q_)), 4) for q_ in (2.5, 97.5)]}
            key = f"{a}|{b}"
            if key in NAMED:
                e["decision"] = decide(ci, pred)
                e["by_ncand_tertile"] = {lab: {"n": int((m & (tert == t)).sum()),
                                               "agree": round(float(same[m & (tert == t)].sum() / max(1, (m & (tert == t)).sum())), 4),
                                               "pred": round(float(np.mean(q[a] * q[b] + (1 - q[a]) * (1 - q[b]) / np.maximum(n[m & (tert == t)] - 1, 1))), 4)
                                               if (m & (tert == t)).sum() else None}
                                         for t, lab in enumerate(["<=5", "6-12", ">12"])}
            out[key] = e
        res[u] = {"theta": theta, "q": q, "pairs": out}
    res["primary_decision"] = res["UKB"]["pairs"]["pqtl_coloc|coding_ind"]["decision"]
    json.dump(res, open(OUT / "p3.json", "w"), indent=1, default=float)
    print("PRIMARY:", res["primary_decision"])
    for u in ("UKB", "FinnGen"):
        for k, v in res[u]["pairs"].items():
            print(u, k, {x: v[x] for x in ("n", "agree", "ci95", "null", "pred_single_causal", "pred_ci95")}, v.get("decision", ""))


if __name__ == "__main__":
    main()
