"""v104_03 — E1 accuracies a_r (Amendment 8): Hajek IPW accuracy of r1 nearest TSS, r2 nearest gene body, r3 L2G 25.12
top, r4 cS2G top, per UKB eligible source without a positivity violation (registered B pipeline: same propensity
features, 99th-percentile cap, single-call loci, ties fractional, loci without a pick excluded for that rater), pooled
with weights = single-call loci with a pick (full sample, fixed across replicates). 500 gene-cluster bootstrap replicates
(seed 20261212, propensities refitted; clusters over nearest1, nearest2, nearest_body, L2G top, cS2G top, source calls).
Writes results/v104/e1_accuracy.json and e1_accuracy_reps.npz.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v104/ (F19, F20); amendments named in its code: Amendment 8, Amendment 5.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v104_03_e1_accuracy.py  (logged runtime 23 s, logs/A21/v104_03.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v104_03_e1_accuracy.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v102_lib as V  # noqa: E402
import v102_03_B as B  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v104"
SRC_OK = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri"]
SRC_S2 = ["pqtl_coloc", "burden", "crispri"]
RULES = {"r1": "nearest1", "r2": "nearest_body", "r3": "l2g_top", "r4": "cs2g_top"}
N_BOOT = int(os.environ.get("V104_NBOOT", "500"))
SEED = 20261212


def load_ukb():
    L = B.load("UKB")
    c = pd.read_parquet(REPO / "results/v102/cs2g_picks_UKB.parquet", columns=["locus", "cs2g_top"])
    n0 = len(L)
    # join on locus (unique); studyLocusId is not unique (one credible set can be a locus under 2-3 EFO traits)
    L = L.drop(columns=["cs2g_top"]).merge(c, on="locus", how="left", validate="one_to_one")
    if len(L) != n0:
        raise RuntimeError("join changed the number of loci")
    L["cs2g_top"] = L.cs2g_top.apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    return L


def prepare(L):
    X = V.features(L)
    data = {}
    for s in SRC_OK:
        lab = (L[f"call_{s}"].str.len() == 1).to_numpy()
        called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]
        data[s] = (lab, {r: V.correctness(L[col], called) for r, col in RULES.items()})
    genes = [set(a) | set(b) | set(c) | set(d) | set(e) | set().union(*[set(L[f"call_{s}"].iat[i]) for s in V.SOURCES])
             for i, (a, b, c, d, e) in enumerate(zip(L.nearest1, L.nearest2, L.nearest_body, L.l2g_top, L.cs2g_top))]
    return X, data, V.gene_clusters([list(g) for g in genes])


def estimates(X, data, mult=None):
    out = {}
    for s, (lab, ys) in data.items():
        p = V.propensity(X, lab, sample_weight=mult)
        out[s] = {r: V.hajek(y, p, lab, mult)[0] for r, y in ys.items()}
    return out


_G = {}


def _init(X, data):
    _G["X"], _G["data"] = X, data


def _rep(mult):
    return estimates(_G["X"], _G["data"], mult)


def pool(est, npick, srcs, r):
    w = np.array([npick[s][r] for s in srcs], float)
    v = np.array([est[s][r] for s in srcs], float)
    return float(np.sum(w * v) / np.sum(w))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = load_ukb()
    X, data, clusters = prepare(L)
    npick = {s: {r: int((lab & ~np.isnan(y)).sum()) for r, y in ys.items()} for s, (lab, ys) in data.items()}
    full = estimates(X, data)
    with ProcessPoolExecutor(max_workers=8, initializer=_init, initargs=(X, data)) as ex:
        reps = list(ex.map(_rep, V.boot_multiplicities(clusters, N_BOOT, SEED), chunksize=5))
    res = {"n_loci": int(len(L)), "n_clusters": int(len(np.unique(clusters))), "n_boot": N_BOOT, "sources": SRC_OK,
           "n_single_call_with_pick": npick, "per_source": {}, "pooled": {}, "pooled_S2": {}}
    arr = {}
    for s in SRC_OK:
        res["per_source"][s] = {}
        for r in RULES:
            bs = np.array([x[s][r] for x in reps], float)
            arr[f"{s}__{r}"] = bs
            res["per_source"][s][r] = {"est": round(full[s][r], 4), "ci95": [round(float(np.nanpercentile(bs, 2.5)), 4),
                                                                            round(float(np.nanpercentile(bs, 97.5)), 4)]}
    for key, srcs in (("pooled", SRC_OK), ("pooled_S2", SRC_S2)):
        for r in RULES:
            bs = np.array([pool(x, npick, srcs, r) for x in reps], float)
            arr[f"{key}__{r}"] = bs
            res[key][r] = {"est": round(pool(full, npick, srcs, r), 4),
                           "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]}
    np.savez(OUT / "e1_accuracy_reps.npz", **arr)
    json.dump(res, open(OUT / "e1_accuracy.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("pooled", "pooled_S2")}, indent=1))


if __name__ == "__main__":
    main()
