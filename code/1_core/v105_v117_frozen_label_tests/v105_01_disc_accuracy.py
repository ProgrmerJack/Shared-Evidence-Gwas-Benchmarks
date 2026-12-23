"""v105_01 — P2 prediction inputs (Amendment 9): accuracies of gene-assignment rules at loci where two rules DISAGREE and
where they AGREE, from the B labelled loci (UKB, the 5 eligible sources without a positivity violation; registered B
pipeline: B propensity fitted on the full universe, Hajek within the subset, 99th-percentile cap; pooled over sources
with weights = labelled loci in the subset; 500 gene-cluster bootstrap replicates, seed 20261212, propensities refitted).
Pairs: (L2G 25.12 top vs nearest TSS) [primary], (L2G vs nearest gene body), (L2G vs cS2G top).
discordant = the two pick sets share no gene; concordant = they share a gene. No drug-development outcome is used.
Writes results/v105/p2_accuracy.json and p2_accuracy_reps.npz.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v105/ (F21); amendments named in its code: Amendment 9, Amendment 8.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v102, v104.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v105_01_disc_accuracy.py  (logged runtime 24 s, logs/A21/v105_01.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v105_01_disc_accuracy.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
import v102_lib as V  # noqa: E402
from v104_03_e1_accuracy import SRC_OK, load_ukb  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v105"
N_BOOT, SEED = 500, 20261212
PAIRS = {"L2G_vs_TSS": ("l2g_top", "nearest1"), "L2G_vs_body": ("l2g_top", "nearest_body"), "L2G_vs_cS2G": ("l2g_top", "cs2g_top")}


def prepare(L):
    X = V.features(L)
    masks = {}
    for k, (a, b) in PAIRS.items():
        A, Bc = L[a].apply(set), L[b].apply(set)
        has = (A.str.len() > 0) & (Bc.str.len() > 0)
        inter = np.array([len(x & y) > 0 for x, y in zip(A, Bc)])
        masks[k] = {"disc": (has & ~inter).to_numpy(), "conc": (has & inter).to_numpy()}
    data = {}
    for s in SRC_OK:
        lab = (L[f"call_{s}"].str.len() == 1).to_numpy()
        called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]
        data[s] = (lab, {r: V.correctness(L[r], called) for r in ("l2g_top", "nearest1", "nearest_body", "cs2g_top")})
    genes = [set(a) | set(b) | set(c) | set(d) | set(e) | set().union(*[set(L[f"call_{s}"].iat[i]) for s in V.SOURCES])
             for i, (a, b, c, d, e) in enumerate(zip(L.nearest1, L.nearest2, L.nearest_body, L.l2g_top, L.cs2g_top))]
    return X, data, masks, V.gene_clusters([list(g) for g in genes])


def estimates(X, data, masks, mult=None):
    m = np.ones(X.shape[0]) if mult is None else mult
    out = {}
    for s, (lab, ys) in data.items():
        p = V.propensity(X, lab, sample_weight=mult)
        w = 1.0 / p
        cap = np.quantile(w[lab & (m > 0)], V.WEIGHT_CAP_Q)
        w = np.minimum(w, cap) * m
        r = {}
        for k, (ra, rb) in PAIRS.items():
            for part in ("disc", "conc"):
                u = lab & masks[k][part] & (m > 0) & ~np.isnan(ys[ra]) & ~np.isnan(ys[rb])
                n = float(m[u].sum())
                r[(k, part)] = (float(np.sum(w[u] * ys[ra][u]) / np.sum(w[u])) if n else np.nan,
                                float(np.sum(w[u] * ys[rb][u]) / np.sum(w[u])) if n else np.nan, n)
        out[s] = r
    return out


SRC_S2 = ["pqtl_coloc", "burden", "crispri"]  # Amendment 8 S2 set
SRC_NC = ["coding_ind", "burden", "crispri"]  # not L2G feature-circular: excludes pqtl_coloc (L2G colocalisation features) and coding_own (VEP features)


def pooled(est, k, part, nfull, srcs=SRC_OK):
    num_a = num_b = den = 0.0
    for s in srcs:
        a, b, _ = est[s][(k, part)]
        n = nfull[s][(k, part)]
        if n > 0 and np.isfinite(a):
            num_a += n * a; num_b += n * b; den += n
    return num_a / den, num_b / den


_G = {}


def _init(*a):
    _G["a"] = a


def _rep(mult):
    return estimates(*_G["a"], mult)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = load_ukb()
    X, data, masks, clusters = prepare(L)
    full = estimates(X, data, masks)
    nfull = {s: {kp: v[2] for kp, v in full[s].items()} for s in SRC_OK}
    with ProcessPoolExecutor(max_workers=8, initializer=_init, initargs=(X, data, masks)) as ex:
        reps = list(ex.map(_rep, V.boot_multiplicities(clusters, N_BOOT, SEED), chunksize=5))
    res, arr = {"n_loci": int(len(L)), "n_boot": N_BOOT, "sources": SRC_OK}, {}
    for k, (ra, rb) in PAIRS.items():
        res[k] = {"rules": [ra, rb], "n_loci_disc": int(masks[k]["disc"].sum()), "n_loci_conc": int(masks[k]["conc"].sum())}
        for part in ("disc", "conc"):
            a, b = pooled(full, k, part, nfull)
            ba = np.array([pooled(r, k, part, nfull)[0] for r in reps]); bb = np.array([pooled(r, k, part, nfull)[1] for r in reps])
            arr[f"{k}__{part}__a"] = ba; arr[f"{k}__{part}__b"] = bb
            a3, b3 = pooled(full, k, part, nfull, SRC_NC)
            arr[f"{k}__{part}__a__NC"] = np.array([pooled(r, k, part, nfull, SRC_NC)[0] for r in reps])
            arr[f"{k}__{part}__b__NC"] = np.array([pooled(r, k, part, nfull, SRC_NC)[1] for r in reps])
            res[k][part + "_NC"] = {f"acc_{ra}": round(a3, 4), f"acc_{rb}": round(b3, 4),
                                    f"ci_{ra}": [round(float(np.percentile(arr[f"{k}__{part}__a__NC"], q)), 4) for q in (2.5, 97.5)],
                                    f"ci_{rb}": [round(float(np.percentile(arr[f"{k}__{part}__b__NC"], q)), 4) for q in (2.5, 97.5)]}
            a2, b2 = pooled(full, k, part, nfull, SRC_S2)
            arr[f"{k}__{part}__a__S2"] = np.array([pooled(r, k, part, nfull, SRC_S2)[0] for r in reps])
            arr[f"{k}__{part}__b__S2"] = np.array([pooled(r, k, part, nfull, SRC_S2)[1] for r in reps])
            res[k][part + "_S2"] = {f"acc_{ra}": round(a2, 4), f"acc_{rb}": round(b2, 4)}
            res[k][part + "_per_source"] = {s_: {f"acc_{ra}": round(full[s_][(k, part)][0], 4), f"acc_{rb}": round(full[s_][(k, part)][1], 4)}
                                            for s_ in SRC_OK}
            res[k][part] = {f"acc_{ra}": round(a, 4), f"acc_{rb}": round(b, 4),
                            f"ci_{ra}": [round(float(np.percentile(ba, 2.5)), 4), round(float(np.percentile(ba, 97.5)), 4)],
                            f"ci_{rb}": [round(float(np.percentile(bb, 2.5)), 4), round(float(np.percentile(bb, 97.5)), 4)],
                            "labelled_loci": {s: int(nfull[s][(k, part)]) for s in SRC_OK}}
    np.savez(OUT / "p2_accuracy_reps.npz", **arr)
    json.dump(res, open(OUT / "p2_accuracy.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
