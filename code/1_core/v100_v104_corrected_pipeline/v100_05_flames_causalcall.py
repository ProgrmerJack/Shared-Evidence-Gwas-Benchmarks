"""v100_05 — A7: FLAMES-native causal-call precision under LOLO / LOCO / strict LOGO over seeds 0-49.
Top-1 for the same out-of-fold XGB scores is in stats_flames__native.json (v100_02). Here the OOF XGB scores
(oof/flames__native.npz, from all_FLAMES.csv features with FLAMES's own model config) are passed through
FLAMES's Flames_scoring (verbatim from optimize_FLAMES.py, as in v82) and the causal-call rule
(FLAMES_raw > 0.134 and FLAMES_scaled > 0.248). Precision = correct calls / calls; CI by component-cluster
bootstrap of the per-locus (calls, correct) counts, ratio of sums. Writes results/v100_corrected/a7_flames_causalcall.json

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_corrected/ (F17); amendments named in its code: Amendment 1, Amendment 3, Amendment 18, Amendment 4.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_05_flames_causalcall.py  (logged runtime 63 s, logs/v100/v100_05_flames_causalcall.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v100_05_flames_causalcall.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
from v100_02_stats import load_oof  # noqa: E402
from lib.evalstats import cluster_boot_weights, pct_ci, seed_summary  # noqa: E402
from lib.splits import gene_components  # noqa: E402


def Flames_scoring(df, pops_combi=None):  # verbatim from FLAMES optimize_FLAMES.py (as copied in v82)
    df = df.drop_duplicates(keep="first")
    df = df.drop_duplicates(subset=["ensg", "symbol"], keep="first")
    max_in_loc = float(max(df["XGB_score"]))
    df["rel_XGB_score"] = df["XGB_score"] / max_in_loc
    df["PoPS_prediction"] = df["rel_PoPS_Score"].apply(lambda x: 1 if float(x) == 1.0 else 0)
    df["Magma_pred"] = df["rel_MAGMA_Z"].apply(lambda x: 1 if float(x) == 1.0 else 0)
    df["dist_pred"] = df["rel_distance"].apply(lambda x: 1 if x == 1 else 0)
    scaler = MinMaxScaler(feature_range=(0.292, 1))
    df['rel_PoPS_Score'] = scaler.fit_transform(df[['PoPS_Score']]).round(10)
    df['rel_PoPS_Score'] = df['rel_PoPS_Score'] / (max(df['rel_PoPS_Score']))
    if len(df) == 1:
        df['FLAMES_scaled'] = 1; df['FLAMES_raw'] = 1.583 * df['XGB_score']
    elif max(df['rel_PoPS_Score']) == 0:
        df['FLAMES_raw'] = df['XGB_score']; df['FLAMES_scaled'] = df['FLAMES_raw'] / sum(df['FLAMES_raw'])
    else:
        df['FLAMES_raw'] = df['XGB_score'] * df['rel_PoPS_Score'] + 0.583 * df['XGB_score'] * df['rel_PoPS_Score'].astype(int)
        df['FLAMES_scaled'] = df['FLAMES_raw'] / sum(df['FLAMES_raw'])
    df["FLAMES_highest"] = (df["FLAMES_scaled"] / max(df['FLAMES_scaled'])).astype(int)
    df['FLAMES_causal'] = ((df['FLAMES_raw'] > 0.134) & (df['FLAMES_scaled'] > 0.248)).astype(int) * df['FLAMES_highest']
    return df


_BASE = None


def _init():
    global _BASE
    fl, _, _ = D.load_flames()
    cols = ["ensg", "symbol", "filename", "locus", "y", "PoPS_Score", "rel_PoPS_Score", "rel_MAGMA_Z", "rel_distance"]
    b = fl[cols].copy()
    for c in ["PoPS_Score", "rel_PoPS_Score", "rel_MAGMA_Z", "rel_distance"]:
        b[c] = pd.to_numeric(b[c], errors="coerce").fillna(0.0)  # FLAMES fills NA with 0
    _BASE = b


def _score(args):
    scheme, seed, xgb_scores = args
    d = _BASE.copy(); d["XGB_score"] = xgb_scores
    s = d.groupby("filename", group_keys=False).apply(Flames_scoring)
    s["cc"] = s["FLAMES_causal"] * s["y"]
    per = s.groupby("locus").agg(calls=("FLAMES_causal", "sum"), correct=("cc", "sum"))
    return scheme, seed, per


def main():
    rows, preds, meta = load_oof("flames__native")
    _init()
    if not np.array_equal(_BASE["locus"].to_numpy(), rows["locus"].to_numpy()):
        raise RuntimeError("row misalignment")
    loci = np.array(sorted(rows.locus.unique()))
    _, lc = gene_components(rows)
    W = cluster_boot_weights(np.array([lc[l] for l in loci]), 2000, 20261211)
    tasks = [(s, i, preds[s][i]) for s in preds for i in range(preds[s].shape[0])]
    calls = {s: np.zeros((preds[s].shape[0], len(loci))) for s in preds}
    corr = {s: np.zeros((preds[s].shape[0], len(loci))) for s in preds}
    with ProcessPoolExecutor(max_workers=16, initializer=_init) as ex:
        for scheme, seed, per in ex.map(_score, tasks, chunksize=2):
            per = per.reindex(loci).fillna(0)
            calls[scheme][seed] = per["calls"].to_numpy(); corr[scheme][seed] = per["correct"].to_numpy()
    out = {"n_loci": int(len(loci)), "n_seeds": int(len(meta["seeds"])), "rule": "FLAMES_raw>0.134 & FLAMES_scaled>0.248",
           "features": meta["features"], "precision": {}, "differences_pp": {}}
    prec_seed = {s: corr[s].sum(1) / calls[s].sum(1) for s in preds}
    boot = {}
    for s in preds:
        c_b = W @ corr[s].T; n_b = W @ calls[s].T  # (B, seeds)
        boot[s] = (c_b / n_b).mean(1)
        out["precision"][s] = {"seed_mean": round(float(prec_seed[s].mean()), 4), "ci95": [round(x, 4) for x in pct_ci(boot[s])],
                               "per_seed": seed_summary(prec_seed[s]), "calls_seed_mean": round(float(calls[s].sum(1).mean()), 1),
                               "recall_seed_mean": round(float((corr[s].sum(1) / rows.drop_duplicates(['locus', 'gene']).y.sum()).mean()), 4)}
    for a, b in [("LOLO", "LOGO"), ("LOLO", "LOCO"), ("LOCO", "LOGO")]:
        dd = prec_seed[a] - prec_seed[b]
        out["differences_pp"][f"{a}_minus_{b}"] = {"est_pp": round(100 * float(dd.mean()), 2),
                                                   "ci95_pp": [round(100 * x, 2) for x in pct_ci(boot[a] - boot[b])],
                                                   "per_seed_pp": {k: (round(100 * v, 2) if k != "n_seeds" else v) for k, v in seed_summary(dd).items()}}
    json.dump(out, open(D.OUT / "a7_flames_causalcall.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("precision", "differences_pp")}, indent=1))


if __name__ == "__main__":
    main()
