"""v100_01 — out-of-fold predictions for every benchmark x model x split scheme x fold seed 0-49
(analysis notes, A1/A2/A5/A7; Amendment 1). All folds come from code/lib/splits.py.

Writes results/v100_corrected/oof/<benchmark>__<model>.npz (row keys + one (n_seeds, n_rows) float64
array per scheme) and <benchmark>__<model>.json (config, input hashes, leak reports, timings).
Usage: python code/1_core/v100_v104_corrected_pipeline/v100_01_oof.py [--seeds 50] [--workers 20] [--only NAME ...]

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_corrected/ (F17); amendments named in its code: Amendment 1, Amendment 3, Amendment 18, Amendment 4.
  Result: results/v100_crispri_fix/ (F12, F15, F16, F18, F23, F26, F27); amendments named in its code: Amendment 18.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_01_oof.py --seeds 50 --workers 20  (logged runtime 3 min, logs/v100/v100_01_oof.log)
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_01_oof.py --seeds 50 --workers 4 --only finngen__L2G_int finngen__ABC_int finngen__cS2G_int finngen__logistic_L2G finngen__ABC_int100 finngen_unique__ABC_int100  (logged runtime 21 s, logs/A18/v100_01_oof.log)
  Run: V100_CRISPRI_FIX=1 .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_01_oof.py --seeds 50 --workers 4 --only finngen__L2G_int finngen__ABC_int finngen__cS2G_int finngen__logistic_L2G finngen__ABC_int100 finngen_unique__ABC_int100  (logged runtime 21 s, logs/A18/v100_01_oof.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v100_01_oof.py
End of reproduction notes.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
from lib.splits import gene_components, leak_report, make_folds, oof_predict  # noqa: E402

OOF = D.OUT / "oof"


# ----------------------------------------------------------------------------- models
def xgb_factory(n_est, depth, seed, flames=False):
    import xgboost as xgb
    if flames:  # FLAMES grid centre, as v81/v82
        return lambda: xgb.XGBClassifier(objective="binary:logistic", eval_metric="rmse", n_estimators=100, max_depth=4,
                                         learning_rate=0.1, colsample_bytree=0.9, min_child_weight=4,
                                         random_state=seed, n_jobs=1, verbosity=0)
    return lambda: xgb.XGBClassifier(n_estimators=n_est, max_depth=depth, learning_rate=0.1, random_state=seed,
                                     n_jobs=1, verbosity=0)


def logistic_factory(seed):
    from sklearn.linear_model import LogisticRegression
    return lambda: LogisticRegression(max_iter=2000, random_state=seed)


# ----------------------------------------------------------------------------- jobs
def unique_loci(frame):
    _, lc = gene_components(frame)
    comp_size = {}
    for c in lc.values():
        comp_size[c] = comp_size.get(c, 0) + 1
    return sorted(l for l, c in lc.items() if comp_size[c] == 1)


def build_jobs():
    """name -> dict(frame_key, feats, model(kind,args), schemes)"""
    fg, m_fg = D.load_finngen(with_cs2g=True)
    e2g, e_feats, m_e = D.load_e2g()
    fl, fl_feats, m_fl = D.load_flames()
    global DATA_META
    DATA_META = {"finngen": m_fg, "e2g": m_e, "flames": m_fl, "finngen_unique": m_fg, "e2g_unique": m_e}
    fg_u = fg[fg.locus.isin(unique_loci(fg))].reset_index(drop=True)
    e2g_u = e2g[e2g.locus.isin(unique_loci(e2g))].reset_index(drop=True)
    frames = {"finngen": fg, "e2g": e2g, "flames": fl, "finngen_unique": fg_u, "e2g_unique": e2g_u}
    S4 = ["LOLO", "LOGO", "LOCO", "LOTO"]
    jobs = {
        "finngen__L2G_int": ("finngen", D.FG_FEATS["L2G_int"], ("xgb", 50, 3), S4),
        "finngen__ABC_int": ("finngen", D.FG_FEATS["ABC_int"], ("xgb", 50, 3), S4),
        "finngen__cS2G_int": ("finngen", D.FG_FEATS["cS2G_int"], ("xgb", 50, 3), S4),
        "finngen__logistic_L2G": ("finngen", D.FG_FEATS["L2G_int"], ("logistic",), ["LOLO", "LOGO"]),
        "e2g__XGB22": ("e2g", e_feats, ("xgb", 100, 3), S4),
        "flames__native": ("flames", fl_feats, ("flames",), ["LOLO", "LOGO", "LOCO"]),
        # A5 deployment ceiling (non-L2G models)
        "finngen__ABC_int100": ("finngen", D.FG_FEATS["ABC_int"], ("xgb", 100, 3), ["LOGO"]),           # design B
        "finngen_unique__ABC_int100": ("finngen_unique", D.FG_FEATS["ABC_int"], ("xgb", 100, 3), ["LOGO"]),  # design A
        "e2g_unique__XGB22": ("e2g_unique", e_feats, ("xgb", 100, 3), ["LOGO"]),                         # design A
    }
    return frames, jobs


_FRAMES = None
_JOBS = None
DATA_META = {}


def _init():
    global _FRAMES, _JOBS
    _FRAMES, _JOBS = build_jobs()


def _task(args):
    name, scheme, seed = args
    fkey, feats, model, _ = _JOBS[name]
    fr = _FRAMES[fkey]
    folds = make_folds(fr, scheme, seed=seed)
    if model[0] == "xgb":
        mk = xgb_factory(model[1], model[2], seed)
    elif model[0] == "flames":
        mk = xgb_factory(None, None, seed, flames=True)
    else:
        mk = logistic_factory(seed)
    t0 = time.time()
    pred = oof_predict(fr, feats, folds, mk)
    rep = leak_report(fr, folds) if seed == 0 else None
    return name, scheme, seed, pred, rep, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    OOF.mkdir(parents=True, exist_ok=True)
    frames, jobs = build_jobs()
    names = [n for n in jobs if a.only is None or n in a.only]
    seeds = list(range(a.seeds))
    tasks = [(n, s, sd) for n in names for s in jobs[n][3] for sd in seeds]
    print(f"[v100_01] {len(tasks)} tasks over {len(names)} jobs, seeds 0-{a.seeds - 1}, workers {a.workers}", flush=True)
    res = {n: {s: np.full((len(seeds), len(frames[jobs[n][0]])), np.nan) for s in jobs[n][3]} for n in names}
    reports = {n: {} for n in names}; secs = {n: 0.0 for n in names}
    t0 = time.time(); done = 0
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for name, scheme, seed, pred, rep, dt in ex.map(_task, tasks, chunksize=1):
            res[name][scheme][seed] = pred
            if rep is not None:
                reports[name][scheme] = rep
            secs[name] += dt; done += 1
            if done % 100 == 0:
                print(f"  {done}/{len(tasks)} tasks, {time.time() - t0:.0f}s", flush=True)
    import xgboost, sklearn, pandas
    for n in names:
        fkey, feats, model, schemes = jobs[n]
        fr = frames[fkey]
        for s in schemes:
            if np.isnan(res[n][s]).any():
                raise RuntimeError(f"{n} {s}: missing predictions")
        np.savez_compressed(OOF / f"{n}.npz", locus=fr["locus"].to_numpy(dtype="U"), gene=fr["gene"].to_numpy(dtype="U"),
                            y=fr["y"].to_numpy(), trait=fr["trait"].to_numpy(dtype="U"), chrom=fr["chrom"].to_numpy(dtype="U"),
                            seeds=np.array(seeds), **{s: res[n][s] for s in schemes})
        meta = {"job": n, "frame": fkey, "features": feats, "model": list(model), "schemes": schemes, "seeds": seeds,
                "n_rows": int(len(fr)), "n_loci": int(fr.locus.nunique()),
                "leak_report_seed0": reports[n], "data_inputs_sha256": DATA_META[fkey]["inputs"], "cpu_seconds": round(secs[n], 1),
                "versions": {"python": platform.python_version(), "xgboost": xgboost.__version__,
                             "sklearn": sklearn.__version__, "pandas": pandas.__version__, "numpy": np.__version__},
                "command": " ".join(sys.argv)}
        json.dump(meta, open(OOF / f"{n}.json", "w"), indent=1)
        print(f"[v100_01] wrote {n}: {len(fr)} rows, {fr.locus.nunique()} loci, schemes {schemes}, cpu {secs[n]:.0f}s")
    print(f"[v100_01] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
