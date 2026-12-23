"""v110_01 — independent check of Amendment 18 (no import of v100_*, lib.splits, lib.evalstats or v102_*): labels derived from
the PUBLISHED training file (Regulated pairs), own gene components (scipy connected components), own LOLO / strict LOGO folds,
own XGBoost refit for seeds 0-49, own top-1 with fractional ties; the claim 1 point estimate, AUPRC is not rechecked. Own
recomputation of the FinnGen part of C. Writes results/v100_crispri_fix/verify.json; exit 1 on failure.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_corrected/ (F17); amendments named in its code: Amendment 1, Amendment 3, Amendment 18, Amendment 4.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_crispri_fix.
  Raw inputs named in this file or its imports: Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz.
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v110_01_verify.py <scratch folder>  (logged runtime 7 s, logs/A18/v110_01_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v110_01_verify.py
End of reproduction notes.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import KFold

REPO = Path(__file__).resolve().parents[3]
T = REPO / "results/00_intermediates"
N = REPO / "results/v100_crispri_fix"
FE = ["distance_score", "PoPS_Score", "MAGMA_Z", "l2g_2025_score"]


def frame():
    s = pd.read_csv(T / "benchmark/tables/benchmark_scored.tsv", sep="\t", low_memory=False)
    p = pd.read_csv(REPO / "Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz", sep="\t", low_memory=False)
    t = pd.read_csv(T / "benchmark/tables/crispr_ground_truth_k562.tsv", sep="\t")
    reg = set(p.loc[p.Regulated.astype(str).str.upper() == "TRUE", "measuredGeneSymbol"]); neg = set(t.loc[t.is_high_conf_negative, "gene_symbol"])
    s = s[s.gene_name.isin(reg | neg)].copy()
    s["y"] = s.gene_name.isin(reg).astype(int)
    l = pd.read_csv(T / "revision_v3/benchmark_with_l2g_2025.tsv", sep="\t", usecols=["locus_id", "gene_name", "l2g_2025_score"], low_memory=False)
    s = s.merge(l, on=["locus_id", "gene_name"], how="left")
    s["pops_raw"] = pd.to_numeric(s.PoPS_Score, errors="coerce")
    for c in FE:
        s[c] = pd.to_numeric(s[c], errors="coerce").fillna(0.0)
    return s[s.groupby("locus_id").y.transform("max") == 1].reset_index(drop=True)


def top1(y, sc, loc):
    out = {}
    for k in np.unique(loc):
        m = loc == k; v = sc[m]
        out[k] = y[m][v == v.max()].mean()
    return pd.Series(out)


F = None


def one(seed):
    global F
    import xgboost as xgb
    if F is None:
        F = frame()
    f = F; loc = f.locus_id.to_numpy(str); gene = f.gene_name.to_numpy(str); y = f.y.to_numpy(); X = f[FE]
    ps = f[f.y == 1]; gl, gi = np.unique(ps.gene_name.to_numpy(str), return_inverse=True); ll, li = np.unique(ps.locus_id.to_numpy(str), return_inverse=True)
    n = len(gl) + len(ll); _, lab = connected_components(coo_matrix((np.ones(len(gi)), (gi, li + len(gl))), shape=(n, n)), directed=False)
    name = {c: min(gl[lab[:len(gl)] == c].tolist()) for c in np.unique(lab[:len(gl)])}
    cg = {g: name[lab[i]] for i, g in enumerate(gl)}; cl = {l: name[lab[len(gl) + i]] for i, l in enumerate(ll)}
    lc = np.array([cl[l] for l in loc]); gc = np.array([cg.get(g, "") for g in gene])
    r = []
    for keys, rowkey, block in ((np.array(sorted(ll)), loc, False), (np.array(sorted(name.values())), lc, True)):
        pred = np.full(len(f), np.nan)
        for _, te in KFold(5, shuffle=True, random_state=seed).split(keys):
            test = np.isin(rowkey, keys[te]); train = ~test
            if block:
                train &= ~np.isin(gc, keys[te])
            m = xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=seed, n_jobs=1, verbosity=0)
            pred[test] = m.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        r.append(top1(y, pred, loc).mean())
    return r[0], r[1], len(ll), len(name)


def main():
    fails = []
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(one, range(50)))
    P = json.load(open(N / "stats_finngen__L2G_int.json"))
    ind = 100 * (np.mean([r[0] for r in R]) - np.mean([r[1] for r in R])); pipe = P["differences"]["LOLO_minus_LOGO"]["est_pp"]
    res = {"claim1_indep_pp": round(ind, 3), "claim1_pipeline_pp": pipe, "n_loci": [R[0][2], P["n_loci"]], "n_components": [R[0][3], P["n_components"]]}
    if abs(ind - pipe) > 0.05 or R[0][2] != P["n_loci"] or R[0][3] != P["n_components"]:
        fails.append("claim 1 differs")
    f = frame(); d = []
    for _, g in f.groupby("locus_id"):
        if g.pops_raw.notna().sum() == 0:
            continue
        a = g[g.pops_raw == g.pops_raw.max()]; b = g[g.distance_score == g.distance_score.max()]
        if not set(a.gene_name) & set(b.gene_name):
            d.append(a.y.mean() - b.y.mean())
    C = json.load(open(N / "C.json"))["per_source"]["FinnGen CRISPRi"]
    res["C_finngen"] = {"indep": [len(d), round(100 * float(np.mean(d)), 2)], "pipeline": [C["n_discordant"], C["diff_pp"]]}
    if len(d) != C["n_discordant"] or abs(100 * np.mean(d) - C["diff_pp"]) > 0.01:
        fails.append("C differs")
    # unaffected benchmarks must give identical statistics; control refit must equal the deposited old predictions
    O = REPO / "results/v100_corrected"
    for j in ("stats_e2g__XGB22", "stats_flames__native"):
        a, b = (json.load(open(x / f"{j}.json")) for x in (O, N)); [x.pop("wall_seconds", None) for x in (a, b)]
        res[j + "_identical"] = a == b
        if a != b:
            fails.append(j + " changed")
    a, b = (np.load(x / "finngen__L2G_int.npz") for x in (O / "oof", Path(sys.argv[1]) / "oof"))
    res["control_old_labels_max_abs_diff"] = max(float(np.abs(a[s] - b[s]).max()) for s in ("LOLO", "LOGO", "LOCO", "LOTO"))
    if res["control_old_labels_max_abs_diff"] > 0:
        fails.append("control refit differs from deposited predictions")
    res["failures"] = fails; res["all_pass"] = not fails
    json.dump(res, open(N / "verify.json", "w"), indent=1); print(json.dumps(res, indent=1)); sys.exit(bool(fails))


if __name__ == "__main__":
    main()
