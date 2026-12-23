"""v108_01 — A16 (analysis notes (A16_L2G_retrain)): L2G 25.12 retrained with and without its pQTL colocalisation
features, scored out-of-fold on the v107 M1 panel and compared with the nearest gene body.

Training data and hyperparameters: the published 25.12 model (Data/ot_l2g_model_25_12: train.parquet, classifier.skops,
config.json). Scoring features: OT 25.12 intermediate/l2g_feature_matrix (Data/ot_25_12/l2g_feature_matrix).
Arms: FULL (27 features), NOPQTL (4 pQTL features removed; decision arm), NOQTLCOLOC (12 colocalisation features removed).
Gates G0 (fidelity of the feature matrix and the published model) and G1 (FULL reproduces the published top gene).
Writes results/v108_l2g_retrain/{retrain.json, scores_<U>.parquet, panel_<U>.parquet}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v108_l2g_retrain/ (F3).
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v108_01_retrain.py  (logged runtime 4 min, logs/v108/v108_01_retrain_frozen.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v108_01_retrain.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO / "code/1_core/v105_v117_frozen_label_tests"))
sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))
import v102_lib as V  # noqa: E402
from v107_01_matched import RATERS, build, contam_set, rows_for  # noqa: E402
from v101_01_coverage import OT  # noqa: E402  (published l2g_prediction 25.12)

MODEL_DIR = REPO / "Data/ot_l2g_model_25_12"
FM_DIR = REPO / "Data/ot_25_12/l2g_feature_matrix"
OUT = REPO / "results/v108_l2g_retrain"
N_BOOT, BOOT_SEED = 2000, 20261221
PRIMARY_SEED = 777
SENS_SEEDS = list(range(1, 11))
N_FOLDS = 5
N_JOBS = 8
PQTL = ["pQtlColocClppMaximum", "pQtlColocH4Maximum", "pQtlColocClppMaximumNeighbourhood", "pQtlColocH4MaximumNeighbourhood"]
INDEP = ("coding_ind", "burden", "crispri")


# ----------------------------------------------------------------------------------------------- published model
def published_model():
    """Hyperparameters, feature list and booster of the published 25.12 model, read without unpickling."""
    cols = json.load(open(MODEL_DIR / "config.json"))["sklearn"]["columns"]
    if cols[:3] != ["studyLocusId", "geneId", "goldStandardSet"]:
        raise RuntimeError("unexpected config.json column layout")
    feats = cols[3:]
    z = zipfile.ZipFile(MODEL_DIR / "classifier.skops")
    schema = json.loads(z.read("schema.json"))
    if schema["__class__"] != "XGBClassifier":
        raise RuntimeError("classifier.skops is not an XGBClassifier")
    c = schema["content"]["content"]
    params = {k: json.loads(v["content"]) for k, v in c.items()
              if isinstance(v, dict) and v.get("is_json") and k in
              ("objective", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda",
               "scale_pos_weight", "random_state", "eval_metric", "n_estimators", "learning_rate", "tree_method")}
    params.update({k: json.loads(v["content"]) for k, v in c["kwargs"]["content"].items() if isinstance(v, dict) and v.get("is_json")})
    params = {k: v for k, v in params.items() if v is not None}
    bin_name = c["_Booster"]["content"]["content"]["handle"]["file"]
    b = xgb.Booster()
    b.__setstate__({"handle": bytearray(z.read(bin_name))})
    if b.num_features() != len(feats):
        raise RuntimeError("booster feature count != config feature count")
    return params, feats, b


def fit(X, y, params, seed, feats_idx):
    p = dict(params)
    p["random_state"] = int(seed)
    m = xgb.XGBClassifier(**p, n_jobs=N_JOBS)
    m.fit(X[:, feats_idx], y)
    return m


def check_training(tr, feats):
    """Wrong-input guard: labels must be 0/1 with >= 1 positive per locus; all features present and finite."""
    if set(tr.goldStandardSet.unique()) != {0, 1}:
        raise ValueError("goldStandardSet labels not 0/1")
    missing = [f for f in feats if f not in tr.columns]
    if missing:
        raise KeyError(f"training features missing: {missing}")
    if (tr.groupby("studyLocusId").goldStandardSet.max() < 1).any():
        raise ValueError("training locus without a positive")
    if not np.isfinite(tr[feats].to_numpy(np.float64)).all():
        raise ValueError("non-finite training feature")


# ----------------------------------------------------------------------------------------------- folds
def training_folds(tr):
    """Gene clusters of training loci (union-find over loci sharing any positive gene) assigned to N_FOLDS folds:
    largest cluster first (ties: smallest studyLocusId) to the fold with the fewest rows. Returns {studyLocusId: fold},
    {positive gene: set(folds)}."""
    pos = tr[tr.goldStandardSet == 1]
    loci = sorted(tr.studyLocusId.unique())
    idx = {s: i for i, s in enumerate(loci)}
    genes_by_locus = pos.groupby("studyLocusId").geneId.agg(lambda s: sorted(set(s))).to_dict()
    cl = V.gene_clusters([genes_by_locus.get(s, []) for s in loci])
    rows = tr.groupby("studyLocusId").size().to_dict()
    clus = {}
    for s, c in zip(loci, cl):
        clus.setdefault(int(c), []).append(s)
    order = sorted(clus.values(), key=lambda v: (-sum(rows[s] for s in v), min(v)))
    load = [0] * N_FOLDS
    fold_of = {}
    for members in order:
        f = int(np.argmin(load))
        for s in members:
            fold_of[s] = f
        load[f] += sum(rows[s] for s in members)
    gene_folds = {}
    for r in pos.itertuples(index=False):
        gene_folds.setdefault(r.geneId, set()).add(fold_of[r.studyLocusId])
    if len(fold_of) != len(idx):
        raise RuntimeError("fold assignment incomplete")
    return fold_of, gene_folds, load


# ----------------------------------------------------------------------------------------------- panel
def panel(u, contam):
    """v107 M1 primary rows with locus index kept; asserted identical to v107 rows_for."""
    L = build(u, RATERS)
    recs = []
    for s in V.SOURCES:
        if s in ("clingen", "chembl"):
            continue
        called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]
        ys = {k: V.correctness(L[col], called) for k, col in RATERS.items()}
        ok = np.all(np.column_stack([~np.isnan(y) for y in ys.values()]), axis=1)
        ok &= np.array([c not in contam if c is not None else False for c in called])
        for i in np.nonzero(ok)[0]:
            recs.append({"i": int(i), "source": s, "called": called[i], **{k: ys[k][i] for k in RATERS}})
    P = pd.DataFrame(recs)
    R = rows_for(L, RATERS, contam, True)
    if len(R) != len(P) or not (R.source.to_numpy() == P.source.to_numpy()).all() or \
            not np.allclose(R[list(RATERS)].to_numpy(float), P[list(RATERS)].to_numpy(float)):
        raise RuntimeError(f"{u}: panel differs from v107 rows_for")
    P["studyLocusId"] = L.studyLocusId.to_numpy()[P.i]
    return L, P


def load_fm(sls, feats):
    files = sorted(glob.glob(str(FM_DIR / "*.parquet")))
    expected = open(FM_DIR / ".files").read().split()
    done = [f for f in files if Path(f + ".done").exists()]
    if len(done) != len(expected) or len(files) != len(expected):
        raise RuntimeError(f"feature matrix incomplete: {len(done)}/{len(expected)}")
    t = ds.dataset(files, format="parquet").to_table(columns=["studyLocusId", "geneId", "isProteinCoding"] + feats,
                                                     filter=pc.field("studyLocusId").isin(sorted(sls))).to_pandas()
    if t.duplicated(["studyLocusId", "geneId"]).any():
        raise RuntimeError("duplicate (studyLocusId, geneId) in feature matrix")
    t = t[t.isProteinCoding == 1].drop(columns="isProteinCoding")
    t[feats] = t[feats].astype(np.float32).fillna(0.0)  # gentropy L2GPrediction: fill_na() before predict
    return t.reset_index(drop=True)


def credible_variants(sls):
    """{studyLocusId: set of credible-set variant ids}; every requested id must be found."""
    out = {}
    for f in sorted(glob.glob(str(OT / "credible_set_25.12" / "*.parquet"))):  # one file at a time (memory)
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "variantId", "locus"],
                                                     filter=pc.field("studyLocusId").isin(sorted(sls)))
        for r in t.to_pylist():
            out[r["studyLocusId"]] = {r["variantId"]} | {x["variantId"] for x in (r["locus"] or [])}
    if set(sls) - set(out):
        raise RuntimeError(f"{len(set(sls) - set(out))} credible sets without variants")
    return out


def tops(fm, score, L, P):
    """Top gene set per panel row among feature-matrix genes that are v102 candidates of the locus."""
    s = pd.Series(score, index=pd.MultiIndex.from_arrays([fm.studyLocusId, fm.geneId]))
    by = {k: g.droplevel(0) for k, g in s.groupby(level=0)}
    out = []
    for i, sl in zip(P.i, P.studyLocusId):
        g = by.get(sl)
        cand = set(L.candidates.iat[i])
        if g is None:
            out.append([]); continue
        g = g[g.index.isin(cand)]
        out.append(sorted(g.index[g.to_numpy() == g.max()]) if len(g) else [])
    return out


# ----------------------------------------------------------------------------------------------- analysis
def analyse(P, cols, contrasts, groups_spec):
    out = {}
    for g, mask in groups_spec(P).items():
        sub = P[mask]
        if len(sub) < (1 if g.startswith("POOLED") or g == "INDEP" else 10):
            continue
        genes = [sorted(set([c]) | set().union(*[set(t) for t in tl]))
                 for c, tl in zip(sub.called, zip(*[sub[f"pick_{k}"] for k in cols]))]
        cl = V.gene_clusters(genes)
        M = sub[cols].to_numpy(float)
        reps = np.array([(m[:, None] * M).sum(0) / m.sum() for m in V.boot_multiplicities(cl, N_BOOT, BOOT_SEED)])
        acc = M.mean(0)
        e = {"n": int(len(sub)), "n_clusters": int(len(np.unique(cl))), "top1": {k: round(float(acc[j]), 4) for j, k in enumerate(cols)}}
        for a, b in contrasts:
            ja, jb = cols.index(a), cols.index(b)
            d = reps[:, ja] - reps[:, jb]
            e[f"{a}-{b}"] = {"diff_pp": round(100 * float(acc[ja] - acc[jb]), 2), "diff_pp_exact": 100 * float(acc[ja] - acc[jb]),
                             "ci95_exact": [100 * float(np.percentile(d, 2.5)), 100 * float(np.percentile(d, 97.5))],
                             "ci95_pp": [round(100 * float(np.percentile(d, 2.5)), 2), round(100 * float(np.percentile(d, 97.5)), 2)]}
        out[g] = e
    return out


def groups(P):
    g = {"POOLED": np.ones(len(P), bool), "INDEP": P.source.isin(INDEP).to_numpy()}
    for s in P.source.unique():
        g[s] = (P.source == s).to_numpy()
    return g


def decide(a):
    p, ind = a["pqtl_coloc"], a["INDEP"]
    AF, AN = p["FULL-body"]["diff_pp_exact"], p["NOPQTL-body"]["diff_pp_exact"]
    dp = p["FULL-NOPQTL"]; di = ind["FULL-NOPQTL"]
    frac = (AF - AN) / AF if AF != 0 else float("nan")
    (lo_p, hi_p), (lo_i, hi_i) = dp["ci95_exact"], di["ci95_exact"]  # unrounded bounds (A16.2)
    eq = lo_i > -2 and hi_i < 2
    if frac > 0.5 and lo_p > 0 and eq:
        v = "shared evidence confirmed"
    elif lo_p <= 0 <= hi_p or frac < 0.25:
        v = "not confirmed"
    else:
        v = "mixed"
    return {"A_F_pp": round(AF, 2), "A_N_pp": round(AN, 2), "Dp_pp": dp["diff_pp"], "Dp_ci95_pp": dp["ci95_pp"],
            "frac": round(frac, 3), "Di_pp": di["diff_pp"], "Di_ci95_pp": di["ci95_pp"], "Di_inside_pm2": bool(eq), "verdict": v}


# ----------------------------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    params, feats, booster = published_model()
    arms = {"FULL": feats, "NOPQTL": [f for f in feats if f not in PQTL],
            "NOQTLCOLOC": [f for f in feats if "QtlColoc" not in f]}
    if len(arms["NOPQTL"]) != 23 or len(arms["NOQTLCOLOC"]) != 15 or len(feats) != 27:
        raise RuntimeError("feature arm sizes wrong")
    tr = pd.read_parquet(MODEL_DIR / "train.parquet")
    check_training(tr, feats)
    Xtr = tr[feats].apply(pd.to_numeric).to_numpy(np.float32)
    ytr = tr.goldStandardSet.to_numpy()
    fold_of, gene_folds, fold_rows = training_folds(tr)
    tr_fold = tr.studyLocusId.map(fold_of).to_numpy()
    contam = contam_set()
    res = {"params": params, "features": feats, "arms": {k: [f for f in feats if f not in v] for k, v in arms.items()},
           "fold_rows": fold_rows, "n_train_rows": int(len(tr)), "n_train_loci": int(tr.studyLocusId.nunique()),
           "input_sha256": {str(f.relative_to(REPO)): hashlib.sha256(f.read_bytes()).hexdigest() for f in
                            [MODEL_DIR / "train.parquet", MODEL_DIR / "classifier.skops", REPO / "results/v107/matched.json"]
                            + [REPO / f"results/v102/{k}_{u}.parquet" for k in ("loci", "coloc_calls", "cs2g_picks") for u in ("UKB", "FinnGen")]},
           "xgboost": xgb.__version__, "numpy": np.__version__, "pandas": pd.__version__, "python": sys.version.split()[0]}

    # refit check: FULL seed 777 on all training rows must equal the published booster
    m_chk = fit(Xtr, ytr, params, PRIMARY_SEED, np.arange(len(feats)))
    te = pd.read_parquet(MODEL_DIR / "test.parquet")
    Xte = te[feats].to_numpy(np.float32)
    res["refit_vs_published_test_maxabs"] = float(np.abs(m_chk.predict_proba(Xte)[:, 1] - booster.predict(xgb.DMatrix(Xte))).max())

    panels, fms = {}, {}
    for u in ("UKB", "FinnGen"):
        L, P = panel(u, contam)
        fm = load_fm(set(P.studyLocusId), feats)
        panels[u], fms[u] = (L, P), fm
        # ---- G0: published model on the feature matrix vs published scores and tops
        pub = booster.predict(xgb.DMatrix(fm[feats].to_numpy(np.float32)))
        l2g = ds.dataset(sorted(glob.glob(str(OT) + "/*.parquet")), format="parquet").to_table(
            columns=["studyLocusId", "geneId", "score"], filter=pc.field("studyLocusId").isin(sorted(set(P.studyLocusId)))).to_pandas()
        mm = l2g.merge(fm[["studyLocusId", "geneId"]].assign(pub=pub), on=["studyLocusId", "geneId"], how="left", validate="one_to_one")
        top_pub = tops(fm, pub, L, P)
        g0 = {"published_pairs": int(len(mm)), "pairs_missing_in_fm": int(mm.pub.isna().sum()),
              "max_abs_score_diff": float(np.nanmax(np.abs(mm.pub - mm.score))) if len(mm) else None,
              "rows_top_equal_published": int(sum(a == list(b) for a, b in zip(top_pub, L.l2g_top.iloc[P.i]))), "rows": int(len(P)),
              "panel_loci": int(P.studyLocusId.nunique()), "panel_loci_in_fm": int(P.studyLocusId[P.studyLocusId.isin(set(fm.studyLocusId))].nunique())}
        g0["passes"] = bool(g0["pairs_missing_in_fm"] == 0 and g0["max_abs_score_diff"] <= 1e-6 and g0["rows_top_equal_published"] == g0["rows"])
        res.setdefault(u, {})["G0"] = g0
        print(u, "G0", json.dumps(g0), flush=True)
        if not g0["passes"]:
            json.dump(res, open(OUT / "retrain.json", "w"), indent=1, default=float)
            raise SystemExit(f"{u}: G0 failed; stopping as registered")
        # at-risk rows -> folds to exclude
        excl = []
        for sl, c in zip(P.studyLocusId, P.called):
            f = set()
            if sl in fold_of:
                f.add(fold_of[sl])
            f |= gene_folds.get(c, set())
            excl.append(tuple(sorted(f)))
        P["excl_folds"] = excl
        res[u]["at_risk_rows"] = int(sum(len(e) > 0 for e in excl))
        res[u]["at_risk_by_locus"] = int(P.studyLocusId.isin(set(fold_of)).sum())
        res[u]["at_risk_by_gene"] = int(P.called.isin(set(gene_folds)).sum())
        res[u]["excl_fold_sets"] = {",".join(map(str, k)) if k else "none": int(v) for k, v in pd.Series(excl).value_counts().items()}

    panel_sl = set().union(*[set(P.studyLocusId) for _, P in panels.values()])
    panel_genes = set().union(*[set(P.called) for _, P in panels.values()])
    tr_sl = set(tr.studyLocusId)
    vs = credible_variants(panel_sl | tr_sl)
    pv = set().union(*[vs[s] for s in panel_sl])
    drop_sl = {s for s in tr_sl if s in panel_sl or vs[s] & pv}
    strict = ~(tr.studyLocusId.isin(drop_sl) | tr.geneId.isin(panel_genes)).to_numpy()
    res["strict_training"] = {"rows_kept": int(strict.sum()), "loci_dropped_shared_variant": len(drop_sl),
                              "positives_kept": int(ytr[strict].sum()), "panel_called_genes": len(panel_genes)}
    print("STRICT training", json.dumps(res["strict_training"]), flush=True)

    def score_arm(u, arm, seed):
        L, P = panels[u]
        fm = fms[u]
        fi = np.array([feats.index(f) for f in arms[arm]])
        Xfm = fm[feats].to_numpy(np.float32)[:, fi]
        base = fit(Xtr, ytr, params, seed, fi).predict_proba(Xfm)[:, 1]
        picks = tops(fm, base, L, P)
        for ex in sorted(set(P.excl_folds) - {()}):
            keep = ~np.isin(tr_fold, list(ex))
            s_ex = fit(Xtr[keep], ytr[keep], params, seed, fi).predict_proba(Xfm)[:, 1]
            t_ex = tops(fm, s_ex, L, P)
            for j in np.nonzero(np.array([e == ex for e in P.excl_folds]))[0]:
                picks[j] = t_ex[j]
        if any(len(p) == 0 for p in picks):
            raise RuntimeError(f"{u} {arm}: retrained arm without a pick on a panel row")
        return picks

    for u in ("UKB", "FinnGen"):
        L, P = panels[u]
        for k, col in (("TSS", "nearest1"), ("body", "nearest_body"), ("L2G", "l2g_top"), ("cS2G", "cs2g_top")):
            P[f"pick_{k}"] = [list(x) for x in L[col].iloc[P.i]]
        for arm in arms:
            P[f"pick_{arm}"] = score_arm(u, arm, PRIMARY_SEED)
            P[arm] = V.correctness(P[f"pick_{arm}"], P.called.tolist())
        # G1
        lo = P.drop_duplicates("studyLocusId")
        agree = float(np.mean([a == b for a, b in zip(lo.pick_FULL, lo.pick_L2G)]))
        res[u]["G1_agreement_FULL_vs_published"] = round(agree, 4)
        res[u]["G1_rows_agreement"] = round(float(np.mean([a == b for a, b in zip(P.pick_FULL, P.pick_L2G)])), 4)
        res[u]["G1_loci"] = int(len(lo))
        res[u]["G1_status"] = "pass" if agree >= 0.90 else ("proceed (80-90%)" if agree >= 0.80 else "FAIL")
        print(u, "G1", agree, res[u]["G1_status"], flush=True)
        if res[u]["G1_status"] == "FAIL" and u == "UKB":
            json.dump(res, open(OUT / "retrain.json", "w"), indent=1, default=float)
            raise SystemExit("UKB: G1 < 80%; stopping as registered, no decision")
        cols = ["TSS", "body", "L2G", "cS2G", "FULL", "NOPQTL", "NOQTLCOLOC"]
        contr = [("L2G", "body"), ("FULL", "body"), ("NOPQTL", "body"), ("NOQTLCOLOC", "body"), ("FULL", "NOPQTL"),
                 ("FULL", "NOQTLCOLOC"), ("FULL", "L2G"), ("NOPQTL", "L2G"), ("NOQTLCOLOC", "L2G"), ("body", "TSS")]
        a = analyse(P, cols, contr, groups)
        res[u]["primary_seed777"] = a
        ref = json.load(open(REPO / "results/v107/matched.json"))[u]["primary_with_L2G_exclusions"]
        for g in ["POOLED"] + [s for s in P.source.unique() if s in a]:
            if a[g]["n"] != ref[g]["n"] or a[g]["L2G-body"]["diff_pp"] != ref[g]["L2G-body"]["diff_pp"]:
                raise RuntimeError(f"{u} {g}: published L2G - body does not reproduce v107")
        res[u]["v107_point_estimates_reproduced"] = True
        if res[u]["G1_status"] != "FAIL":
            res[u]["decision_quantities"] = decide(a)
        # POST HOC sensitivity STRICT (A16.2): no label about any panel called gene, no training set sharing a variant with the panel
        Q = P.copy()
        for arm in arms:
            fi = np.array([feats.index(f) for f in arms[arm]])
            sc = fit(Xtr[strict], ytr[strict], params, PRIMARY_SEED, fi).predict_proba(fms[u][feats].to_numpy(np.float32)[:, fi])[:, 1]
            Q[f"pick_{arm}"] = tops(fms[u], sc, L, P)
            if any(len(x) == 0 for x in Q[f"pick_{arm}"]):
                raise RuntimeError(f"{u} {arm} STRICT: no pick")
            Q[arm] = V.correctness(Q[f"pick_{arm}"], Q.called.tolist())
            P[f"pick_strict_{arm}"] = Q[f"pick_{arm}"]
        sa = analyse(Q, cols, contr, groups)
        res[u]["posthoc_strict"] = {"estimates": sa, "quantities": decide(sa), "FULL_agrees_published_top_rows":
                                    round(float(np.mean([a_ == b_ for a_, b_ in zip(Q.pick_FULL, Q.pick_L2G)])), 4)}
        print(u, "STRICT", json.dumps(res[u]["posthoc_strict"]["quantities"]), flush=True)
        # seed spread
        sens = {}
        for sd in SENS_SEEDS:
            Q = P[["source", "called", "pick_TSS", "pick_body", "pick_L2G", "pick_cS2G", "TSS", "body", "L2G", "cS2G"]].copy()
            for arm in ("FULL", "NOPQTL"):
                Q[f"pick_{arm}"] = score_arm(u, arm, sd)
                Q[arm] = V.correctness(Q[f"pick_{arm}"], Q.called.tolist())
            aa = analyse(Q, ["TSS", "body", "L2G", "cS2G", "FULL", "NOPQTL"],
                         [("FULL", "body"), ("NOPQTL", "body"), ("FULL", "NOPQTL")],
                         lambda X: {"INDEP": X.source.isin(INDEP).to_numpy(), "pqtl_coloc": (X.source == "pqtl_coloc").to_numpy()})
            sens[sd] = decide(aa)
            print(u, "seed", sd, json.dumps(sens[sd]), flush=True)
        res[u]["seed_sensitivity"] = sens
        if "decision_quantities" in res[u]:
            v0 = res[u]["decision_quantities"]["verdict"]
            nd = sum(s["verdict"] != v0 for s in sens.values())
            res[u]["seed_verdict_disagreements"] = nd
            res[u]["seed_unstable"] = bool(nd > 2)
        P.drop(columns=["excl_folds"]).assign(excl_folds=[",".join(map(str, e)) for e in P.excl_folds]).to_parquet(OUT / f"panel_{u}.parquet", index=False)
    res["registered_decision_UKB"] = res["UKB"]["decision_quantities"]["verdict"] + (" (SEED-UNSTABLE)" if res["UKB"]["seed_unstable"] else "")
    json.dump(res, open(OUT / "retrain.json", "w"), indent=1, default=float)
    print("DECISION UKB:", res["registered_decision_UKB"], json.dumps(res["UKB"].get("decision_quantities")), flush=True)


if __name__ == "__main__":
    main()
