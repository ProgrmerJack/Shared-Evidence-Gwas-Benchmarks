"""v108_03 — independent recomputation of the A16 headline numbers (results/v108_l2g_retrain/retrain.json) plus boundary
and wrong-input tests of v108_01. Independent route: panel rebuilt with a vectorised pandas rule from the v102 locus
tables (not v107 rows_for), hyperparameters re-read from classifier.skops/schema.json by a separate parser, training
clusters from scipy connected components, models fitted with the native xgboost.train API (not XGBClassifier), top genes
via pandas groupby/transform, point estimates as plain means. Writes results/v108_l2g_retrain/verify.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v108_l2g_retrain/ (F3).
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v108_03_verify.py  (logged runtime 87 s, logs/v108/v108_03_verify_frozen.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v108_03_verify.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v108_l2g_retrain"
MD = REPO / "Data/ot_l2g_model_25_12"
FMD = REPO / "Data/ot_25_12/l2g_feature_matrix"
SRC = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri"]


def params_from_schema():
    z = zipfile.ZipFile(MD / "classifier.skops")
    s = json.loads(z.read("schema.json"))["content"]["content"]
    g = lambda k: json.loads(s[k]["content"])  # noqa: E731
    eta = json.loads(s["kwargs"]["content"]["eta"]["content"])
    p = {"objective": g("objective"), "max_depth": g("max_depth"), "min_child_weight": g("min_child_weight"),
         "subsample": g("subsample"), "colsample_bytree": g("colsample_bytree"), "alpha": g("reg_alpha"),
         "lambda": g("reg_lambda"), "scale_pos_weight": g("scale_pos_weight"), "eta": eta, "eval_metric": g("eval_metric"),
         "nthread": 8, "tree_method": "hist"}
    n = g("n_estimators")
    return p, (100 if n is None else n)


def train_native(X, y, p, seed, n_rounds):
    q = dict(p, seed=int(seed))
    return xgb.train(q, xgb.DMatrix(X, label=y), num_boost_round=n_rounds)


def contam():
    sys.path.insert(0, str(REPO / "code/1_core/v105_v117_frozen_label_tests")); sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))
    from v107_01_matched import contam_set
    return contam_set()


def panel(u, cg):
    L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet")
    c = pd.read_parquet(REPO / f"results/v102/coloc_calls_{u}.parquet")
    L = L.merge(c, on="studyLocusId", how="left", validate="many_to_one")
    cp = pd.read_parquet(REPO / f"results/v102/cs2g_picks_{u}.parquet")
    assert (cp.locus.to_numpy() == L.locus.to_numpy()).all()
    L["cs2g_top"] = cp.cs2g_top.to_numpy()
    tol = lambda x: list(x) if isinstance(x, (list, np.ndarray)) else []  # noqa: E731
    for col in ["nearest1", "nearest_body", "l2g_top", "cs2g_top", "candidates"] + [f"call_{s}" for s in SRC]:
        L[col] = L[col].apply(tol)
    rows = []
    for s in SRC:
        sub = L[L[f"call_{s}"].str.len() == 1].copy()
        sub["called"] = sub[f"call_{s}"].str[0]
        sub = sub[(sub.nearest1.str.len() > 0) & (sub.nearest_body.str.len() > 0) & (sub.l2g_top.str.len() > 0)
                  & (sub.cs2g_top.str.len() > 0) & ~sub.called.isin(cg)]
        rows.append(sub.assign(source=s, li=sub.index.to_numpy()))
    return L, pd.concat(rows, ignore_index=True)


def corr(picks, called):
    return np.array([(1.0 / len(p)) if c in p else 0.0 for p, c in zip(picks, called)])


def top_sets(fm, score, P):
    d = fm[["studyLocusId", "geneId"]].assign(s=score)
    d = d[d.s == d.groupby("studyLocusId").s.transform("max")]
    t = d.groupby("studyLocusId").geneId.agg(lambda x: sorted(x)).to_dict()
    return t


def main():
    res = {"tests": {}}
    R = json.load(open(OUT / "retrain.json"))
    feats = json.load(open(MD / "config.json"))["sklearn"]["columns"][3:]
    p, nr = params_from_schema()
    tr = pd.read_parquet(MD / "train.parquet")
    X = tr[feats].to_numpy(np.float32); y = tr.goldStandardSet.to_numpy()
    # clusters via connected components on locus-gene bipartite graph of positives
    loci = np.array(sorted(tr.studyLocusId.unique())); li = {s: i for i, s in enumerate(loci)}
    pos = tr[tr.goldStandardSet == 1]
    gl = sorted(pos.geneId.unique()); gi = {g: i for i, g in enumerate(gl)}
    A = coo_matrix((np.ones(len(pos)), (pos.studyLocusId.map(li).to_numpy(), len(loci) + pos.geneId.map(gi).to_numpy())),
                   shape=(len(loci) + len(gl),) * 2)
    _, lab = connected_components(A, directed=False)
    lab = lab[:len(loci)]
    nrow = tr.groupby("studyLocusId").size().reindex(loci).to_numpy()
    cl = pd.DataFrame({"sl": loci, "c": lab, "n": nrow})
    agg = cl.groupby("c").agg(n=("n", "sum"), m=("sl", "min")).sort_values(["n", "m"], ascending=[False, True])
    load = np.zeros(5); fold_c = {}
    for c, r in agg.iterrows():
        f = int(np.argmin(load)); fold_c[c] = f; load[f] += r.n
    fold = dict(zip(cl.sl, cl.c.map(fold_c)))
    gfold = pos.assign(f=pos.studyLocusId.map(fold)).groupby("geneId").f.agg(lambda x: tuple(sorted(set(x)))).to_dict()
    res["fold_rows_match"] = bool(list(map(int, load)) == R["fold_rows"])
    cg = contam()
    for u in ("UKB", "FinnGen"):
        L, P = panel(u, cg)
        files = sorted(glob.glob(str(FMD / "*.parquet")))
        fm = ds.dataset(files, format="parquet").to_table(filter=pc.field("studyLocusId").isin(sorted(set(P.studyLocusId)))).to_pandas()
        fm = fm[fm.isProteinCoding == 1].reset_index(drop=True)
        fm_all = fm
        cand = {sl: set(c) for sl, c in zip(L.studyLocusId, L.candidates)}
        fm = fm[[g in cand.get(s, ()) for s, g in zip(fm.studyLocusId, fm.geneId)]].reset_index(drop=True)  # same candidates per credible set
        P["ex"] = [tuple(sorted(({fold[s]} if s in fold else set()) | set(gfold.get(c, ())))) for s, c in zip(P.studyLocusId, P.called)]
        out = {"n_rows": int(len(P)), "n_by_source": P.source.value_counts().to_dict()}
        picks = {}
        # G0: published booster, rebuilt from its serialized bytes, against the published scores
        zf = zipfile.ZipFile(MD / "classifier.skops"); bst = xgb.Booster()
        bst.__setstate__({"handle": bytearray(zf.read([n for n in zf.namelist() if n.endswith(".bin")][0]))})
        pb = ds.dataset(sorted(glob.glob(str(Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction") + "/*.parquet")),
                        format="parquet").to_table(columns=["studyLocusId", "geneId", "score"],
                                                   filter=pc.field("studyLocusId").isin(sorted(set(P.studyLocusId)))).to_pandas()
        j0 = pb.merge(fm_all[["studyLocusId", "geneId"]].assign(s=bst.predict(xgb.DMatrix(fm_all[feats].to_numpy(np.float32)))), how="left",
                      on=["studyLocusId", "geneId"], validate="one_to_one")
        out["G0"] = {"pairs": int(len(j0)), "missing": int(j0.s.isna().sum()), "max_abs_diff": float((j0.s - j0.score).abs().max())}
        ref = pd.read_parquet(OUT / f"panel_{u}.parquet")
        key = ["i", "source"]
        ref = P[["li", "source"]].rename(columns={"li": "i"}).merge(ref, on=key, how="left", validate="one_to_one")
        # strict training rows (A16.2), variants read with pandas explode rather than per-record sets
        if u == "UKB":
            both = {w: panel(w, cg)[1] for w in ("UKB", "FinnGen")}
            psl = set(both["UKB"].studyLocusId) | set(both["FinnGen"].studyLocusId); pg = set(both["UKB"].called) | set(both["FinnGen"].called)
            parts = []
            for f in sorted(glob.glob(str(Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction/credible_set_25.12") + "/*.parquet")):
                c = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "variantId", "locus"],
                                                             filter=pc.field("studyLocusId").isin(sorted(psl | set(tr.studyLocusId)))).to_pandas()
                c["v"] = [[x["variantId"] for x in (l if l is not None else [])] + [w] for l, w in zip(c.locus, c.variantId)]
                parts.append(c[["studyLocusId", "v"]].explode("v"))
            vv = pd.concat(parts, ignore_index=True)
            shared = set(vv[vv.v.isin(set(vv[vv.studyLocusId.isin(psl)].v))].studyLocusId)
            strict = (~tr.studyLocusId.isin(shared) & ~tr.geneId.isin(pg)).to_numpy()
            res["strict_rows_match"] = bool(int(strict.sum()) == R["strict_training"]["rows_kept"])
        same = {}
        for arm, drop in (("FULL", []), ("NOPQTL", [f for f in feats if f.startswith("pQtlColoc")]), ("NOQTLCOLOC", [f for f in feats if "QtlColoc" in f])):
            fi = [f for f in feats if f not in drop]
            Xa = tr[fi].to_numpy(np.float32); Xf = fm[fi].to_numpy(np.float32)
            base = top_sets(fm, train_native(Xa, y, p, 777, nr).predict(xgb.DMatrix(Xf)), P)
            pk = [base.get(s, []) for s in P.studyLocusId]
            for ex in sorted(set(P.ex) - {()}):
                keep = ~tr.studyLocusId.map(fold).isin(ex).to_numpy()
                t = top_sets(fm, train_native(Xa[keep], y[keep], p, 777, nr).predict(xgb.DMatrix(Xf)), P)
                for j in np.nonzero((P.ex == ex).to_numpy())[0]:
                    pk[j] = t.get(P.studyLocusId.iat[j], [])
            picks[arm] = pk
            same[arm] = bool(all(a == list(b) for a, b in zip(pk, ref[f"pick_{arm}"])))
            if arm != "NOQTLCOLOC":
                t = top_sets(fm, train_native(Xa[strict], y[strict], p, 777, nr).predict(xgb.DMatrix(Xf)), P)
                same[f"strict_{arm}"] = bool(all(t.get(a, []) == list(b) for a, b in zip(P.studyLocusId, ref[f"pick_strict_{arm}"])))
            P[arm] = corr(pk, P.called)
        P["body"] = corr(P.nearest_body, P.called); P["L2G"] = corr(P.l2g_top, P.called)
        lo = P.drop_duplicates("studyLocusId")
        out["G1"] = float(np.mean([a == list(b) for a, b in zip([picks["FULL"][i] for i in lo.index], lo.l2g_top)]))
        est = {}
        for g, sub in [("POOLED", P), ("INDEP", P[P.source.isin(["coding_ind", "burden", "crispri"])])] + [(s, P[P.source == s]) for s in SRC]:
            est[g] = {k: round(100 * float((sub[a] - sub[b]).mean()), 2) for k, (a, b) in
                      {"L2G-body": ("L2G", "body"), "FULL-body": ("FULL", "body"), "NOPQTL-body": ("NOPQTL", "body"), "FULL-NOPQTL": ("FULL", "NOPQTL"), "NOQTLCOLOC-body": ("NOQTLCOLOC", "body")}.items()}
            est[g]["n"] = int(len(sub))
        out["estimates"] = est
        mism = []
        out["picks_identical"] = same
        out["groups_not_compared"] = [g for g in est if g not in R[u]["primary_seed777"]]
        # bootstrap CIs of the two decision contrasts: cluster labels from connected components, multinomial cluster weights, other seed
        def boot(sub, seed=4242):
            gs = [sorted({c} | set().union(*[set(x) for x in r])) for c, r in zip(sub.called, zip(
                *[sub[c] for c in ("nearest1", "nearest_body", "l2g_top", "cs2g_top")], *[[picks[a][i] for i in sub.index] for a in picks]))]
            u_g = {g: i for i, g in enumerate(sorted(set().union(*gs)))}
            r_ = np.repeat(np.arange(len(gs)), [len(g) for g in gs]); c_ = np.array([u_g[g] for x in gs for g in x])
            lab_ = connected_components(coo_matrix((np.ones(len(r_)), (r_, len(gs) + c_)), shape=(len(gs) + len(u_g),) * 2), directed=False)[1][:len(gs)]
            g_ = pd.DataFrame({"d": (sub.FULL - sub.NOPQTL).to_numpy(), "c": lab_}).groupby("c").d.agg(["sum", "size"]).to_numpy(float)
            W = np.random.default_rng(seed).multinomial(len(g_), np.full(len(g_), 1 / len(g_)), size=2000)
            return [float(v) for v in np.percentile(100 * (W @ g_[:, 0]) / (W @ g_[:, 1]), [2.5, 97.5])]
        Iq = P[P.source.isin(["coding_ind", "burden", "crispri"])]; Pq = P[P.source == "pqtl_coloc"]
        dc, ic = boot(Pq), boot(Iq)
        AF, AN = (Pq.FULL - Pq.body).mean(), (Pq.NOPQTL - Pq.body).mean(); fr = (AF - AN) / AF
        ver = "shared evidence confirmed" if fr > 0.5 and dc[0] > 0 and ic[0] > -2 and ic[1] < 2 else (
            "not confirmed" if dc[0] <= 0 <= dc[1] or fr < 0.25 else "mixed")
        dq = R[u]["decision_quantities"]
        out.update(Dp_ci=[round(v, 2) for v in dc], Di_ci=[round(v, 2) for v in ic], frac=round(float(fr), 3), verdict=ver,
                   verdict_match=bool(ver == dq["verdict"] and abs(fr - dq["frac"]) < 6e-4),
                   ci_max_abs_diff=max(abs(a - b) for a, b in zip(dc + ic, dq["Dp_ci95_pp"] + dq["Di_ci95_pp"])))
        for g, e in est.items():
            pr = R[u]["primary_seed777"].get(g)
            if pr is None:
                continue
            for k in ("L2G-body", "FULL-body", "NOPQTL-body", "FULL-NOPQTL", "NOQTLCOLOC-body"):
                if abs(pr[k]["diff_pp"] - e[k]) > 0.011 or pr["n"] != e["n"]:
                    mism.append((g, k, pr[k]["diff_pp"], e[k], pr["n"], e["n"]))
        out["G1_match"] = bool(abs(out["G1"] - R[u]["G1_agreement_FULL_vs_published"]) < 5e-5)
        out["mismatches"] = mism
        out["all_match"] = bool(not mism and out["G1_match"] and all(same.values()) and out["verdict_match"]
                                 and out["G0"]["missing"] == 0 and out["G0"]["max_abs_diff"] <= 1e-6)
        res[u] = out
        print(u, json.dumps(out, default=str), flush=True)

    # ---- boundary and wrong-input tests of v108_01 functions
    sys.path.insert(0, str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"))
    import v108_01_retrain as M
    Lt = pd.DataFrame({"candidates": [["G1", "G2", "G3"]], "studyLocusId": ["S1"]})
    Pt = pd.DataFrame({"i": [0], "studyLocusId": ["S1"]})
    fmt = pd.DataFrame({"studyLocusId": ["S1", "S1", "S1", "S1"], "geneId": ["G1", "G2", "G3", "GX"]})
    T = res["tests"]
    T["single_row_tie"] = M.tops(fmt, np.array([0.5, 0.5, 0.1, 0.9], np.float32), Lt, Pt) == [["G1", "G2"]]  # GX not a candidate
    T["no_fm_gene_gives_empty"] = M.tops(fmt.assign(studyLocusId="S9"), np.ones(4, np.float32), Lt, Pt) == [[]]
    try:
        M.load_fm({"S1"}, ["notAFeature"]); T["missing_feature_column_raises"] = False
    except Exception as e:  # noqa: BLE001
        T["missing_feature_column_raises"] = type(e).__name__ if "notAFeature" in str(e) else False  # must fail on the column itself
    bad = tr.copy(); bad.loc[bad.index[0], "goldStandardSet"] = 2
    try:
        M.check_training(bad, feats); T["labels_not_01_raises"] = False
    except ValueError as e:
        T["labels_not_01_raises"] = type(e).__name__
    try:
        M.check_training(tr.drop(columns=[feats[0]]), feats); T["training_feature_missing_raises"] = False
    except KeyError as e:
        T["training_feature_missing_raises"] = type(e).__name__
    try:
        M.check_training(tr, feats); T["valid_training_accepted"] = True
    except Exception:  # noqa: BLE001
        T["valid_training_accepted"] = False
    Pc = pd.DataFrame({"called": ["A", "B"], "pick_x": [["A"], ["C", "B"]], "x": [1.0, 0.5], "source": ["s", "s"]})
    T["pipeline_correctness_fractional"] = bool(np.allclose(M.V.correctness(Pc.pick_x, Pc.called), [1.0, 0.5]))
    res["tests_all_pass"] = all(v is True or (isinstance(v, str) and k.endswith("raises")) for k, v in T.items())
    json.dump(res, open(OUT / "verify.json", "w"), indent=1, default=str)
    print("VERIFY", json.dumps({u: res[u]["all_match"] for u in ("UKB", "FinnGen")}), "tests", json.dumps(T), flush=True)


if __name__ == "__main__":
    main()
