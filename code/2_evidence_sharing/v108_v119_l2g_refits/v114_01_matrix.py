"""v114_01 — evidence-sharing matrix (analysis notes (L2G_evidence_matrix)): L2G 25.12 retrained without each feature family,
LOCO-scored on seven label sources. Writes results/v114_l2g_matrix/{matrix.json, picks_<U>.parquet}.
--dry: called genes replaced by random candidates, few replicates, output to a scratch folder (code test; no real outcome).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v114_l2g_matrix/ (F1, F4, F28).
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v114_01_matrix.py  (logged runtime 23 min, logs/v114/v114_01_matrix.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v114_01_matrix.py
End of reproduction notes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v113_lib as T  # noqa: E402

DRY = "--dry" in sys.argv
OUT = Path(os.environ["V114_DRY_OUT"]) if DRY else T.REPO / "results/v114_l2g_matrix"
LABELS = ["pqtl_coloc", "eqtl_coloc", "sqtl_coloc", "coding_own", "coding_ind", "burden", "crispri"]
FAM = list(T.FAMILIES)
SHARED = {("PQTL", "pqtl_coloc"), ("EQTL", "eqtl_coloc"), ("SQTL", "sqtl_coloc"), ("VEP", "coding_own")}
Q = [("PQTL", "pqtl_coloc"), ("EQTL", "eqtl_coloc"), ("SQTL", "sqtl_coloc")]
PARTLY = {(a, b) for a, _ in Q for _, b in Q if (a, b) not in SHARED} | {("VEP", "coding_ind"), ("VEP", "burden"), ("DIST", "coding_own")}
D1 = {"pqtl_coloc": "no_PQTL", "eqtl_coloc": "no_EQTL", "sqtl_coloc": "no_SQTL", "coding_own": "no_VEP", "coding_ind": "FULL", "burden": "FULL", "crispri": "FULL"}
D2 = {"pqtl_coloc": "no_QTL", "eqtl_coloc": "no_QTL", "sqtl_coloc": "no_QTL", "coding_own": "no_VEPDIST", "coding_ind": "no_VEP", "burden": "no_VEP", "crispri": "FULL"}
N_BOOT, BSEED, RSEED = (50 if DRY else 2000), 20261231, 20261232
N_RAND, SEEDS = (2 if DRY else 20), ([1] if DRY else [1, 2, 3, 4, 5])
MATERIAL = 2.0


def cls(f, l):
    return "SHARED" if (f, l) in SHARED else "PARTLY" if (f, l) in PARTLY else "DISJOINT"


def contrasts(drop, labels):
    """drop: dict (f, l) -> scalar or replicate vector (pp). S, excess per family, W, W3 over the given labels, additive model."""
    cells = [(f, l) for f in FAM for l in labels]
    m = lambda c: np.mean([drop[k] for k in c], axis=0)  # noqa: E731
    out = {"S": m([c for c in cells if c in SHARED]) - m([c for c in cells if cls(*c) == "DISJOINT"])}
    for f, l in sorted(SHARED):
        out[f"excess_{f}"] = drop[(f, l)] - m([(f, k) for k in labels if cls(f, k) == "DISJOINT"])
    fams = {f: [k for k in labels if cls(f, k) == "DISJOINT"] for f in FAM}
    for f, l in sorted(SHARED):  # double difference: also removes how sensitive label l is to losing ANY unrelated family
        g_ = [g for g in FAM if g != f and cls(g, l) == "DISJOINT" and set(fams[g]) & set(fams[f])]  # needs a common disjoint label
        out[f"dd_{f}"] = out[f"excess_{f}"] - np.mean([drop[(g, l)] - m([(g, k) for k in fams[f] if k in fams[g]]) for g in g_], axis=0)
    out["W"] = np.mean([out[f"excess_{f}"] for f in ("PQTL", "EQTL", "SQTL", "VEP")], axis=0)
    out["W3"] = np.mean([out[f"excess_{f}"] for f in ("EQTL", "SQTL", "VEP")], axis=0)
    X = np.array([[f == g for g in FAM] + [l == k for k in labels[1:]] + [cls(f, l) == "SHARED", cls(f, l) == "PARTLY"] for f, l in cells], float)
    Y = np.array([drop[c] for c in cells])
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    out["additive_shared"], out["additive_partly"] = b[-2], b[-1]
    return out


def decide(c):
    mat = lambda k: c[k]["est"] >= MATERIAL and c[k]["ci95"][0] > 0  # noqa: E731
    three = ("EQTL", "SQTL", "VEP")
    passes = {f: mat(f"excess_{f}") and mat(f"dd_{f}") for f in ("PQTL", *three)}
    n3, n3x = sum(passes[f] for f in three), sum(mat(f"excess_{f}") for f in three)
    base = c["S"]["ci95"][0] > 0 and mat("W3")
    if base and n3 >= 2 and mat("additive_shared"):
        return "general rule supported"
    if base and n3x >= 2:
        return "not separable from label sensitivity"
    if passes["PQTL"] and n3 == 1:
        return "partly general"
    if passes["PQTL"] and n3 == 0:
        return "specific to pQTL"
    return "not supported"


def summarise(P, arms_map, labels, seed_tag=None):
    """Point estimates and joint cluster bootstrap of drops and contrasts for one universe and model seed."""
    arms = ["FULL"] + [f"no_{f}" for f in FAM]
    Y = np.column_stack([T.V.correctness(P[f"pick_{a}"], P.called.tolist()) for a in arms])
    if np.isnan(Y).any():
        raise RuntimeError("row without a pick")
    cell = P.source.map({l: i for i, l in enumerate(labels)}).to_numpy()
    cl = T.clusters(P, ["TSS", "body", "L2G", "cS2G"] + arms)
    rep = T.boot_means(Y, cell, len(labels), cl, N_BOOT, BSEED)
    pt = np.array([Y[cell == i].mean(0) for i in range(len(labels))])
    dp = {(f, l): 100 * (pt[i, 0] - pt[i, 1 + j]) for j, f in enumerate(FAM) for i, l in enumerate(labels)}
    dr = {(f, l): 100 * (rep[:, i, 0] - rep[:, i, 1 + j]) for j, f in enumerate(FAM) for i, l in enumerate(labels)}
    c0, cr = contrasts(dp, labels), contrasts(dr, labels)
    con = {k: {"est": float(c0[k]), "ci95": T.ci(cr[k])} for k in c0}
    res = {"cells": {f"{f}|{l}": {"class": cls(f, l), "drop_pp": dp[(f, l)], "ci95": T.ci(dr[(f, l)]), "n": int((cell == i).sum())}
                     for f in FAM for i, l in enumerate(labels)}, "contrasts": con, "n_clusters": int(len(np.unique(cl)))}
    if "crispri" in labels:
        sub = [l for l in labels if l != "crispri"]
        a, b = contrasts(dp, sub), contrasts(dr, sub)
        res["contrasts_without_crispri"] = {k: {"est": float(a[k]), "ci95": T.ci(b[k])} for k in a}
    res["decision"] = decide(con)
    return res


def ranking(P, labels):
    out = {}
    for l in labels:
        s = P[P.source == l]
        pick = {"FULL": s.pick_FULL, "D1": s[f"pick_{D1[l]}"], "D2": s[f"pick_{D2[l]}"], "cS2G": s.pick_cS2G, "body": s.pick_body, "TSS": s.pick_TSS}
        Y = np.column_stack([T.V.correctness(v, s.called.tolist()) for v in pick.values()])
        tmp = s[["called"]].assign(**{f"pick_{k}": list(v) for k, v in pick.items()})
        rep = T.boot_means(Y, np.zeros(len(s), int), 1, T.clusters(tmp, list(pick)), N_BOOT, BSEED)[:, 0]
        acc = Y.mean(0); ix = {k: i for i, k in enumerate(pick)}
        out[l] = {"n": int(len(s)), "D1_arm": D1[l], "D2_arm": D2[l], "acc": {k: 100 * float(acc[i]) for k, i in ix.items()},
                  "ranking_corrected": sorted(["D2", "cS2G", "body", "TSS"], key=lambda k: -acc[ix[k]]),
                  "ranking_published": sorted(["FULL", "cS2G", "body", "TSS"], key=lambda k: -acc[ix[k]]),
                  "vs": {f"{a}-{b}": {"est": 100 * float(acc[ix[a]] - acc[ix[b]]), "ci95": T.ci(100 * (rep[:, ix[a]] - rep[:, ix[b]]))}
                         for a in ("FULL", "D1", "D2", "cS2G") for b in ("body", "TSS")} | {
                         "body-TSS": {"est": 100 * float(acc[ix["body"]] - acc[ix["TSS"]]), "ci95": T.ci(100 * (rep[:, ix["body"]] - rep[:, ix["TSS"]]))},
                         "FULL-D2": {"est": 100 * float(acc[ix["FULL"]] - acc[ix["D2"]]), "ci95": T.ci(100 * (rep[:, ix["FULL"]] - rep[:, ix["D2"]]))}}}
    return out


def main():
    if not DRY:
        T.require_frozen("matrix", None)
    OUT.mkdir(parents=True, exist_ok=True)
    params, feats, _ = T.M.published_model(); T.check_families(feats)
    tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats)
    trc = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str)).to_numpy()
    contam = T.M.contam_set()
    arms = {"FULL": feats, **{f"no_{f}": [x for x in feats if x not in T.FAMILIES[f]] for f in FAM}}
    drop2 = {"no_QTL": ("PQTL", "EQTL", "SQTL"), "no_VEPDIST": ("VEP", "DIST")}
    arms |= {k: [x for x in feats if not any(x in T.FAMILIES[f] for f in v)] for k, v in drop2.items()}
    rng = np.random.default_rng(RSEED)
    rand = {f"rand{k}_{j}": sorted(rng.choice(feats, k, replace=False).tolist()) for k in (3, 4, 8) for j in range(N_RAND)}
    inp = [T.REPO / f"results/v102/{k}_{u}.parquet" for k in ("loci", "coloc_calls", "cs2g_picks") for u in ("UKB", "FinnGen")] + \
          [T.REPO / f"results/v114_l2g_matrix/qtl_calls_{u}.parquet" for u in ("UKB", "FinnGen")] + [T.M.MODEL_DIR / "train.parquet"]
    res = {"input_sha256": {str(p.relative_to(T.REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inp}, "params": params,
           "families": T.FAMILIES, "random_sets": rand, "xgboost": xgb.__version__, "dry": DRY,
           "n_class": {c: sum(cls(f, l) == c for f in FAM for l in LABELS) for c in ("SHARED", "PARTLY", "DISJOINT")}}
    qt = {u: pd.read_parquet(T.REPO / f"results/v114_l2g_matrix/qtl_calls_{u}.parquet").drop(columns="call_pqtl_coloc") for u in ("UKB", "FinnGen")}
    panels = {u: T.make_panel(u, LABELS, contam, qt[u]) for u in qt}
    if not DRY:
        T.require_frozen("matrix", {u: {l: int((P.source == l).sum()) for l in LABELS} for u, P in panels.items()})
    for u, P in panels.items():
        if DRY:
            r = np.random.default_rng(0); P["called"] = [c[r.integers(len(c))] for c in P.cands]
        n = P.source.value_counts(); labels = [l for l in LABELS if n.get(l, 0) >= 10]
        P = P[P.source.isin(labels)].reset_index(drop=True)
        cand = {s: set(c) for s, c in zip(P.studyLocusId, P.cands)}
        S = T.Scorer(T.M.load_fm(set(cand), feats), cand, feats, params, tr, trc)
        S.set_chrom(dict(zip(P.studyLocusId, P.chrom)))
        def pick(fs, seed=777, mode="loco"):
            t = S.tops(S.score(fs, seed, mode)); return [t[s] for s in P.studyLocusId]
        rel = pick(feats, mode="insample")
        same = float(np.mean([a == b for a, b in zip(rel, P.pick_L2G)]))
        if same != 1.0:
            raise RuntimeError(f"{u}: refitted released model reproduces only {same:.4f} of published tops")
        for a, fs in arms.items():
            P[f"pick_{a}"] = pick(fs)
        r = {"n": {l: int(n.get(l, 0)) for l in LABELS}, "released_tops_reproduced": same,
             "loco_FULL_equals_published_top": float(np.mean([a == b for a, b in zip(P.pick_FULL, P.pick_L2G)])), **summarise(P, arms, labels)}
        r["ranking"] = ranking(P, labels)
        print(u, "main done", flush=True)
        if u == "UKB":
            base = {l: T.V.correctness(P.pick_FULL[P.source == l], P.called[P.source == l].tolist()).mean() for l in labels}
            rd = {}
            for k, v in rand.items():
                x = pick([f for f in feats if f not in v])
                y = T.V.correctness(x, P.called.tolist())
                rd[k] = {l: 100 * float(base[l] - y[(P.source == l).to_numpy()].mean()) for l in labels}
            r["random_drops"] = rd
            for key, c in r["cells"].items():
                f, l = key.split("|"); z = [rd[k][l] for k in rd if k.startswith(f"rand{len(T.FAMILIES[f])}_")]
                c["random_mean"], c["random_max"], c["random_n_ge"] = float(np.mean(z)), float(np.max(z)), int(sum(a >= c["drop_pp"] - 1e-9 for a in z))
            m = T.M.fit(S.Xtr, S.ytr, params, 777, np.arange(len(feats))).get_booster()
            g = m.get_score(importance_type="total_gain"); sh = np.abs(m.predict(xgb.DMatrix(S.X), pred_contribs=True)[:, :-1]).mean(0)
            G = np.array([g.get(f"f{i}", 0.0) for i in range(len(feats))])
            r["importance"] = {f: {"gain_share": float(G[[feats.index(x) for x in v]].sum() / G.sum()), "shap_share": float(sh[[feats.index(x) for x in v]].sum() / sh.sum()),
                                   "mean_drop_all_labels": float(np.mean([r["cells"][f"{f}|{l}"]["drop_pp"] for l in labels]))} for f, v in T.FAMILIES.items()}
            print("controls done", flush=True)
            r["seeds"] = {}
            for sd in SEEDS:
                W = P.copy()
                for a in ["FULL"] + [f"no_{f}" for f in FAM]:
                    W[f"pick_{a}"] = pick(arms[a], sd)
                z = summarise(W, arms, labels); r["seeds"][sd] = {"decision": z["decision"], "contrasts": z["contrasts"]}
            r["seed_disagreements"] = sum(z["decision"] != r["decision"] for z in r["seeds"].values()); r["seed_unstable"] = r["seed_disagreements"] >= 2
        res[u] = r
        P.drop(columns="cands").to_parquet(OUT / f"picks_{u}.parquet", index=False)
        json.dump(res, open(OUT / "matrix_partial.json", "w"), indent=1)  # kept if the second universe fails
    res["registered_decision_UKB"] = res["UKB"]["decision"] + (" (SEED-UNSTABLE)" if res["UKB"]["seed_unstable"] else "")
    json.dump(res, open(OUT / "matrix.json", "w"), indent=1)
    print("finished; decision written to matrix.json" if DRY else f"DECISION: {res['registered_decision_UKB']}", flush=True)


if __name__ == "__main__":
    main()
