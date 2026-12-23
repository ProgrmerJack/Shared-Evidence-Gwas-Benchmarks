"""v119_01 — L2G 26.12 refitted with and without each evidence family (analysis notes, Amendment 26), leave-one-chromosome-out, 20-seed
ensemble, on the frozen 25.12 label panel; and the official held-out set with and without pQTL features.
--rules: decision rule on constructed cases only. --dry: called genes replaced by random candidates, 2 seeds, output to $V119_DRY_OUT.
Writes results/v119_external/{matrix.json, heldout.json, picks_<U>.parquet, seedcorrect_<U>.npz}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v119_external/ (F31, F32); amendments named in its code: Amendment 26.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv_xgb341/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v119_01_matrix.py  (logged runtime 88 min, logs/v119/matrix.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v119_01_matrix.py
End of reproduction notes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import xgboost as xgb
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v119_lib as B  # noqa: E402

T, X = B.T, B.X
DRY = "--dry" in sys.argv
OUT = Path(os.environ["V119_DRY_OUT"]) if DRY else B.OUT
SEEDS = list(range(1, 3 if DRY else 21)); BLOCK = 1 if DRY else 5; UNION_SEEDS = SEEDS[:BLOCK]
MAIN = ["FULL"] + [f"no_{f}" for f in B.FAM]
N_BOOT = 50 if DRY else 2000
OLD = (list(X.FAM), set(X.SHARED), set(X.PARTLY), dict(X.D1), dict(X.D2))
INDEP = ("coding_ind", "burden", "crispri")


def use(release):
    if release == "25":
        X.FAM, X.SHARED, X.PARTLY, X.D1, X.D2 = OLD
    else:
        B.configure(); X.D1 = dict(OLD[3]); X.D2 = {**OLD[4], "crispri": "no_E2G"}
    X.N_BOOT = T.M.N_BOOT = N_BOOT


def overall(a, b, s):
    """a = A16 word, b = matrix word, s = contrast S."""
    lo, hi = s["ci95"]
    if a == "shared evidence confirmed" and b == "general rule supported":
        return "holds"
    if lo > 0 and b in ("general rule supported", "partly general", "specific to pQTL"):
        return "holds in part"
    return "does not hold" if lo <= 0 or hi < X.MATERIAL else "undecided"


def rules():
    """Decision rule on constructed drop tables (half-width 1 pp everywhere): no outcome involved."""
    use("26"); rng = np.random.default_rng(0); out = {}
    imp = dict(zip(B.FAM, (3, 1, 1, 2, 6, 0, .5, .5))); sens = dict(zip(B.LABELS, (6, 1, 2, 4, 0, 0, 0)))
    cases = {"no effect": lambda f, l: 0, "importance only": lambda f, l: imp[f], "additive label sensitivity": lambda f, l: sens[l],
             "multiplicative sensitivity": lambda f, l: imp[f] * sens[l] / 3, "sharing in all four": lambda f, l: imp[f] + 6 * ((f, l) in B.SHARED),
             "sharing in pQTL only": lambda f, l: 12 * ((f, l) == ("PQTL", "pqtl_coloc")), "pQTL and eQTL": lambda f, l: 8 * ((f, l) in B.SHARED and f in ("PQTL", "EQTL")),
             "shared cells lose less": lambda f, l: 4 - 4 * ((f, l) in B.SHARED)}
    for k, fn in cases.items():
        d = {(f, l): float(fn(f, l)) for f in B.FAM for l in B.LABELS}; r = {c: v + rng.normal(0, .5, 2000) for c, v in d.items()}
        c0, cr = X.contrasts(d, B.LABELS), X.contrasts(r, B.LABELS); c = {q: {"est": float(c0[q]), "ci95": T.ci(cr[q])} for q in c0}
        w = X.decide(c); out[k] = {"matrix_word": w, "S": c["S"], "overall_if_A_confirmed": overall("shared evidence confirmed", w, c["S"]), "overall_if_A_not": overall("not confirmed", w, c["S"])}
    return out


def top_index(fm):
    sl, code = np.unique(fm.studyLocusId.to_numpy(str), return_inverse=True)
    S = T.Scorer.__new__(T.Scorer); S.sl, S.code, S.gene = sl, code, fm.geneId.to_numpy(str)
    return S


def correct_matrix(S, scores, row_idx, row_code):
    """Expected correctness per panel row and score column; row_idx = feature-matrix row of the called gene (-1 = absent)."""
    out = np.empty((len(row_idx), scores.shape[1]), np.float32)
    for j in range(scores.shape[1]):
        mx = np.full(len(S.sl), -np.inf); np.maximum.at(mx, S.code, scores[:, j]); hit = scores[:, j] == mx[S.code]
        n = np.bincount(S.code[hit], minlength=len(S.sl)); out[:, j] = np.where(row_idx >= 0, hit[row_idx] / n[row_code], 0.0)
    return out


def loco(fm, chrom, D, ctr, feats, seeds):
    out = np.full((len(fm), len(seeds)), np.nan, np.float32); Xf = fm[feats].to_numpy(np.float32)
    for c in np.unique(chrom):
        k = D[ctr != c]; t = chrom == c
        for j, s in enumerate(seeds):
            out[t, j] = B.fit(k, feats, s).predict_proba(Xf[t])[:, 1]
    if np.isnan(out).any():
        raise RuntimeError("unscored rows")
    return out


def claim_a(P):
    Q = P.copy(); cols = {"body": "pick_body", "FULL": "pick_FULL", "NOPQTL": "pick_no_PQTLALL", "CIS": "pick_no_PQTL", "REL": "pick_REL26"}
    cols = {k: v for k, v in cols.items() if v in Q}
    for k, v in cols.items():
        Q[f"pick_{k}"] = Q[v]; Q[k] = T.V.correctness(Q[v], Q.called.tolist())
    con = [("FULL", "body"), ("NOPQTL", "body"), ("FULL", "NOPQTL")] + ([("FULL", "CIS")] if "CIS" in cols else []) + ([("REL", "body")] if "REL" in cols else [])
    a = T.M.analyse(Q, list(cols), con, T.M.groups); return {"quantities": T.M.decide(a), "estimates": a}


def sub_s(drops, fams, labels):
    """S recomputed from a subset of family rows (mean of SHARED cells - mean of DISJOINT cells)."""
    o = []
    for d in drops:
        m = lambda k: np.mean([d[(f, l)] for f in fams for l in labels if X.cls(f, l) == k], axis=0)  # noqa: E731
        o.append(m("SHARED") - m("DISJOINT"))
    return {"est": float(o[0]), "ci95": T.ci(o[1])}


def drop_tables(P, labels):
    """The cell drops and their bootstrap replicates exactly as X.summarise computes them (same clusters and seed)."""
    arms = ["FULL"] + [f"no_{f}" for f in X.FAM]; Y = np.column_stack([T.V.correctness(P[f"pick_{a}"], P.called.tolist()) for a in arms])
    cell = P.source.map({l: i for i, l in enumerate(labels)}).to_numpy(); rep = T.boot_means(Y, cell, len(labels), T.clusters(P, ["TSS", "body", "L2G", "cS2G"] + arms), N_BOOT, X.BSEED)
    pt = np.array([Y[cell == i].mean(0) for i in range(len(labels))])
    return [{(f, l): 100 * (pt[i, 0] - pt[i, 1 + j]) for j, f in enumerate(X.FAM) for i, l in enumerate(labels)},
            {(f, l): 100 * (rep[:, i, 0] - rep[:, i, 1 + j]) for j, f in enumerate(X.FAM) for i, l in enumerate(labels)}]


def evaluate(P, labels):
    m = X.summarise(P, None, labels); m["_drops"] = drop_tables(P, labels); a = claim_a(P) if "pick_no_PQTLALL" in P else None
    for nm, fams in (("S_without_pQTL_families", [f for f in X.FAM if f not in ("PQTL", "TRANSPQTL")]), ("S_sharing_families_only", ["PQTL", "EQTL", "SQTL", "VEP"])):
        m[nm] = sub_s(m["_drops"], fams, labels)
    del m["_drops"]; m["claim_A"] = a; m["overall"] = overall(a["quantities"]["verdict"], m["decision"], m["contrasts"]["S"]) if a else None
    return m


def heldout(tr, te):
    """Official split: fit on train.parquet only, judge on test.parquet; clusters = credible sets sharing a positive gene."""
    arms = ["FULL", "no_PQTLALL", "no_PQTL", "no_TRANSPQTL", "no_EQTL", "no_SQTL", "no_VEP", "no_E2G", "no_DIST"][:1 if DRY else None]  # dry run: no held-out contrast is computed
    g = te[te.goldStandardSet == 1].groupby("credibleSetId").geneId.agg(sorted); cl = dict(zip(g.index, T.V.gene_clusters(g.tolist())))
    n = te.associationUnitId.map(te.groupby("associationUnitId").credibleSetId.nunique()).to_numpy(float); pos = (te.goldStandardSet == 1).to_numpy()
    W = {"unweighted": np.ones(len(te)), "unit_weighted": np.minimum(1, np.sqrt(5 / n)), "per_association": 1 / n}
    c = te.credibleSetId.map(cl).to_numpy(); _, ci_ = np.unique(c, return_inverse=True); C = ci_.max() + 1; y = te.goldStandardSet.to_numpy()
    sc = {a: np.column_stack([B.fit(tr, B.arm_feats(a), s).predict_proba(te[B.arm_feats(a)].to_numpy(np.float32))[:, 1] for s in [777, *SEEDS]]) for a in arms}
    def top(s):
        return (pd.Series(s).groupby(te.credibleSetId.to_numpy()).rank(method="first", ascending=False) == 1).to_numpy()
    res = {"n_positive_rows": int(pos.sum()), "n_credible_sets": int(te.credibleSetId.nunique()), "n_positive_genes": int(te.geneId[pos].nunique()), "n_gene_clusters": int(C),
           "positives_with_cis_pqtl_h4_ge_0.8": int((te.pQtlColocH4Maximum[pos] >= .8).sum()), "positives_with_trans_pqtl_h4_ge_0.8": int((te.transPQtlColocH4Maximum[pos] >= .8).sum()), "arms": {}}
    mult = np.random.default_rng(20261251).multinomial(C, np.full(C, 1 / C), size=N_BOOT).astype(float); ens = {a: v[:, 1:].mean(1) for a, v in sc.items()}
    for a in arms:
        r = {}
        for wn, w in W.items():
            val = lambda t: float(np.average(t[pos], weights=w[pos]))  # noqa: E731
            e = {"seed777": val(top(sc[a][:, 0])), "ensemble": val(top(ens[a])), "seeds": [val(top(sc[a][:, j])) for j in range(1, sc[a].shape[1])],
                 "ap_seed777": float(average_precision_score(y, sc[a][:, 0], sample_weight=w)), "ap_ensemble": float(average_precision_score(y, ens[a], sample_weight=w))}
            if a != "FULL":
                d = (top(ens["FULL"]).astype(float) - top(ens[a]))[pos] * w[pos]; num = np.bincount(ci_[pos], d, C); den = np.bincount(ci_[pos], w[pos], C)
                e["drop_pp"] = 100 * float(d.sum() / w[pos].sum()); e["drop_ci95_pp"] = T.ci(100 * (mult @ num) / (mult @ den))
            r[wn] = e
        res["arms"][a] = r
    m = json.load(open(B.MD / "metrics.json")); pub = {"unweighted": m["heldOut"], "unit_weighted": m["heldOutUnitWeighted"], "per_association": m["heldOutPerAssociation"]}
    res["published_top1"] = {k: v["topOneAccuracy"] for k, v in pub.items()}
    res["published_reproduced"] = all(abs(res["arms"]["FULL"][k]["seed777"] - v["topOneAccuracy"]) < 1e-12 and abs(res["arms"]["FULL"][k]["ap_seed777"] - v["averagePrecision"]) < 1e-9 for k, v in pub.items())
    b = B.booster().predict(xgb.DMatrix(te[B.FEATS].to_numpy(np.float32))); res["released_classifier_on_heldout_top1"] = {k: float(np.average(top(b)[pos], weights=w[pos])) for k, w in W.items()}
    return res


def main():
    if "--rules" in sys.argv:
        print(json.dumps(rules(), indent=1)); return
    OUT.mkdir(parents=True, exist_ok=True); use("26"); t0 = time.time()
    if not DRY:
        fz = json.load(open(B.REPO / "docs/frozen_inputs/frozen_inputs_v119.json"))
        for p, h in fz["sha256"].items():
            if hashlib.sha256((B.REPO / p).read_bytes()).hexdigest() != h:
                raise SystemExit(f"HOLD: {p} differs from its registered hash")
    tr, te = B.splits(); al = pd.concat([tr, te], ignore_index=True)
    m = B.fit(al, B.FEATS, 777); b = B.booster(); xt = te[B.FEATS].to_numpy(np.float32)
    res = {"xgboost": xgb.__version__, "hyperparameters": B.HP, "families": B.FAMILIES, "seeds": SEEDS, "dry": DRY, "rules_on_constructed_cases": rules(),
           "classes": {f"{f}|{l}": X.cls(f, l) for f in B.FAM for l in B.LABELS},
           "refit_train_plus_test_max_abs_diff": float(np.abs(m.predict_proba(xt)[:, 1] - b.predict(xgb.DMatrix(xt))).max())}
    if res["refit_train_plus_test_max_abs_diff"] != 0:
        raise SystemExit("G0a failed: the released booster is not reproduced")
    h = heldout(tr, te); json.dump(h, open(OUT / "heldout.json", "w"), indent=1); print("heldout done", h["published_reproduced"], round(time.time() - t0), flush=True)
    cs = B.credible26(["id", "chromosome"], pc.field("id").isin(sorted(set(al.credibleSetId)))).set_index("id").chromosome.astype(str)
    ctr, cal = tr.credibleSetId.map(cs), al.credibleSetId.map(cs)
    if cal.isna().any():
        raise RuntimeError("training credible set without chromosome")
    PP, FM = {}, {}
    for u in ("UKB", "FinnGen"):
        P = pd.read_parquet(B.OUT / f"panel_{u}.parquet"); fm = pd.read_parquet(B.OUT / f"fm_{u}.parquet").sort_values(["studyLocusId", "geneId"]).reset_index(drop=True)
        if DRY:
            r = np.random.default_rng(1); c = fm.groupby("studyLocusId").geneId.agg(list); P["called"] = [c[s][r.integers(len(c[s]))] for s in P.cs26]
        PP[u], FM[u] = P, fm
    fm = pd.concat([FM[u].assign(u=u) for u in FM], ignore_index=True); chrom = fm.studyLocusId.map({s: c for P in PP.values() for s, c in zip(P.cs26, P.chrom.astype(str))}).to_numpy(str)
    ix = {u: (fm.u == u).to_numpy() for u in PP}; S = {u: top_index(fm[ix[u]]) for u in PP}; pub = b.predict(xgb.DMatrix(fm[B.FEATS].to_numpy(np.float32)))
    if not DRY:  # G0b: released scores on the platform
        import pyarrow.dataset as ds
        lp = ds.dataset(sorted((B.D26 / "l2g_prediction").glob("*.parquet")), format="parquet").to_table(columns=["credibleSetId", "geneId", "score"], filter=pc.field("credibleSetId").isin(sorted(set(fm.studyLocusId)))).to_pandas()
        g = fm[["studyLocusId", "geneId"]].assign(p=pub).merge(lp, left_on=["studyLocusId", "geneId"], right_on=["credibleSetId", "geneId"], how="left")
        res["G0b"] = {"pairs_with_published_score": int(g.score.notna().sum()), "max_abs_diff": float((g.p - g.score).abs().max()), "pairs_ge_0.05_without_published_score": int(((g.p >= .05) & g.score.isna()).sum())}
        print("G0b", res["G0b"], flush=True)
        if res["G0b"]["max_abs_diff"] > 1e-6 or res["G0b"]["pairs_ge_0.05_without_published_score"]:
            raise SystemExit("G0b failed")
    store = {}
    def add(name, sc, u):
        t = S[u].tops(sc); PP[u][name] = [t[s] for s in PP[u].cs26]
    for u in PP:
        add("pick_REL26", pub[ix[u]], u)
    for a in B.ARMS:
        sc = loco(fm, chrom, tr, ctr.to_numpy(str), B.arm_feats(a), SEEDS); store[a] = sc
        for u in PP:
            add(f"pick_{a}", sc[ix[u]].mean(1), u)
        print(a, round(time.time() - t0), flush=True)
    un = {a: loco(fm, chrom, al, cal.to_numpy(str), B.arm_feats(a), UNION_SEEDS) for a in MAIN + ["no_PQTLALL"]}; print("union", round(time.time() - t0), flush=True)
    for u, P in PP.items():
        n = P.source.value_counts(); labels = [l for l in B.LABELS if n.get(l, 0) >= 10]; res[u] = r = {}
        prim = (~P.new_positive).to_numpy() & P.source.isin(labels).to_numpy()
        if not DRY and u == "UKB" and P[prim].source.value_counts().to_dict() != fz["primary_rows_UKB"]:
            raise SystemExit("HOLD: row counts differ from the stored counts")
        labels = [l for l in labels if (P[prim].source == l).sum() >= 10]; prim &= P.source.isin(labels).to_numpy()
        Q = P[prim].reset_index(drop=True); r["n"] = Q.source.value_counts().to_dict(); r["G1_FULL_equals_released_top"] = float(np.mean([x == y for x, y in zip(Q.pick_FULL, Q.pick_REL26)]))
        r["primary"] = evaluate(Q, labels); r["ranking"] = X.ranking(Q, labels)
        # seed spread: disjoint blocks, single seeds, and an interval that resamples gene clusters and seeds
        def variant(fn):
            V = Q.drop(columns=[c for c in Q if c.startswith("pick_") and c[5:] in B.ARMS])
            for a in MAIN + ["no_PQTLALL"]:
                t = S[u].tops(fn(a)); V[f"pick_{a}"] = [t[s] for s in V.cs26]
            e = evaluate(V, labels); return {"overall": e["overall"], "decision": e["decision"], "claim_A": e["claim_A"]["quantities"], "contrasts": e["contrasts"],
                                             "shared_drops": {k: v["drop_pp"] for k, v in e["cells"].items() if v["class"] == "SHARED"}}
        r["blocks"] = [variant(lambda a, j=j: store[a][ix[u]][:, j:j + BLOCK].mean(1)) for j in range(0, len(SEEDS), BLOCK)]
        r["single_seeds"] = [variant(lambda a, j=j: store[a][ix[u]][:, j]) for j in range(len(SEEDS))]; r["union_training"] = variant(lambda a: un[a][ix[u]].mean(1))
        r["seed_unstable"] = any(z["overall"] != r["primary"]["overall"] for z in r["blocks"])
        pos = {k: i for i, k in enumerate(zip(S[u].sl[S[u].code], S[u].gene))}; ri = np.array([pos.get((s, c), -1) for s, c in zip(Q.cs26, Q.called)]); rc = np.searchsorted(S[u].sl, Q.cs26.to_numpy(str))
        Y = np.stack([correct_matrix(S[u], store[a][ix[u]], ri, rc) for a in MAIN + ["no_PQTLALL"]], 1)  # rows x arms x seeds
        np.savez_compressed(OUT / f"seedcorrect_{u}.npz", Y=Y, arms=np.array(MAIN + ["no_PQTLALL"], "U"), source=Q.source.to_numpy("U"))
        cl = T.clusters(Q, ["TSS", "body", "L2G", "cS2G"] + MAIN); _, inv = np.unique(cl, return_inverse=True); C = inv.max() + 1; cell = Q.source.map({l: i for i, l in enumerate(labels)}).to_numpy()
        A = np.zeros((C, len(labels), Y.shape[1], Y.shape[2])); N = np.zeros((C, len(labels))); np.add.at(A, (inv, cell), Y); np.add.at(N, (inv, cell), 1); rng = np.random.default_rng(20261252); rep = []
        for _ in range(N_BOOT):
            w = np.bincount(rng.integers(0, C, C), minlength=C).astype(float); sd = rng.integers(0, Y.shape[2], Y.shape[2])
            with np.errstate(invalid="ignore", divide="ignore"):
                rep.append(np.tensordot(w, A, 1)[..., sd].mean(-1) / (w @ N)[:, None])
        rep = np.array(rep); pt = np.array([Y[cell == i].mean((0, 2)) for i in range(len(labels))])
        d0 = {(f, l): 100 * float(pt[i, 0] - pt[i, 1 + j]) for j, f in enumerate(B.FAM) for i, l in enumerate(labels)}; dr = {(f, l): 100 * (rep[:, i, 0] - rep[:, i, 1 + j]) for j, f in enumerate(B.FAM) for i, l in enumerate(labels)}
        c0, cr = X.contrasts(d0, labels), X.contrasts(dr, labels); r["single_fit_average"] = {k: {"est": float(c0[k]), "ci95": T.ci(cr[k])} for k in c0} | {
            f"drop {f}|{l}": {"est": d0[(f, l)], "ci95": T.ci(dr[(f, l)])} for f, l in sorted(B.SHARED) if l in labels}
        # row sensitivities
        al_ = P[P.source.isin(labels)].reset_index(drop=True); r["sens_keep_new_positives"] = evaluate(al_, labels)
        Z = Q[~Q.in_effector_list]; lz = [l for l in labels if (Z.source == l).sum() >= 10]; Z = Z[Z.source.isin(lz)].reset_index(drop=True); r["sens_no_effector_list_gene"] = {"n": Z.source.value_counts().to_dict(), **evaluate(Z, lz)}
        # 25.12 on exactly these rows
        O = Q[[c for c in Q if not c.startswith("pick_") or c in ("pick_TSS", "pick_body", "pick_L2G", "pick_cS2G")]].copy()
        for c in [c for c in O if c.startswith("old25_")]:
            O[c.replace("old25_", "")] = O[c]
        O["pick_no_PQTLALL"] = O.pick_no_PQTL; use("25"); z = evaluate(O, labels); use("26"); r["release_25_12_same_rows"] = z
        P.to_parquet(OUT / f"picks_{u}.parquet", index=False); json.dump(res, open(OUT / "matrix_partial.json", "w"), indent=1, default=float); print(u, "done", round(time.time() - t0), flush=True)
    res["registered_decision_UKB"] = res["UKB"]["primary"]["overall"] + (" (SEED-UNSTABLE)" if res["UKB"]["seed_unstable"] else "")
    json.dump(res, open(OUT / "matrix.json", "w"), indent=1, default=float); print("finished", "" if DRY else res["registered_decision_UKB"], flush=True)


if __name__ == "__main__":
    main()
