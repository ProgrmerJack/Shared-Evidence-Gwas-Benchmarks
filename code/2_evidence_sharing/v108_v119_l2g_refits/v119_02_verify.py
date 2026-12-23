"""v119_02 — independent recomputation of the 26.12 decision quantities (Amendment 26). Own mapping from the raw credible-set tables, own label
join and candidate filter, own unit weights, native xgboost.train, DataFrame-based top genes, connected-component clusters and multinomial
bootstrap with another seed. Takes from the project only: the frozen label files, the 25.12 exclusion set, and the generic helpers credit /
comps / boots / q95 of v113_02 (written as the independent route of v114). Refits the ten decision arms with all 20 seeds.
Writes results/v119_external/verify.json. --tests: boundary and wrong-input tests only.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v119_external/ (F31, F32); amendments named in its code: Amendment 26.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v113_l2g_drug, v114_l2g_matrix.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_06/evidence/sourceId=, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_26_12, Data/ot_gold_standards, Data/ot_gold_standards/gwas_gold_standards.191108.jsonl and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv_xgb341/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v119_02_verify.py  (logged runtime 48 min, logs/v119/verify2.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v119_02_verify.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/1_core/v105_v117_frozen_label_tests"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
from v113_02_verify import OT, boots, comps, credit, lst, q95  # noqa: E402

MD, D26, RES = REPO / "Data/ot_l2g_model_26_12", REPO / "Data/ot_26_12", REPO / "results/v119_external"
FE = json.load(open(MD / "config.json"))["features"]
LAB = ["pqtl_coloc", "eqtl_coloc", "sqtl_coloc", "coding_own", "coding_ind", "burden", "crispri"]
OF = {f: ("TRANSPQTL" if f.startswith("trans") else "PQTL" if f.startswith("pQtl") else "EQTL" if f.startswith("eQtl") else "SQTL" if f.startswith("sQtl") else
          "VEP" if f.startswith("vep") else "DIST" if f.startswith("distance") else "E2G" if f.startswith("e2g") else "CONTEXT") for f in FE}
F8 = ["PQTL", "EQTL", "SQTL", "VEP", "DIST", "CONTEXT", "TRANSPQTL", "E2G"]
SH = {"PQTL": "pqtl_coloc", "EQTL": "eqtl_coloc", "SQTL": "sqtl_coloc", "VEP": "coding_own"}


def weights(u):
    k = pd.DataFrame({"u": u[0], "c": u[1]}).drop_duplicates().u.value_counts(); w = (5 / u[0].map(k).astype(float)).pow(.5).clip(upper=1); return (w / w.mean()).to_numpy()


def train_predict(tr, te, feats, seeds):
    p = {"objective": "binary:logistic", "max_depth": 5, "min_child_weight": 10, "eta": .05, "subsample": .8, "colsample_bytree": .8, "reg_alpha": 1, "reg_lambda": 1.0,
         "scale_pos_weight": .8, "gamma": 0, "max_delta_step": 1, "eval_metric": "aucpr", "nthread": 8}
    d = xgb.QuantileDMatrix(tr[feats].to_numpy(np.float32), label=tr.goldStandardSet, weight=weights((tr.associationUnitId, tr.credibleSetId))); e = xgb.DMatrix(te[feats].to_numpy(np.float32))
    return np.stack([xgb.train({**p, "seed": s}, d, 300).predict(e) for s in seeds], 1)


def get_rows(u, excl):
    L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet"); q = pd.read_parquet(REPO / f"results/v114_l2g_matrix/qtl_calls_{u}.parquet").set_index("studyLocusId")
    c = pd.read_parquet(REPO / f"results/v102/cs2g_picks_{u}.parquet"); L["cS2G"] = lst(c.cs2g_top).to_numpy(); L = L.rename(columns={"nearest1": "TSS", "nearest_body": "body", "l2g_top": "L2G"})
    for k in ("pqtl", "eqtl", "sqtl"):
        L[f"call_{k}_coloc"] = L.studyLocusId.map(q[f"call_{k}_coloc"])
    out = []
    for l in LAB:
        x = L[lst(L[f"call_{l}"]).str.len() == 1].copy(); x["called"] = lst(x[f"call_{l}"]).str[0]; x["source"] = l; out.append(x)
    P = pd.concat(out, ignore_index=True)
    for k in ("TSS", "body", "L2G", "cS2G"):
        P[k] = lst(P[k])
    return P[~P.called.isin(excl) & np.logical_and.reduce([P[k].str.len() > 0 for k in ("TSS", "body", "L2G", "cS2G")])].reset_index(drop=True)


def contrasts(v, ls, w):
    part = lambda k, l: (k in ("PQTL", "EQTL", "SQTL", "TRANSPQTL") and l in LAB[:3] and SH.get(k) != l) or (k == "VEP" and l in ("coding_ind", "burden")) or (k == "DIST" and l == "coding_own") or (k == "E2G" and l == "crispri")  # noqa: E731
    dj = [(k, l) for k in F8 for l in ls if SH.get(k) != l and not part(k, l)]; D = {k: [l for a, l in dj if a == k] for k in F8}
    ex = {k: v(k, SH[k], w) - sum(v(k, l, w) for l in D[k]) / len(D[k]) for k in SH}
    o = {"S": sum(v(k, SH[k], w) for k in SH) / 4 - sum(v(k, l, w) for k, l in dj) / len(dj), "W": sum(ex.values()) / 4, "W3": (ex["EQTL"] + ex["SQTL"] + ex["VEP"]) / 3, **{f"excess_{k}": x for k, x in ex.items()}}
    dj2 = [(k, l) for k, l in dj if k not in ("PQTL", "TRANSPQTL")]; o["S_without_pQTL_families"] = sum(v(k, SH[k], w) for k in ("EQTL", "SQTL", "VEP")) / 3 - sum(v(k, l, w) for k, l in dj2) / len(dj2)
    for k in SH:
        t = []
        for a in F8:
            cm = [l for l in D[a] if l in D[k]]
            if a != k and SH[k] in D[a] and cm:
                t.append(v(a, SH[k], w) - sum(v(a, l, w) for l in cm) / len(cm))
        o[f"dd_{k}"] = ex[k] - sum(t) / len(t)
    G = pd.DataFrame([(k, l, float(SH.get(k) == l), float(part(k, l))) for k in F8 for l in ls], columns=["f", "l", "s", "p"])
    co = np.linalg.pinv(np.column_stack([pd.get_dummies(G.f).to_numpy(float), pd.get_dummies(G.l).to_numpy(float), G.s, G.p])) @ np.array([v(k, l, w) for k, l in zip(G.f, G.l)])
    o["additive_shared"], o["additive_partly"] = co[-2], co[-1]; return o


def words(c, a):
    m = lambda k: bool(c[k]["est"] >= 2 and c[k]["ci95"][0] > 0)  # plain bool: numpy booleans add as "or"; noqa: E731
    ok = {k: m(f"excess_{k}") and m(f"dd_{k}") for k in SH}; n = ok["EQTL"] + ok["SQTL"] + ok["VEP"]; lo, hi = c["S"]["ci95"]
    if lo > 0 and m("W3") and n >= 2 and m("additive_shared"):
        b = "general rule supported"
    elif lo > 0 and m("W3") and m("excess_EQTL") + m("excess_SQTL") + m("excess_VEP") >= 2:
        b = "not separable from label sensitivity"
    else:
        b = {0: "specific to pQTL", 1: "partly general"}.get(n, "not supported") if ok["PQTL"] else "not supported"
    if a == "shared evidence confirmed" and b == "general rule supported":
        return b, "holds"
    if lo > 0 and b in ("general rule supported", "partly general", "specific to pQTL"):
        return b, "holds in part"
    return b, "does not hold" if lo <= 0 or hi < 2 else "undecided"


def word_a(A_F, A_N, dp, di):
    f = (A_F - A_N) / A_F if A_F else float("nan")
    if f > .5 and dp[0] > 0 and di[0] > -2 and di[1] < 2:
        return "shared evidence confirmed"
    return "not confirmed" if dp[0] <= 0 <= dp[1] or f < .25 else "mixed"


def tests():
    t = {}
    w = weights((pd.Series(["a"] * 6 + ["b"]), pd.Series([1, 2, 3, 4, 5, 6, 7]))); t["unit_weights"] = bool(np.isclose(w[0] / w[6], (5 / 6) ** .5) and np.isclose(w.mean(), 1))
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import v119_lib as B; import v119_01_matrix as M
    z = pd.DataFrame({"associationUnitId": ["a"] * 12 + ["b"] * 3, "credibleSetId": [i // 2 for i in range(12)] + [9] * 3}); t["unit_weights_same_as_main"] = bool(np.allclose(B.unit_weights(z), weights((z.associationUnitId, z.credibleSetId))))
    fm = pd.DataFrame({"studyLocusId": ["s", "s", "s", "t"], "geneId": ["g1", "g2", "g3", "g4"]}); S = M.top_index(fm); y = M.correct_matrix(S, np.array([[.5], [.5], [.1], [0.]]), np.array([0, 2, 3, -1]), np.array([0, 0, 1, 1]))
    t["tie_gives_half_absent_gene_gives_zero"] = y[:, 0].tolist() == [.5, 0, 1, 0]
    def bad(fn):
        try:
            fn(); return False
        except (ValueError, RuntimeError, KeyError, FileNotFoundError):
            return True
    keep = B.FAMILIES["E2G"]; B.FAMILIES["E2G"] = keep[:1]; t["missing_feature_in_families_raises"] = bad(B.configure); B.FAMILIES["E2G"] = keep; B.configure()
    v = xgb.__version__; xgb.__version__ = "3.1.2"; t["wrong_xgboost_version_raises"] = bad(B.configure); xgb.__version__ = v
    g = np.random.default_rng(3); same_w = same_c = True; M.use("26")
    for _ in range(400):  # both implementations of the contrasts and of the decision words on random drop tables
        mu = g.choice([0, 2, 5]); d = {(f, l): float(g.normal(mu * ((f, l) in B.SHARED), 2)) for f in B.FAM for l in B.LABELS}; x, y = M.X.contrasts(d, B.LABELS), contrasts(lambda k, l, w: d[(k, l)], LAB, 0)
        same_c &= all(abs(x[k] - y[k]) < 1e-9 for k in x); h = g.uniform(.5, 3); c = {k: {"est": float(v), "ci95": [v - h, v + h]} for k, v in x.items()}; a = g.choice(["shared evidence confirmed", "mixed"]); b = M.X.decide(c)
        same_w &= words(c, a) == (b, M.overall(a, b, c["S"]))
    t["contrasts_agree_on_random_tables"], t["words_agree_on_random_tables"] = bool(same_c), bool(same_w); return t


def main():
    t = tests(); print("tests", t, flush=True)
    if "--tests" in sys.argv:
        raise SystemExit(0 if all(t.values()) else 1)
    from v107_01_matched import contam_set
    R = json.load(open(RES / "matrix.json")); tr, te = (pd.read_parquet(MD / f"{k}.parquet") for k in ("train", "test")); newpos = set(pd.concat([tr, te]).query("goldStandardSet == 1").geneId)
    P = {u: get_rows(u, contam_set() | newpos) for u in ("UKB", "FinnGen")}; need = set(P["UKB"].studyLocusId) | set(P["FinnGen"].studyLocusId)
    a = pd.concat([ds.dataset(f).to_table(columns=["studyLocusId", "studyId", "variantId", "finemappingMethod"], filter=pc.field("studyLocusId").isin(sorted(need))).to_pandas() for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet")))])
    b = ds.dataset(str(D26 / "credible_set/00000000.parquet")).to_table(columns=["id", "chromosome", "studyId", "leadVariantId", "fineMappingMethod"], filter=pc.field("studyType") == "gwas").to_pandas().astype({"chromosome": str, "fineMappingMethod": str})
    chrom = b.set_index("id").chromosome; tr["chrom"] = tr.credibleSetId.map(chrom)
    key = lambda s, v, m: s + "|" + v + "|" + m.str.upper().str.replace("-", "").str.replace("_", "")  # noqa: E731
    kb = pd.Series(b.id.to_numpy(), index=key(b.studyId, b.leadVariantId, b.fineMappingMethod)); kb = kb[~kb.index.duplicated(keep=False)]; mp = dict(zip(a.studyLocusId, key(a.studyId, a.variantId, a.finemappingMethod).map(kb)))
    out = {"tests": t}; KEEP = {}; SC = {}
    arms = {"FULL": FE, **{f"no_{k}": [f for f in FE if OF[f] != k] for k in F8}, "no_PQTLALL": [f for f in FE if OF[f] not in ("PQTL", "TRANSPQTL")]}
    for u, p in P.items():
        p["cs"] = p.studyLocusId.map(mp); p = p[p.cs.notna()].reset_index(drop=True); ls = [l for l in LAB if (p.source == l).sum() >= 10]; p = p[p.source.isin(ls)].reset_index(drop=True)
        c = p[["cs", "candidates"]].drop_duplicates("cs").explode("candidates").rename(columns={"candidates": "geneId"})
        F = pd.concat([ds.dataset(f).to_table(columns=["credibleSetId", "geneId", *FE], filter=pc.field("credibleSetId").isin(sorted(set(p.cs))) & (pc.field("isProteinCoding") == 1)).to_pandas() for f in sorted(glob.glob(str(D26 / "l2g_feature_matrix/*.parquet")))])
        F = F.merge(c, left_on=["credibleSetId", "geneId"], right_on=["cs", "geneId"], validate="one_to_one").reset_index(drop=True); F["chrom"] = F.credibleSetId.map(chrom)
        KEEP[u] = (p, F, ls)
    A_ = pd.concat([KEEP[u][1] for u in KEEP], ignore_index=True)  # both universes scored by the same fits
    for an, fs in arms.items():
        s = pd.Series(np.nan, index=A_.index)
        for ch in sorted(A_.chrom.unique()):
            i = A_.chrom == ch; s[i] = train_predict(tr[tr.chrom != ch], A_[i], fs, R["seeds"]).astype(np.float64).mean(1)
        SC[an] = s; print("fitted", an, flush=True)
    off = 0
    for u, (p, F, ls) in KEEP.items():
        st = pd.read_parquet(RES / f"picks_{u}.parquet"); st = st[~st.new_positive & st.source.isin(ls)].reset_index(drop=True)
        r = {"rows_identical": bool(len(st) == len(p) and (st.cs26 == p.cs).all() and (st.called == p.called).all() and (st.source == p.source).all())}; Y = {"body": credit(p.body, p.called)}; same = {}
        for an in arms:
            s = pd.Series(SC[an].to_numpy()[off:off + len(F)], index=F.index)
            g = F[s == s.groupby(F.credibleSetId).transform("max")].groupby("credibleSetId").geneId.agg(sorted); p[an] = p.cs.map(g); same[an] = round(float(np.mean([list(x) == list(z) for x, z in zip(p[an], st[f"pick_{an}"])])), 5); Y[an] = credit(p[an], p.called); print(u, an, same[an], flush=True)
        r["share_of_rows_with_identical_pick"] = same; A = ["FULL"] + [f"no_{k}" for k in F8]
        z = boots(np.column_stack([Y["FULL"] - Y[f"no_{k}"] for k in F8]), comps(p, ["TSS", "body", "L2G", "cS2G"] + A), p.source.to_numpy()); v = lambda k, l, w: z[l][w][..., F8.index(k)]  # noqa: E731
        c0, c1 = contrasts(v, ls, 0), contrasts(v, ls, 1); r["contrasts"] = {k: {"est": float(c0[k]), "ci95": q95(c1[k])} for k in c0}; ea = {}
        for nm, m in (("pqtl_coloc", (p.source == "pqtl_coloc").to_numpy()), ("INDEP", p.source.isin(["coding_ind", "burden", "crispri"]).to_numpy())):
            q = p[m].reset_index(drop=True); d = np.column_stack([Y["FULL"][m] - Y["body"][m], Y["no_PQTLALL"][m] - Y["body"][m], Y["FULL"][m] - Y["no_PQTLALL"][m]]); e = boots(d, comps(q, ["body", "FULL", "no_PQTLALL", "no_PQTL"]), np.array(["x"] * len(q)))["x"]
            ea[nm] = {k: {"est": float(e[0][i]), "ci95": q95(e[1][:, i])} for i, k in enumerate(("FULL-body", "NOPQTL-body", "FULL-NOPQTL"))}
        r["claim_A"] = ea; wa = word_a(ea["pqtl_coloc"]["FULL-body"]["est"], ea["pqtl_coloc"]["NOPQTL-body"]["est"], ea["pqtl_coloc"]["FULL-NOPQTL"]["ci95"], ea["INDEP"]["FULL-NOPQTL"]["ci95"]); wb, wo = words(r["contrasts"], wa)
        M = R[u]["primary"]; mc = {**M["contrasts"], "S_without_pQTL_families": M["S_without_pQTL_families"]}; me = M["claim_A"]["estimates"]; r["words"] = {"A": wa, "B": wb, "overall": wo}
        r["words_match"] = wa == M["claim_A"]["quantities"]["verdict"] and wb == M["decision"] and wo == M["overall"]
        r["max_abs_diff_estimates_pp"] = max([abs(r["contrasts"][k]["est"] - mc[k]["est"]) for k in r["contrasts"]] + [abs(ea[g][k]["est"] - me[g][k]["diff_pp_exact"]) for g in ea for k in ea[g]])
        r["max_abs_diff_ci_pp"] = max([abs(x - y) for k in r["contrasts"] for x, y in zip(r["contrasts"][k]["ci95"], mc[k]["ci95"])] + [abs(x - y) for g in ea for k in ea[g] for x, y in zip(ea[g][k]["ci95"], me[g][k]["ci95_exact"])])
        off += len(F); out[u] = r; json.dump(out, open(RES / "verify.json", "w"), indent=1); print(u, json.dumps({k: r[k] for k in ("rows_identical", "words", "words_match", "max_abs_diff_estimates_pp", "max_abs_diff_ci_pp")}), flush=True)
    te["s"] = train_predict(tr, te, FE, [777])[:, 0]; pos = te.goldStandardSet == 1; k = te.s == te.groupby("credibleSetId").s.transform("max"); pub = json.load(open(MD / "metrics.json"))["heldOut"]["topOneAccuracy"]
    out["heldout_top1_train_only_seed777"] = float(k[pos].mean()); out["heldout_published"] = pub; H = json.load(open(RES / "heldout.json")); he = {}
    g = te[pos].groupby("credibleSetId").geneId.agg(sorted); q = pd.DataFrame({"called": g.str[0], "x": g}).reset_index(); cl = pd.Series(comps(q, ["x"]), index=q.credibleSetId); e0 = train_predict(tr, te, FE, R["seeds"]).mean(1)
    fs = [f for f in FE if OF[f] not in ("PQTL", "TRANSPQTL")]; e1 = train_predict(tr, te, fs, R["seeds"]).mean(1); tp = lambda s: (pd.Series(s, index=te.index) == pd.Series(s, index=te.index).groupby(te.credibleSetId).transform("max"))[pos].to_numpy(float)  # noqa: E731
    d = tp(e0) - tp(e1); z = boots(d[:, None], te.credibleSetId[pos].map(cl).to_numpy(), np.array(["x"] * len(d)))["x"]; m = H["arms"]["no_PQTLALL"]["unweighted"]
    he = {"drop_without_pqtl_pp": float(z[0][0]), "ci95": q95(z[1][:, 0]), "main": m["drop_pp"], "main_ci95": m["drop_ci95_pp"]}; out["heldout"] = he
    out["all_match"] = bool(all(t.values()) and all(out[u]["rows_identical"] and out[u]["words_match"] and out[u]["max_abs_diff_estimates_pp"] < .1 for u in P) and out["UKB"]["max_abs_diff_ci_pp"] < 1 and abs(out["heldout_top1_train_only_seed777"] - pub) < 1e-3 and abs(he["drop_without_pqtl_pp"] - he["main"]) < .2)
    json.dump(out, open(RES / "verify.json", "w"), indent=1); print("VERIFIED" if out["all_match"] else "VERIFICATION FAILED", he, flush=True); raise SystemExit(0 if out["all_match"] else 1)


if __name__ == "__main__":
    main()
