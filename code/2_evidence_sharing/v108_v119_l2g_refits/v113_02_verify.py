"""v113_02 — independent recomputation for v113 (--exp drug) and v114 (--exp matrix). Own label join, own source classes, own candidate
filter, native xgboost.train, DataFrame-based top genes, connected-component clusters and multinomial bootstrap with another seed. Imports only
the v107 exclusion set and the Minikel universe / similarity loaders. Writes verify.json beside each result.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v113_l2g_drug/ (F8); amendments named in its code: Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v114_l2g_matrix.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_06/evidence/sourceId=, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards, Data/ot_gold_standards/gwas_gold_standards.191108.jsonl, Data/ot_gold_standards/otg_gs_230511.json and 1 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v113_02_verify.py --exp matrix  (logged runtime 6 min, logs/v114/v114_03_verify.log)
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v113_02_verify.py --exp drug  (logged runtime 3 min, logs/v113/v113_02_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v113_02_verify.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/1_core/v105_v117_frozen_label_tests"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
from v108_03_verify import params_from_schema  # noqa: E402
OT = Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction"
MD = REPO / "Data/ot_l2g_model_25_12"
FEATS = json.load(open(MD / "config.json"))["sklearn"]["columns"][3:]
PAR, NR = params_from_schema()
TR = pd.read_parquet(MD / "train.parquet").reset_index(drop=True)


def meta(ids, cols):
    t = pd.concat([ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", *cols], filter=pc.field("studyLocusId").isin(sorted(ids))).to_pandas()
                   for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet")))])
    return t.set_index("studyLocusId")


TR["chrom"] = TR.studyLocusId.map(meta(set(TR.studyLocusId), ["chromosome"]).chromosome.astype(str))


def lst(s):
    return s.map(lambda x: sorted(x) if isinstance(x, (list, np.ndarray)) else [])


def rows(u, src, exclude):
    L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet").reset_index(drop=True)
    q = pd.read_parquet(REPO / f"results/v114_l2g_matrix/qtl_calls_{u}.parquet").set_index("studyLocusId")  # includes the pQTL calls
    for c in ("pqtl", "eqtl", "sqtl"):
        L[f"call_{c}_coloc"] = L.studyLocusId.map(q[f"call_{c}_coloc"])
    L["cs2g"] = pd.read_parquet(REPO / f"results/v102/cs2g_picks_{u}.parquet").cs2g_top
    P = []
    for s in src:
        c = lst(L[f"call_{s}"]); k = c.str.len() == 1
        d = pd.DataFrame({"u": u, "i": L.index[k], "source": s, "called": c[k].str[0], "sl": L.studyLocusId[k], "chrom": L.chrom[k].astype(str), "cand": lst(L.candidates[k]),
                          "TSS": lst(L.nearest1[k]), "body": lst(L.nearest_body[k]), "L2G": lst(L.l2g_top[k]), "cS2G": lst(L.cs2g[k])})
        P.append(d[(d[["TSS", "body", "L2G", "cS2G"]].map(len) > 0).all(axis=1) & ~d.called.isin(exclude)])
    return pd.concat(P, ignore_index=True)


def features(P):
    c = P.drop_duplicates("sl")[["sl", "chrom", "cand"]].explode("cand").rename(columns={"sl": "studyLocusId", "cand": "geneId"})
    f = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))), format="parquet").to_table(
        filter=pc.field("studyLocusId").isin(sorted(set(c.studyLocusId))) & (pc.field("isProteinCoding") == 1)).to_pandas()
    return f.merge(c, on=["studyLocusId", "geneId"], validate="one_to_one")


def best(F, feats, keep, loco, seed=777):
    p = dict(PAR, seed=seed); s = pd.Series(np.nan, index=F.index)
    for c in (sorted(F.chrom.unique()) if loco else [None]):
        k = keep & (TR.chrom != c) if loco else keep; t = F.chrom == c if loco else pd.Series(True, index=F.index)
        m = xgb.train(p, xgb.DMatrix(TR.loc[k, feats].to_numpy(np.float32), label=TR.loc[k, "goldStandardSet"]), NR)
        s[t] = m.predict(xgb.DMatrix(F.loc[t, feats].to_numpy(np.float32)))
    mx = s.groupby(F.studyLocusId).transform("max")
    return F[s == mx].groupby("studyLocusId").geneId.agg(sorted), s.groupby(F.studyLocusId).max()


def credit(picks, called):
    return np.array([(c in p) / len(p) for p, c in zip(picks, called)])


def comps(P, cols):
    r, g = [], []
    for n, t in enumerate(zip(P.called, *[P[c] for c in cols])):
        z = {t[0]}.union(*map(set, t[1:])); r += [n] * len(z); g += list(z)
    gi = {x: i for i, x in enumerate(sorted(set(g)))}
    return connected_components(coo_matrix((np.ones(len(r)), (r, [len(P) + gi[x] for x in g])), shape=(len(P) + len(gi),) * 2), directed=False)[1][:len(P)]


def boots(D, cl, cells, n=2000, seed=987):
    """D rows x contrasts, cells = label per row -> dict label -> (estimate, replicates)."""
    k = pd.factorize(cl)[0]; W = np.random.default_rng(seed).multinomial(k.max() + 1, np.full(k.max() + 1, 1 / (k.max() + 1)), size=n)
    out = {}
    for l in pd.unique(cells):
        m = cells == l; num = np.stack([np.bincount(k[m], D[m, j], k.max() + 1) for j in range(D.shape[1])], 1); den = np.bincount(k[m], minlength=k.max() + 1)
        out[l] = (100 * D[m].mean(0), 100 * (W @ num) / (W @ den)[:, None])
    return out


def q95(x):
    return [float(v) for v in np.quantile(x, [0.025, 0.975])]


def matrix(contam):
    R = json.load(open(REPO / "results/v114_l2g_matrix/matrix.json")); fam = R["families"]
    pre = {"PQTL": "pQtl", "EQTL": "eQtl", "SQTL": "sQtl", "VEP": "vep", "DIST": "distance"}
    of = {f: next((k for k, v in pre.items() if f.startswith(v)), "CONTEXT") for f in FEATS}
    armset = {"pqtl_coloc": ("no_PQTL", "no_QTL"), "eqtl_coloc": ("no_EQTL", "no_QTL"), "sqtl_coloc": ("no_SQTL", "no_QTL"), "coding_own": ("no_VEP", "no_VEPDIST"), "coding_ind": ("FULL", "no_VEP"), "burden": ("FULL", "no_VEP"), "crispri": ("FULL", "FULL")}
    if any((x["D1_arm"], x["D2_arm"]) != armset[l] for u in ("UKB", "FinnGen") for l, x in R[u]["ranking"].items()):
        raise SystemExit("ranking arms differ from the registration")
    res = {"families_match": all(sorted(fam[k]) == sorted(f for f in FEATS if of[f] == k) for k in fam)}
    lab = ["pqtl_coloc", "eqtl_coloc", "sqtl_coloc", "coding_own", "coding_ind", "burden", "crispri"]; F6 = list(fam)
    for u in ("UKB", "FinnGen"):
        P = rows(u, lab, contam); ls = [l for l in lab if (P.source == l).sum() >= 10]; P = P[P.source.isin(ls)].reset_index(drop=True); F = features(P)
        arm = {"FULL": FEATS, **{f"no_{k}": [f for f in FEATS if of[f] != k] for k in F6}, "no_QTL": [f for f in FEATS if "Qtl" not in f],
               "no_VEPDIST": [f for f in FEATS if of[f] not in ("VEP", "DIST")]}
        stored = pd.read_parquet(REPO / f"results/v114_l2g_matrix/picks_{u}.parquet"); same = {}
        for a, fs in arm.items():
            P[a] = P.sl.map(best(F, fs, pd.Series(True, index=TR.index), True)[0]); same[a] = bool(len(P) == len(stored) and all(list(x) == list(y) for x, y in zip(P[a], stored[f"pick_{a}"])))
        A7 = ["FULL"] + [f"no_{k}" for k in F6]; Y = {a: credit(P[a], P.called) for a in list(arm) + ["TSS", "body", "cS2G"]}
        B = boots(np.column_stack([Y["FULL"] - Y[f"no_{k}"] for k in F6]), comps(P, ["TSS", "body", "L2G", "cS2G"] + A7), P.source.to_numpy())
        sh = {"PQTL": "pqtl_coloc", "EQTL": "eqtl_coloc", "SQTL": "sqtl_coloc", "VEP": "coding_own"}; qt = ls[:3] if ls[0] == "pqtl_coloc" else []
        part = lambda k, l: (k in ("PQTL", "EQTL", "SQTL") and l in qt and sh[k] != l) or (k == "VEP" and l in ("coding_ind", "burden")) or (k == "DIST" and l == "coding_own")  # noqa: E731
        v = lambda k, l, w: B[l][w][..., F6.index(k)]  # noqa: E731
        con = {}
        for w in (0, 1):
            dj = [(k, l) for k in F6 for l in ls if sh.get(k) != l and not part(k, l)]
            ex = {k: v(k, sh[k], w) - sum(v(k, l, w) for a, l in dj if a == k) / sum(a == k for a, _ in dj) for k in sh}
            con[w] = {"S": sum(v(k, sh[k], w) for k in sh) / 4 - sum(v(k, l, w) for k, l in dj) / len(dj), **{f"excess_{k}": x for k, x in ex.items()},
                      "W": sum(ex.values()) / 4, "W3": (ex["EQTL"] + ex["SQTL"] + ex["VEP"]) / 3}
            for k in sh:
                o = [a for a in F6 if a != k and (a, sh[k]) in dj and any((a, l) in dj and (k, l) in dj for l in ls)]; t = 0
                for a in o:
                    cm = [l for l in ls if (a, l) in dj and (k, l) in dj]; t = t + v(a, sh[k], w) - sum(v(a, l, w) for l in cm) / len(cm)
                con[w][f"dd_{k}"] = ex[k] - t / len(o)
            G = pd.DataFrame([(k, l, float(sh.get(k) == l), float(part(k, l))) for k in F6 for l in ls], columns=["f", "l", "s", "p"])
            Xd = np.column_stack([pd.get_dummies(G.f).to_numpy(float), pd.get_dummies(G.l).to_numpy(float), G.s, G.p])  # rank-deficient on purpose: pinv gives the same s, p
            co = np.linalg.pinv(Xd) @ np.array([v(k, l, w) for k, l in zip(G.f, G.l)]); con[w]["additive_shared"], con[w]["additive_partly"] = co[-2], co[-1]
        c = {k: {"est": float(con[0][k]), "ci95": q95(con[1][k])} for k in con[0]}
        def verdict(c):
            m = {k: c[k]["est"] >= 2 and c[k]["ci95"][0] > 0 for k in c}; ok = [k for k in sh if m[f"excess_{k}"] and m[f"dd_{k}"]]; t = [k for k in ok if k != "PQTL"]
            if c["S"]["ci95"][0] > 0 and m["W3"]:
                if len(t) >= 2 and m["additive_shared"]:
                    return "general rule supported"
                if m["excess_EQTL"] + m["excess_SQTL"] + m["excess_VEP"] >= 2:
                    return "not separable from label sensitivity"
            return "not supported" if "PQTL" not in ok or len(t) > 1 else "partly general" if t else "specific to pQTL"
        dec = verdict(c); dec_main = verdict(R[u]["contrasts"])
        hi = {f"{k}_coloc": set(map(tuple, F.loc[F[f"{k[0]}QtlColocH4Maximum"] >= 0.8 - 1e-6, ["studyLocusId", "geneId"]].to_numpy())) for k in ("pqtl", "eqtl", "sqtl")}
        r = R[u]; dcell = max(abs(r["cells"][f"{k}|{l}"]["drop_pp"] - float(v(k, l, 0))) for k in F6 for l in ls)
        acc = {l: {k: 100 * Y[k][(P.source == l).to_numpy()].mean() for k in ("cS2G", "body", "TSS")} | {
            "D2": 100 * Y[r["ranking"][l]["D2_arm"]][(P.source == l).to_numpy()].mean(), "D1": 100 * Y[r["ranking"][l]["D1_arm"]][(P.source == l).to_numpy()].mean(), "FULL": 100 * Y["FULL"][(P.source == l).to_numpy()].mean()} for l in ls}
        res[u] = {"picks_identical": same, "cells_max_abs_diff_pp": float(dcell), "contrasts": c, "contrast_max_abs_diff_pp": max(abs(c[k]["est"] - r["contrasts"][k]["est"]) for k in c),
                  "ci_max_abs_diff_pp": max(abs(a - b) for k in c for a, b in zip(c[k]["ci95"], r["contrasts"][k]["ci95"])), "decision_own_bootstrap": dec, "decision_from_main_intervals": dec_main, "decision_match": dec_main == r["decision"],
                  "own_call_has_feature_h4_ge_0.8": {l: float(np.mean([(a, g) in h for a, g in zip(P.sl[P.source == l], P.called[P.source == l])])) for l, h in hi.items() if l in ls},
                  "ranking_acc_max_abs_diff_pp": float(max(abs(acc[l][k] - r["ranking"][l]["acc"][k]) for l in ls for k in acc[l]))}
        res[u]["all_match"] = bool(all(same.values()) and dcell < 1e-9 and res[u]["contrast_max_abs_diff_pp"] < 1e-9 and res[u]["decision_match"] and res[u]["ranking_acc_max_abs_diff_pp"] < 1e-9
                                 and (u != "UKB" or res[u]["ci_max_abs_diff_pp"] < 1.0) and min(res[u]["own_call_has_feature_h4_ge_0.8"].values(), default=1) > 0.99
                                 and all(sorted(r["ranking"][l]["ranking_corrected"], key=lambda k: -acc[l][k]) == r["ranking"][l]["ranking_corrected"] for l in ls))
        print(u, json.dumps(res[u]), flush=True)
    return res, REPO / "results/v114_l2g_matrix/verify.json"


def drug(contam):
    R = json.load(open(REPO / "results/v113_l2g_drug/drug.json"))
    # source classes by a separate route: every positive's list pairs looked up in long tables
    ev = lambda s, f: ds.dataset(sorted(glob.glob(str(REPO / f"Data/ot_25_06/evidence/sourceId={s}/*.parquet"))), format="parquet").to_table(columns=["targetId", "diseaseId", "clinicalPhase", "score"]).to_pandas().query(f)[["targetId", "diseaseId"]]  # noqa: E731
    dr = [ev("chembl", "clinicalPhase in (3, 4)")]; nd = [ev(s, "score >= 0.95") for s in ("eva", "uniprot_variants", "gene2phenotype", "genomics_england", "clingen", "uniprot_literature", "orphanet")]
    lg = pd.json_normalize([json.loads(x) for x in open(REPO / "Data/ot_gold_standards/otg_gs_230511.json")])
    lg = lg[lg["gold_standard_info.highest_confidence"].isin(["High", "Medium"])].explode("trait_info.ontology").rename(columns={"gold_standard_info.gene_id": "targetId", "trait_info.ontology": "diseaseId", "metadata.set_label": "set"})
    od = pd.json_normalize([json.loads(x) for x in open(REPO / "Data/ot_gold_standards/gwas_gold_standards.191108.jsonl")])
    od = od.explode("trait_info.ontology").rename(columns={"gold_standard_info.gene_id": "targetId", "trait_info.ontology": "diseaseId", "metadata.set_label": "old"})[["targetId", "diseaseId", "old"]]
    j = lg[lg.set == "otg_original"].merge(od, on=["targetId", "diseaseId"])
    dr += [lg[lg.set == "ot_platform"], j[j.old.str.startswith("ChEMBL")]]; nd += [j[~j.old.str.startswith("ChEMBL")]]
    gs = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_gold_standard_input/*.json")))]).query("goldStandardSet == 'positive'")
    p = TR[TR.goldStandardSet == 1][["studyLocusId", "geneId"]].join(meta(set(TR.studyLocusId), ["studyId", "variantId"]), on="studyLocusId").merge(
        gs[["studyId", "variantId", "geneId", "diseaseIds"]].drop_duplicates(["studyId", "variantId", "geneId"]), on=["studyId", "variantId", "geneId"])
    x = p.explode("diseaseIds").rename(columns={"geneId": "targetId", "diseaseIds": "diseaseId"})
    hit = lambda t: set(map(tuple, x.merge(pd.concat(t)[["targetId", "diseaseId"]].drop_duplicates(), on=["targetId", "diseaseId"])[["studyLocusId", "targetId"]].to_numpy()))  # noqa: E731
    hd, hn = hit(dr), hit(nd); key = list(zip(p.studyLocusId, p.geneId)); do = {k for k in key if k in hd and k not in hn}; nodrug = ~TR.studyLocusId.isin({k[0] for k in do})
    res = {"drug_only_rows": len(do), "positives_removed": int(TR.goldStandardSet[~nodrug].sum()), "positives_removed_match": int(TR.goldStandardSet[~nodrug].sum()) == R["removed_positives"]["NODRUG"]}
    P = pd.concat([rows(u, ["chembl"], set()).assign(panel="drug") for u in ("UKB", "FinnGen")] + [rows(u, ["coding_ind", "burden"], set()).assign(panel="control") for u in ("UKB", "FinnGen")], ignore_index=True)
    P.loc[(P.panel == "control") & P.called.isin(contam), "panel"] = "control_excluded_genes"  # kept for the joint clusters, as in the main run
    F = features(P); al = pd.Series(True, index=TR.index)
    for n, k, lo in (("FULL_REL", al, False), ("NODRUG_REL", nodrug, False), ("FULL_LOCO", al, True), ("NODRUG_LOCO", nodrug, True)):
        P[n] = P.sl.map(best(F, FEATS, k, lo)[0])
    # RANDOM arm: own draws with another seed, same rule (20 draws) -> agreement expected within draw noise, not exact
    cl = pd.Series([("d" if k in hd else "") + ("n" if k in hn else "") for k in key]).groupby(p.studyLocusId.to_numpy()).agg(set); pool = sorted(cl.index[cl == {"n"}]); np_ = p.groupby("studyLocusId").size()
    DR = json.load(open(REPO / "results/v113_l2g_drug/random_draws.json")); nd_ = sum(k.startswith("RAND_") for k in DR); good, rep = [], []; npos = np_.to_dict()
    for n_ in range(nd_):
        x_ = DR[f"RAND_{n_}"]; tot = sum(npos[a] for a in x_); good.append(len(set(x_)) == len(x_) and set(x_) <= set(pool) and tot >= res["positives_removed"] > tot - npos[x_[-1]] - 2)
        rep.append(credit(P.sl.map(best(F, FEATS, ~TR.studyLocusId.isin(set(x_)), False)[0]), P.called))
    res["main_draws_valid"] = all(good) and len({tuple(sorted(DR[f"RAND_{n_}"])) for n_ in range(nd_)}) == nd_
    g = np.random.default_rng(5150); draws = []
    for _ in range(20):
        o = g.permutation(pool); n = 0; i = 0
        while n < res["positives_removed"]:
            n += np_[o[i]]; i += 1
        draws.append(credit(P.sl.map(best(F, FEATS, ~TR.studyLocusId.isin(set(o[:i])), False)[0]), P.called))
    y = {k: credit(P[k], P.called) for k in ("body", "L2G", "FULL_REL", "NODRUG_REL", "FULL_LOCO", "NODRUG_LOCO")}; rm = np.mean(rep, 0); own = np.mean(draws, 0)
    D = np.column_stack([y["FULL_REL"] - y["body"], rm - y["NODRUG_REL"], y["FULL_REL"] - y["NODRUG_REL"], y["FULL_REL"] - y["FULL_LOCO"], y["FULL_LOCO"] - y["NODRUG_LOCO"], own - y["NODRUG_REL"]])
    B = boots(D, comps(P, ["TSS", "body", "L2G", "cS2G", "FULL_REL", "NODRUG_REL", "FULL_LOCO", "NODRUG_LOCO"]), P.panel.to_numpy())
    nm = ["A", "E", "raw_drop", "I", "raw_drop_loco"]; m = 0; cd = 0
    for pn in ("drug", "control"):
        res[pn] = {k: {"est": float(B[pn][0][i]), "ci95": q95(B[pn][1][:, i])} for i, k in enumerate(nm)} | {"n": int((P.panel == pn).sum())}
        m = max(m, *[abs(res[pn][k]["est"] - R["panels"][pn][k]["est"]) for k in nm]); res[pn]["E_with_own_random_draws"] = {"est": float(B[pn][0][5]), "ci95": q95(B[pn][1][:, 5])}
        cd = max(cd, *[abs(a - b) for k in nm for a, b in zip(res[pn][k]["ci95"], R["panels"][pn][k]["ci95"])])
    def verdict(d, c):
        x = d["E"]["est"] / d["A"]["est"] if d["A"]["est"] > 0 else None; lo, up = d["E"]["ci95"]
        w = "undecided" if x is None else ("mainly from drug labels" if x >= .5 else "partly from drug labels") if lo > 0 else "not mainly from drug labels" if up < d["A"]["est"] / 2 else "undecided"
        return w + ("" if c["E"]["ci95"][0] > -2 and c["E"]["ci95"][1] < 2 else " (not specific)")
    res.update(exact_contrasts_max_abs_diff_pp=float(m), ci_max_abs_diff_pp=float(cd), decision_own_bootstrap=verdict(res["drug"], res["control"]),
               decision_from_main_intervals=verdict(R["panels"]["drug"], R["panels"]["control"]))
    res["decision_match"] = res["decision_from_main_intervals"] == R["decision"]
    # relative success from the stored picks, own support rule and counts
    from v104_01_e1_validate import load_common, sim_lookup
    from v104_lib import ti_universe
    T = ti_universe(*load_common()); sim = pd.DataFrame(list(sim_lookup()), columns=["indication_mesh_id", "mesh"]); ids = pd.DataFrame({"mesh": T.indication_mesh_id.unique()}); ids["indication_mesh_id"] = ids.mesh
    sim = pd.concat([sim, ids]).drop_duplicates(); K = pd.read_parquet(REPO / "results/v113_l2g_drug/picks_rs.parquet").merge(pd.read_parquet(REPO / "results/v104/e1_loci.parquet", columns=["gid", "mesh"]), on="gid")
    from v100_10_b1_benchmarks import genes_pc
    gp = genes_pc(); cm = meta(set(K.studyLocusId), ["chromosome", "position"]).reset_index(); cm["chromosome"] = cm.chromosome.astype(str); Cd = []
    for ch, a in cm.groupby("chromosome"):
        b = gp[gp.chrom.astype(str) == ch]
        for z in np.array_split(a, max(1, len(a) // 2000)):
            near = np.abs(b.tss.to_numpy()[None] - z.position.to_numpy()[:, None]) <= 500_000; x1, x2 = np.nonzero(near)
            Cd.append(pd.DataFrame({"studyLocusId": z.studyLocusId.to_numpy()[x1], "geneId": b.gene.to_numpy()[x2], "chrom": ch}))
    Cd = pd.concat(Cd).drop_duplicates(); sy = dict(zip(gp.gene, gp.symbol))
    G = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))), format="parquet").to_table(
        filter=pc.field("studyLocusId").isin(sorted(set(cm.studyLocusId))) & (pc.field("isProteinCoding") == 1)).to_pandas().merge(Cd, on=["studyLocusId", "geneId"], validate="one_to_one")
    rp = {}
    for a, k_, lo_ in (("FULL_REL", al, False), ("NODRUG_REL", nodrug, False), ("FULL_LOCO", al, True), ("NODRUG_LOCO", nodrug, True)):
        t_, mx_ = best(G, FEATS, k_, lo_); t_ = t_[mx_ >= 0.05].map(lambda x: sorted({sy.get(q, q) for q in x})).to_dict()
        rp[a] = bool(all(t_.get(q, []) == list(w) for q, w in zip(K.studyLocusId, K[a])))
    res["rs_picks_identical"] = rp; del G
    rs = {}
    for a in ("FULL_REL", "NODRUG_REL", "FULL_LOCO", "NODRUG_LOCO"):
        e = K[[a, "mesh"]].explode(a).explode("mesh").dropna().drop_duplicates().rename(columns={a: "gene"}); s = T.reset_index().merge(sim, on="indication_mesh_id").merge(e, on=["gene", "mesh"])["index"].unique()
        z = T.index.isin(s); c = T.in_clinic.to_numpy(bool); la = T.launched.to_numpy(bool); rs[a] = float((la & c & z).sum() / (c & z).sum() / ((la & c & ~z).sum() / (c & ~z).sum()))
    res["rs"] = rs; res["rs_max_abs_diff"] = max(abs(rs[a] - R["relative_success"]["arms"][a]["rs"]) for a in rs)
    res["all_match"] = bool(m < 1e-9 and cd < 1.0 and res["main_draws_valid"] and all(rp.values()) and res["positives_removed_match"] and res["decision_match"] and res["rs_max_abs_diff"] < 1e-9)
    print(json.dumps(res), flush=True)
    return res, REPO / "results/v113_l2g_drug/verify.json"


def tests():
    import v113_lib as L
    t = {}
    def raises(f, kinds):
        try:
            f(); return False
        except kinds:
            return True
    t["family_missing_feature_raises"] = raises(lambda: L.check_families(FEATS[1:]), ValueError)
    t["duplicate_feature_raises"] = raises(lambda: L.check_families(FEATS + FEATS[:1]), ValueError)
    t["nonfinite_ci_raises"] = raises(lambda: L.ci([1.0, np.nan]), ValueError)
    z = pd.DataFrame({"studyLocusId": ["a"] * 3 + ["b"], "geneId": ["g1", "g2", "gx", "g3"], **{f: 0.0 for f in FEATS}})
    s = L.Scorer(z, {"a": {"g1", "g2"}, "b": {"g3"}}, FEATS, {}, TR.head(5), TR.chrom.head(5))
    t["tie_and_noncandidate"] = s.tops(np.array([.5, .5, .1])) == {"a": ["g1", "g2"], "b": ["g3"]}
    t["credible_set_without_candidates_raises"] = raises(lambda: L.Scorer(z, {"a": {"g1"}, "b": {"g9"}}, FEATS, {}, TR.head(5), TR.chrom.head(5)), RuntimeError)
    b = L.boot_means(np.array([[1.0], [0.0], [1.0]]), np.array([0, 0, 1]), 2, np.array([0, 0, 0]), 10, 1)
    t["single_cluster_bootstrap_is_constant"] = bool(np.allclose(b[:, 0], .5) and np.allclose(b[:, 1], 1))
    return t


def main():
    from v107_01_matched import contam_set
    exp = sys.argv[sys.argv.index("--exp") + 1]; t = tests(); print("tests", t, flush=True)
    if exp == "tests":
        raise SystemExit(0 if all(t.values()) else 1)
    r, f = (matrix if exp == "matrix" else drug)(contam_set()); r["tests"] = t; r["tests_all_pass"] = all(t.values())
    json.dump(r, open(f, "w"), indent=1)
    ok = r["tests_all_pass"] and (r["all_match"] if exp == "drug" else r["families_match"] and r["UKB"]["all_match"] and r["FinnGen"]["all_match"])
    print("VERIFIED" if ok else "VERIFICATION FAILED", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
