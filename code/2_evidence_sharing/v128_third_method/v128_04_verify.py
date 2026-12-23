"""v128_04 — independent recomputation of Amendment 35. Labels re-read from their frozen sources, locus-relative inputs by the authors' own create_relative_annotation (their
file, run per locus), boosters read again from the model files, own picks, own contrasts, component clusters and multinomial bootstrap with another seed. Imports nothing from v128_01 to v128_03.
Writes results/v128_third_method/verify.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v128_third_method/ (F44); amendments named in its code: Amendment 35.
  Inputs from earlier results (paths written in this file or its imports): v102, v114_l2g_matrix, v117_swap, v124_crispr_labels.
  Raw inputs named in this file or its imports: Data/flames.
  Run: .venv/bin/python code/2_evidence_sharing/v128_third_method/v128_04_verify.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v128/v128_04_verify.py
End of reproduction notes.
"""
import importlib.util
import json
import pickletools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

warnings.filterwarnings("ignore"); R = Path(__file__).resolve().parents[3]; O = R / "results/v128_third_method"; F = R / "Data/flames"; P = F / "FLAMES_paper_analyses-main"; M = json.load(open(O / "matrix.json"))
sys.modules.setdefault("Query_api", type(sys)("Query_api")); sp = importlib.util.spec_from_file_location("fa", F / "annotate.py"); fa = importlib.util.module_from_spec(sp); sp.loader.exec_module(fa); FE = (P / "Model/features.txt").read_text().split()
REM = {"EQTL_GTEX": ["GTEX"], "EQTL_EQTLGEN": ["eQTLgen"], "EQTL_CATALOGUE": ["eQTL_eQTLCatalog"], "RQTL_CATALOGUE": ["rQTL"], "CODING": ["VEP", "CADD"], "REGULATORY": ["Roadmap", "HACER", "Promoter", "F5", "HiC", "GeneHancer", "EpiMap", "ABC", "cicero"], "MAGMA": ["MAGMA"], "DISTANCE": ["distance"]}
QL = ["eqtl_gtex", "eqtl_other", "sqtl_coloc", "pqtl_coloc"]; ORDER = QL + ["coding_own", "coding_ind", "burden", "crispri"]; Q4 = ["EQTL_GTEX", "EQTL_EQTLGEN", "EQTL_CATALOGUE", "RQTL_CATALOGUE"]


def labels():
    e = pd.read_parquet(R / "results/v117_swap/qtl_calls.parquet"); e = e[e.ty == "eqtl"]; g = {"eqtl_gtex": e[e.proj == "GTEx"], "eqtl_other": e[e.proj != "GTEx"]}; o = []
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(R / f"results/v102/loci_{u}.parquet").reset_index(names="i"); q = pd.read_parquet(R / f"results/v114_l2g_matrix/qtl_calls_{u}.parquet").set_index("studyLocusId"); x = L[["i", "studyLocusId", "candidates"]].explode("candidates")
        for l in ORDER:
            if l in g:
                z = x.merge(g[l][["sl", "gene"]].drop_duplicates(), left_on=["studyLocusId", "candidates"], right_on=["sl", "gene"]).groupby("i").gene.agg(lambda v: sorted(set(v)))
            else:
                z = (L.studyLocusId.map(q["call_" + l]) if l in ("sqtl_coloc", "pqtl_coloc") else L["call_" + l]).map(lambda v: sorted(v) if v is not None else []); z.index = L.i
            z = z[z.str.len() == 1].str[0]; o.append(L.set_index("i").loc[z.index, ["studyLocusId", "efo", "candidates", "nearest_body", "nearest1"]].assign(called=z, source=l, u=u))
    c = pd.read_parquet(R / "results/v124_crispr_labels/labels.parquet"); o.append(c[["studyLocusId", "efo", "candidates", "nearest_body", "nearest1"]].assign(called=c.gene, source="crispri", u=np.where(c.universe == "FinnGen", "FinnGen", "UKB"))); return pd.concat(o, ignore_index=True)


def main():
    A = pd.read_parquet(O / "genes.parquet"); cf = json.load(open(O / "inputs.json"))["cadd_fit"]; A["CADD_sum"] = [np.exp(cf[1]) * v ** cf[0] if v > .02 and g > 0 else 0.0 for v, g in zip(A.VEP_sum, A.pip_in_gene)]; raw = [f for f in FE if not f.startswith("rel_")] + ["weighted_TSS_distance"]; A["k"] = A.sl + "|" + A.efo
    L = labels(); L["k"] = L.studyLocusId + "|" + L.efo; L = L[L.k.isin(set(A.k))].drop_duplicates(["u", "k", "source", "called"]).reset_index(drop=True); A = A[A.k.isin(set(L.k))]
    A = pd.concat([fa.create_relative_annotation(g[["k", "ensg", "chrom", *raw]].copy()) for _, g in A.groupby("k")], ignore_index=True); cand = L.drop_duplicates("k").set_index("k").candidates.map(set)
    for k, c in L[["k", "candidates"]].itertuples(index=False):
        cand[k] |= set(c)
    keep = np.array([e in cand[k] for k, e in zip(A.k, A.ensg)]); B = {}
    for c in range(1, 23):
        b = xgb.Booster(); b.__setstate__({"handle": bytearray(max((a for o, a, _ in pickletools.genops((P / f"LOCO_models/LOCO_chr{c}_model.pkl").read_bytes()) if isinstance(a, (bytes, bytearray))), key=len))}); B[c] = b
    def pick(gone):
        X = A[FE].astype(float).copy(); X[[f for f in FE if any(t in f for t in gone)]] = 0.0; s = np.zeros(len(A))
        for c, i in A.groupby(A.chrom.astype(int)).indices.items():
            s[i] = B[c].predict(xgb.DMatrix(X.iloc[i].to_numpy(), feature_names=FE), iteration_range=(0, int(B[c].attr("best_iteration")) + 1))
        d = A.loc[keep, ["k", "ensg"]].assign(s=s[keep]); d = d[d.s.eq(d.groupby("k").s.transform("max"))]; return d.groupby("k").ensg.agg(sorted)
    used = {f: [x for x in FE if any(t in x for t in v)] for f, v in REM.items()}
    if sorted(sum(used.values(), [])) != sorted(FE):
        raise SystemExit("families do not partition the features")
    pk = {"FULL": pick([]), **{f: pick(v) for f, v in REM.items()}}; L = L[L.k.isin(pk["FULL"].index)].reset_index(drop=True); cr = lambda p: np.array([(c in x) / len(x) for x, c in zip(p, L.called)]); Y = {a: cr(L.k.map(v)) for a, v in pk.items()}; stored = pd.read_parquet(O / "rows.parquet"); res = {}  # noqa: E731
    j = L.merge(stored[["u", "locus_", "source", "called", *[f"pick_{a}" for a in pk]]], left_on=["u", "k", "source", "called"], right_on=["u", "locus_", "source", "called"], how="outer", indicator=True); res["rows_identical"] = bool((j._merge == "both").all()); res["picks_identical_pct"] = {a: 100 * float(np.mean([list(x) == list(y) for x, y in zip(j.k.map(v), j[f"pick_{a}"])])) for a, v in pk.items()} if res["rows_identical"] else None
    for u in ("UKB", "FinnGen"):
        m = M.get(u)
        if m is None:
            continue
        ls = m["labels"]; z = (L.u == u) & L.source.isin(ls); q = L[z].reset_index(drop=True); g = [{c, *a, *b, *d} for c, a, b, d in zip(q.called, q.nearest_body, q.nearest1, q.k.map(pk["FULL"]))]; al = {x: i for i, x in enumerate(sorted(set().union(*g)))}; r_, c_ = zip(*[(i, len(g) + al[x]) for i, s in enumerate(g) for x in s]); cl = connected_components(coo_matrix((np.ones(len(r_)), (r_, c_)), shape=(len(g) + len(al),) * 2), directed=False)[1][:len(g)]; k = pd.factorize(cl)[0]; W = np.random.default_rng(271828).multinomial(k.max() + 1, np.full(k.max() + 1, 1 / (k.max() + 1)), size=4000).astype(float); D = {}
        for f in REM:
            y = (Y["FULL"] - Y[f])[z.to_numpy()]
            for l in ls:
                i = (q.source == l).to_numpy(); D[(f, l)] = (100 * y[i].mean(), 100 * (W @ np.bincount(k[i], y[i], k.max() + 1)) / (W @ np.bincount(k[i], minlength=k.max() + 1)))
        nq = [l for l in ls if l not in QL]; dis = {**{f: nq for f in Q4}, "CODING": [l for l in ls if l in QL or l == "crispri"], "REGULATORY": [l for l in ls if l != "crispri"]}; con = {}
        for w in (0, 1):
            v = lambda f, l: D[(f, l)][w]; mean = lambda c: sum(v(*x) for x in c) / len(c); eg = v("EQTL_GTEX", "eqtl_gtex") - mean([("EQTL_GTEX", l) for l in nq]); ec = v("CODING", "coding_own") - mean([("CODING", l) for l in dis["CODING"]])  # noqa: E731
            cg = v("REGULATORY", "eqtl_gtex") - mean([("REGULATORY", l) for l in nq if l != "crispri"]); cc = v("REGULATORY", "coding_own") - mean([("REGULATORY", l) for l in QL])
            con[w] = {"S": (v("EQTL_GTEX", "eqtl_gtex") + v("CODING", "coding_own")) / 2 - mean([(f, l) for f in dis for l in dis[f]]), "excess_EQTL_GTEX": eg, "excess_CODING": ec, "dd_EQTL_GTEX": eg - cg, "dd_CODING": ec - cc}
        c = {n: {"est": float(con[0][n]), "ci95": [float(x) for x in np.quantile(con[1][n], [.025, .975])]} for n in con[0]}; ok = [f for f in ("EQTL_GTEX", "CODING") if all(c[f"{t}_{f}"]["est"] >= 2 and c[f"{t}_{f}"]["ci95"][0] > 0 for t in ("excess", "dd"))]; word = {2: "holds", 1: "holds in part"}.get(len(ok), "does not hold") if c["S"]["ci95"][0] > 0 else "does not hold"; t = m["total"]["contrasts"]
        res[u] = {"word": word, "word_match": word == m["decision"]["word"] and set(ok) == set(m["decision"]["families_that_pass"]), "contrasts": c, "max_abs_diff_contrasts_pp": max(abs(c[n]["est"] - t[n]["est"]) for n in c), "max_abs_diff_cells_pp": max(abs(D[(f, l)][0] - m["total"]["cells"][f"{f}|{l}"]["est"]) for f in REM for l in ls), "max_abs_diff_ci_pp": max(abs(a - b) for n in c for a, b in zip(c[n]["ci95"], t[n]["ci95"]))}
        print(u, json.dumps({a: b for a, b in res[u].items() if a != "contrasts"}), flush=True)
    res["all_match"] = bool(res["rows_identical"] and min(res["picks_identical_pct"].values()) == 100 and all(res[u]["word_match"] and res[u]["max_abs_diff_contrasts_pp"] < 1e-6 and res[u]["max_abs_diff_cells_pp"] < 1e-6 for u in ("UKB", "FinnGen") if u in res) and res["UKB"]["max_abs_diff_ci_pp"] < 1); json.dump(res, open(O / "verify.json", "w"), indent=1); print("picks identical %", res["picks_identical_pct"], "VERIFIED" if res["all_match"] else "VERIFICATION FAILED"); raise SystemExit(0 if res["all_match"] else 1)


if __name__ == "__main__":
    main()
