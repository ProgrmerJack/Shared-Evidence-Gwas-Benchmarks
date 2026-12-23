"""v133_02 — independent recomputation of Amendment 40, stage 1. Uses the move maps of Amendment 38 (v131_lib, themselves checked: every map must be a permutation inside its locus that leaves no taking-part gene in place)
and nothing of v133_01. Own scoring: FLAMES with the authors' own locus-relative function and boosters read again (4 moves per set), L2G by native xgboost (3 seeds), cS2G with plain dictionaries (2 moves per set); each pick
compared with the stored one. Then all gains from the stored picks with own clusters and bootstrap. Writes results/v133_flames_mechanism/verify.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v133_flames_mechanism/ (F52); amendments named in its code: Amendment 40, Amendment 38.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v113_l2g_drug, v114_l2g_matrix, v122_second_method, v128_third_method, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_06/evidence/sourceId=, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards, Data/ot_gold_standards/gwas_gold_standards.191108.jsonl and 2 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v133_flames_mechanism/v133_02_verify.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v133/v133_02_verify.py
End of reproduction notes.
"""
import importlib.util
import json
import pickletools
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

warnings.filterwarnings("ignore"); R = Path(__file__).resolve().parents[3]; O = R / "results/v133_flames_mechanism"; sys.path[:0] = [str(R / p) for p in ("code/4_consequences/v131_false_evidence", "code/2_evidence_sharing/v108_v119_l2g_refits", "code/1_core/v105_v117_frozen_label_tests", "code/1_core/v100_v104_corrected_pipeline")]
from v131_lib import Mover  # noqa: E402
F = R / "Data/flames"; P_ = F / "FLAMES_paper_analyses-main"; sys.modules.setdefault("Query_api", type(sys)("Query_api")); sp = importlib.util.spec_from_file_location("fa", F / "annotate.py"); fa = importlib.util.module_from_spec(sp); sp.loader.exec_module(fa); FE = (P_ / "Model/features.txt").read_text().split()
Z = np.load(O / "stage1_picks_tiebroken.npz"); M = json.load(open(O / "stage1.json")); V = Mover(); G = "CLPP_GTEX_tissue_weighted_eQTL_sum"; FQ = {"GTEX": [G], "BLOCK": [G, "mean_CLPP_eQTL_eQTLCatalog_max", "max_CLPP_rQTL_eQTLCatalog_max", "CLPP_eQTLgen_sum"]}; KD = {"GTEX": "gtex", "BLOCK": "any"}; res = {"picks": {}}


def choose(group, score, rank):
    d = pd.DataFrame({"g": group, "s": score, "r": rank, "i": np.arange(len(score))}); d = d[np.isfinite(d.s)]; return set(d.sort_values(["g", "s", "r"], ascending=[True, False, True]).drop_duplicates("g").i)


# --- maps
bad = 0
for k in ("gtex", "any"):
    for j in range(20):
        d = V.dest("bystander", k, j); part = V.elig[k]; alone = np.bincount(V.code[part], minlength=len(V.sl))[V.code] < 2; bad += int((np.sort(d) != np.arange(V.n)).any() or (V.code[d] != V.code).any() or (d[part & ~alone] == np.arange(V.n)[part & ~alone]).any())
res["maps_wrong"] = bad
# --- FLAMES
A = pd.read_parquet(R / "results/v128_third_method/genes.parquet"); cf = json.load(open(R / "results/v128_third_method/inputs.json"))["cadd_fit"]; A["CADD_sum"] = [np.exp(cf[1]) * v ** cf[0] if v > .02 and g > 0 else 0.0 for v, g in zip(A.VEP_sum, A.pip_in_gene)]; A = A[A.sl.isin(set(V.sl))].reset_index(drop=True); A["k"] = A.sl + "|" + A.efo; row = V.row(A.sl, A.ensg); raw = [f for f in FE if not f.startswith("rel_")] + ["weighted_TSS_distance"]
B = {}
for c in range(1, 23):
    b = xgb.Booster(); b.__setstate__({"handle": bytearray(max((a for o, a, _ in pickletools.genops((P_ / f"LOCO_models/LOCO_chr{c}_model.pkl").read_bytes()) if isinstance(a, (bytes, bytearray))), key=len))}); B[c] = b
static = pd.concat([fa.create_relative_annotation(g[["k", *raw]].copy()) for _, g in A.groupby("k", sort=False)]).loc[A.index]; rk = np.where(row >= 0, V.rank[np.maximum(row, 0)], 10**9); cidx = {c: np.nonzero(A.chrom.astype(int).to_numpy() == c)[0] for c in range(1, 23)}


def flames(new):
    X = static[FE].astype(float).copy()
    for c, v in new.items():
        d = pd.DataFrame({"k": A.k, c: v}); g = d.groupby("k")[c]; hi, lo = g.transform("max"), g.transform("min"); X[c] = v; X["rel_" + c] = [0.0 if h == 0 else 1.0 if h == l else (x - l) / (h - l) for x, h, l in zip(v, hi, lo)]
    s = np.full(len(A), -np.inf)
    for c, i in cidx.items():
        if len(i):
            s[i] = B[c].predict(xgb.DMatrix(X.iloc[i].to_numpy(), feature_names=FE), iteration_range=(0, int(B[c].attr("best_iteration")) + 1))
    s[row < 0] = -np.inf; return choose(A.k.to_numpy(), s, rk)


pos = {(k, r): i for i, (k, r) in enumerate(zip(A.k, row)) if r >= 0}; same = lambda key, p: set(np.nonzero(Z[key] > 0)[0]) == p  # noqa: E731
res["picks"]["FLAMES real"] = same("FLAMES|real", flames({}))
for e, cols in FQ.items():
    res["picks"][f"FLAMES {e} none"] = same(f"FLAMES|{e}|none", flames({c: np.zeros(len(A)) for c in cols}))
    for j in (0, 7, 13, 19):
        d = V.dest("bystander", KD[e], j); new = {}
        for c in cols:
            v = np.where(row >= 0, 0.0, A[c].to_numpy(float))
            for i, (k, r, x) in enumerate(zip(A.k, row, A[c])):
                if r >= 0 and x != 0 and (k, d[r]) in pos:
                    v[pos[(k, d[r])]] = x
            new[c] = v
        res["picks"][f"FLAMES {e} move {j}"] = same(f"FLAMES|{e}|bystander|{j}", flames(new))
print("FLAMES", {k: v for k, v in res["picks"].items()}, flush=True)
# --- cS2G
L = pd.read_parquet(R / "results/v122_second_method/links.parquet"); L = L[L.studyLocusId.isin(set(A.sl))]; W = {"Exon": 100, "Promoter": 100, "GTeX_Finemapped": 7.5, "eQTLGen_Finemapped": 25, "EpiMap": 1.9, "ABC": 1, "Cicero": 1}; own = V.row(L.studyLocusId, L.gene.fillna("")); body = {s: None for s in V.sl}; first = np.nonzero(V.rank == 0)[0]


def cs2g(cols, d):
    tot, lk = defaultdict(float), defaultdict(float); pip = {}
    for n, (s, vid, snp, p, r, *x) in enumerate(zip(L.studyLocusId, L.vid, L.snp, L.pip, own, *[L[c] for c in W])):
        o = sum(W[c] * v for c, v in zip(W, x) if c not in cols); q = sum(W[c] * v for c, v in zip(W, x) if c in cols); key = (vid, snp); me = r if r >= 0 else -2 - n; to = me if d is None or d is False or r < 0 else d[r]
        if o > 0:
            lk[(key, me)] += o; tot[key] += o; pip[key] = p
        if q > 0 and to is not None and d is not False:
            lk[(key, to)] += q; tot[key] += q; pip[key] = p
    z = np.zeros(V.n)
    for (key, g), v in lk.items():
        if g >= 0:
            z[g] += pip[key] * np.round(v / max(tot[key], 1.0), 3)
    z[z <= 1e-12] = -np.inf; mx = pd.Series(z).groupby(V.code).transform("max").to_numpy(); z = np.where(np.isfinite(z) & (z >= mx - 1e-12 * np.abs(np.where(np.isfinite(mx), mx, 0))), 1.0, -np.inf); p = choose(V.code, z, V.rank); seen = set(V.code[list(p)]); return p | {int(i) for i in first if V.code[i] not in seen}


for e, cols in (("GTEX", ["GTeX_Finemapped"]), ("BLOCK", ["GTeX_Finemapped", "eQTLGen_Finemapped"])):
    res["picks"][f"cS2G {e} none"] = same(f"cS2G|{e}|none", cs2g(cols, False))
    for j in (0, 11):
        res["picks"][f"cS2G {e} move {j}"] = same(f"cS2G|{e}|bystander|{j}", cs2g(cols, V.dest("bystander", KD[e], j)))
res["picks"]["cS2G real"] = same("cS2G|real", cs2g(["GTeX_Finemapped"], None)); print("cS2G", {k: v for k, v in res["picks"].items() if "cS2G" in k}, flush=True)
# --- L2G
import v113_02_verify as Q  # noqa: E402  (independent 25.12 training table, native parameters, feature matrix reader)
import pyarrow.compute as pc  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402
fm = pd.concat([ds.dataset(f).to_table(columns=["studyLocusId", "geneId", *Q.FEATS], filter=pc.field("studyLocusId").isin(sorted(set(A.sl))) & (pc.field("isProteinCoding") == 1)).to_pandas() for f in sorted((R / "Data/ot_25_12/l2g_feature_matrix").glob("*.parquet"))]); r = V.row(fm.studyLocusId, fm.geneId); fm = fm[r >= 0]; r = r[r >= 0]; X = np.zeros((V.n, len(Q.FEATS)), np.float32); X[r] = fm[Q.FEATS].fillna(0).to_numpy(np.float32); here = np.zeros(V.n, bool); here[r] = True
lab = pd.read_parquet(R / "results/v131_false_evidence/labels.parquet"); cmap = dict(zip(A.sl, A.chrom.astype(str))); ch = np.array([cmap.get(s, "") for s in V.sl])[V.code]; es = np.array([("eQtl" in f) or ("sQtl" in f) for f in Q.FEATS]); y = Q.TR.goldStandardSet.to_numpy(); Xt = Q.TR[Q.FEATS].to_numpy(np.float32); ct = Q.TR.chrom.to_numpy(str)
for j in (0, 9, 19):
    s = {a: np.full(V.n, -np.inf) for a in ("real", "none", "bystander")}; d = V.dest("bystander", "any", j); Y = X.copy(); Y[np.ix_(d, es)] = X[:, es]
    for c in np.unique(ch[here]):
        t = here & (ch == c); p = dict(Q.PAR, seed=601 + j, nthread=8); a = xgb.train(p, xgb.DMatrix(Xt[ct != c], label=y[ct != c]), Q.NR); b = xgb.train(p, xgb.DMatrix(Xt[ct != c][:, ~es], label=y[ct != c]), Q.NR); s["real"][t] = a.predict(xgb.DMatrix(X[t])); s["bystander"][t] = a.predict(xgb.DMatrix(Y[t])); s["none"][t] = b.predict(xgb.DMatrix(X[t][:, ~es]))
    for a in s:
        res["picks"][f"L2G {a} seed {601 + j}"] = same(f"L2G|{a}|{j}", choose(V.code, s[a], V.rank))
print("L2G", {k: v for k, v in res["picks"].items() if "L2G" in k}, flush=True)
# --- gains
lab["k"] = lab.studyLocusId + "|" + lab.efo; keys = set(A.k); worst = wci = 0.0; own_ = {}
for e, ls in (("GTEX", ["gtex"]), ("BLOCK", ["eqtl", "sqtl"])):
    p = lab[lab.label.isin(ls) & lab.k.isin(keys)].reset_index(drop=True); t = V.row(p.studyLocusId, p.called); D = np.stack([V.dest("bystander", KD[e], j)[t] for j in range(20)], 1); ok = (t >= 0) & (D != t[:, None]).all(1) & np.array([(k, a) in pos for k, a in zip(p.k, t)]); p, t, D = p[ok].reset_index(drop=True), t[ok], D[ok]
    g = [{c, *a, *b} for c, a, b in zip(p.called, p.tss, p.body)]; al = {x: i for i, x in enumerate(sorted(set().union(*g)))}; rr, cc = zip(*[(i, len(g) + al[x]) for i, s in enumerate(g) for x in s]); k = pd.factorize(connected_components(coo_matrix((np.ones(len(rr)), (rr, cc)), shape=(len(g) + len(al),) * 2), directed=False)[1][:len(g)])[0]; n = k.max() + 1; q = np.random.default_rng(161803); U = q.multinomial(n, np.full(n, 1 / n), 4000).astype(float); S = q.multinomial(20, np.full(20, .05), 4000) / 20; own_[e] = {}
    for m in (("FLAMES", "cS2G") if e == "GTEX" else ("FLAMES", "L2G", "cS2G")):
        def cr(ev, rows):
            o = np.zeros((len(p), 20))
            for j in range(20):
                w = Z[f"L2G|{ev}|{j}" if m == "L2G" else f"{m}|real" if ev == "real" else f"{m}|{e}|{ev}" + ("" if ev == "none" else f"|{j}")]; x = rows[:, j] if rows.ndim == 2 else rows; o[:, j] = [w[pos[(a, b)]] if (a, b) in pos else 0 for a, b in zip(p.k, x)] if m == "FLAMES" else w[x]
            return o
        for nm, y_ in (("gain_true", cr("real", t) - cr("none", t)), ("gain_false", cr("bystander", D) - cr("none", D))):
            v = 0
            for l in ls:
                i = (p.label == l).to_numpy(); T = np.zeros((n, 20)); np.add.at(T, k[i], y_[i]); v = v + np.r_[100 * y_[i].mean(), 100 * ((U @ T) * S).sum(1) / (U @ np.bincount(k[i], minlength=n))] / len(ls)
            own_[e].setdefault(m, {})[nm] = v; c = M["bystander"][e][m][nm]; ci = np.quantile(v[1:], [.025, .975]); worst = max(worst, abs(v[0] - c["est"])); wci = max(wci, *np.abs(ci - c["ci95"]))
b, g = own_["BLOCK"], own_["GTEX"]; up = lambda v: np.quantile(v[1:], .975); lo = lambda v: np.quantile(v[1:], .025); mat = lambda v: v[0] >= 2 and lo(v) > 0; f3 = [g["FLAMES"]["gain_false"], b["FLAMES"]["gain_false"], b["FLAMES"]["gain_true"]]  # noqa: E731
word = "immune" if all(up(v) < 2 for v in f3) else "undecided" if not any(map(mat, f3)) else "not immune (substitutes)" if (mat(f3[1]) or mat(f3[2])) and not mat(f3[0]) and not mat(g["FLAMES"]["gain_true"]) else "partly resistant" if lo(b["L2G"]["gain_false"] - b["FLAMES"]["gain_false"]) > 0 else "not immune"
res.update(max_abs_diff_gain_pp=float(worst), max_abs_diff_ci_pp=float(wci), word=word, word_match=word == M["verdict"]); res["all_match"] = bool(bad == 0 and all(res["picks"].values()) and worst < 1e-3 and wci < .5 and res["word_match"]); json.dump(res, open(O / "verify.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "picks"}), "picks compared", len(res["picks"]), "equal", sum(res["picks"].values())); raise SystemExit(0 if res["all_match"] else 1)
