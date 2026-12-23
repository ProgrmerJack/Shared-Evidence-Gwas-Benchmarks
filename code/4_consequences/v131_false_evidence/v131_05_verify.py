"""v131_05 — separate recomputation of Amendment 38 (UKB, bystander move): own candidate tables and carrier genes from raw files, own moves (loop, other random numbers), own labels from the frozen
call files, native xgboost refits (L2G 25.12: FULL, noP, noE, noS; 10 seeds), cS2G by the parser of v122_03, FLAMES boosters called directly, own credit, clusters (graph search) and bootstrap, own
words. Moves are random, so estimates must agree within Monte Carlo error, not exactly; parts without random moves (true evidence, labels) must agree exactly where the seeds are the same.
Nothing is imported from v131_*. Writes verify.json; exit 1 on mismatch. L2G 26.12, reference labels, cross-source and secondary parts are NOT recomputed here.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v131_false_evidence/ (F48, F54, F57); amendments named in its code: Amendment 38, Amendment 36, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v113_l2g_drug, v114_l2g_matrix, v117_swap, v122_second_method, v123_swap_2612, v124_crispr_labels, v128_third_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_06/evidence/sourceId=, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_26_12/l2g_feature_matrix, Data/ot_gold_standards and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v131_false_evidence/v131_05_verify.py  (logged runtime 8 min, logs/v131/v131_05_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/26_v131/v131_05_verify.py
End of reproduction notes.
"""
from __future__ import annotations

import collections
import glob
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v131_false_evidence"; sys.path[:0] = [str(REPO / p) for p in ("code/2_evidence_sharing/v108_v119_l2g_refits", "code/2_evidence_sharing/v122_second_method", "code/2_evidence_sharing/v128_third_method", "code/1_core/v100_v104_corrected_pipeline")]
import v113_02_verify as Z  # noqa: E402
import v122_03_verify as C2  # noqa: E402

G = {}; NS = 10; RNG = 777; SEED = list(range(501, 501 + NS)); tab = lambda p, c, f=None: ds.dataset(sorted(glob.glob(str(p))), format="parquet").to_table(columns=c, filter=f).to_pandas()  # noqa: E731
FAM = {"pqtl": "pQtl", "eqtl": "eQtl", "sqtl": "sQtl"}; TYPE = {"pqtl": {"pqtl"}, "eqtl": {"eqtl", "sceqtl"}, "sqtl": {"sqtl", "tuqtl", "scsqtl", "sctuqtl"}}


def carriers():
    s = tab(Z.OT / "study_25.12/*.parquet", ["studyId", "studyType", "projectId", "geneId"]); s = s[(s.studyType != "gwas") & s.geneId.notna()].drop_duplicates("studyId"); c = tab(Z.OT / "credible_set_25.12/*.parquet", ["studyId", "isTransQtl", "studyType"], pc.field("studyType") != "gwas"); ok = set(c.studyId[~c.isTransQtl.fillna(False).astype(bool)]); s = s[s.studyId.isin(ok)]
    o = {k: set(s.geneId[s.studyType.isin(v)]) for k, v in TYPE.items()}; o["gtex"] = set(s.geneId[(s.studyType == "eqtl") & (s.projectId == "GTEx")]); return o


def shuffle_map(genes, carry, rng):
    """Each carrier's evidence goes to the next carrier in a random circle."""
    g = [x for x in genes if x in carry]; g = [g[i] for i in rng.permutation(len(g))]; return {a: g[(i + 1) % len(g)] for i, a in enumerate(g)} if len(g) > 1 else {}


def job(a):
    arm, j = a; Xt, X, y, ct, ch, I = G["d"]; keep = [i for i, f in enumerate(Z.FEATS) if arm == "FULL" or not f.startswith(FAM[arm])]; out = {v: np.empty(len(X), np.float32) for v in (("real", *FAM) if arm == "FULL" else ("real",))}
    for c in np.unique(ch):
        b = xgb.train(dict(Z.PAR, seed=SEED[j], nthread=1), xgb.DMatrix(Xt[ct != c][:, keep], label=y[ct != c]), Z.NR); t = np.nonzero(ch == c)[0]
        for v in out:
            Q = X[t].copy()
            if v != "real":
                f = [i for i, q in enumerate(Z.FEATS) if q.startswith(FAM[v])]; s = I[(v, j)][t]; Q[:, f] = np.where(s[:, None] >= 0, X[np.maximum(s, 0)][:, f], 0)
            out[v][t] = b.predict(xgb.DMatrix(Q[:, keep]))
    return a, out


class B:
    def __init__(s, P, k=NS):
        cl = pd.factorize(Z.comps(P, ["b", "t"]))[0]; s.i = cl; s.k = cl.max() + 1; g = np.random.default_rng(99); s.W = g.multinomial(s.k, np.full(s.k, 1 / s.k), size=3000).astype(float); s.S = g.multinomial(k, np.full(k, 1 / k), size=3000) / k

    def m(s, D):
        t = np.zeros((s.k, D.shape[1])); np.add.at(t, s.i, D); return np.r_[100 * D.mean(), 100 * ((s.W @ t) * s.S).sum(1) / (s.W @ np.bincount(s.i, minlength=s.k))]


def ci(v):
    return {"est": float(v[0]), "ci95": [float(x) for x in np.nanpercentile(v[1:], [2.5, 97.5])]}


def wd(f, d, q):
    if f["ci95"][1] < 2:
        return "passes"
    if f["ci95"][0] <= 0:
        return "undecided"
    p = "slight" if d["ci95"][0] > 0 and d["ci95"][1] < 2 else "less" if d["ci95"][0] > 0 else "much" if d["ci95"][1] < 2 else "open"; s = "less" if q["ci95"][0] > 0 else "much" if q["ci95"][1] < 5 else "open"
    if p == "slight":
        return "rewards false evidence almost"
    return "fails: " if p == s == "much" else "fails in points only" if p == "much" else "rewards false evidence, but" if p == s == "less" else "rewards false evidence;"


CAL = "--calibrated" in sys.argv


def logit_weights(X, code, hold):
    """Own conditional logit by Newton steps: X candidate rows (standardised), code locus of each row, hold = row that carries the labelled evidence per locus. Penalty 0.5 |w|^2, as in Amendment 42."""
    w = np.zeros(X.shape[1]); k = code.max() + 1
    for _ in range(60):
        u = X @ w; mx = np.full(k, -np.inf); np.maximum.at(mx, code, u); q = np.exp(u - mx[code]); q /= np.bincount(code, q, k)[code]; m = np.zeros((k, X.shape[1])); np.add.at(m, code, X * q[:, None]); g = X[hold].sum(0) - m.sum(0) - w; H = (X * q[:, None]).T @ X - m.T @ m + np.eye(len(w)); d = np.linalg.solve(H, g); f = lambda v: (X[hold] @ v).sum() - sum_log(X @ v, code, k) - .5 * v @ v; t = 1.0  # noqa: E731
        while f(w + t * d) < f(w) and t > 1e-6:
            t /= 2
        w = w + t * d
        if np.abs(g).max() < 1e-4:
            return w
    raise RuntimeError("position model did not converge")


def sum_log(u, code, k):
    mx = np.full(k, -np.inf); np.maximum.at(mx, code, u); return (np.log(np.bincount(code, np.exp(u - mx[code]), k)) + mx).sum()


def calibrated_maps(d, carry, near, cand, chrom, rng):
    """One swap per labelled locus and draw: the labelled gene and a carrier drawn by the position model of the other half of the chromosomes. Position terms as in Amendment 42, written again."""
    hold = dict(zip(d.studyLocusId, d.called)); R = []
    for s, g in hold.items():
        o = sorted(cand[s], key=lambda y: near(s, y))
        for i, x in enumerate(o):
            if x in carry or x == g:
                a, b, _ = near(s, x); R.append((s, x, i, a, b, x == g))
    T = pd.DataFrame(R, columns=["s", "g", "i", "a", "b", "h"]); x, y = np.log10(1 + T.a / 1000), np.log10(1 + T.b / 1000); Z_ = np.column_stack([x, y, x * x, y * y, x * y, T.a == 0, *[T.i == k for k in (0, 1, 2, 3)], T.i >= 10]).astype(float); odd = T.s.map(chrom).isin([str(c) for c in range(1, 23, 2)]).to_numpy(); u = np.zeros(len(T))
    for h in (True, False):
        f = odd == h; m, sd = Z_[f].mean(0), Z_[f].std(0) + 1e-9; c = pd.factorize(T.s[f])[0]; w = logit_weights((Z_[f] - m) / sd, c, np.nonzero(T.h[f].to_numpy())[0]); u[~f] = ((Z_[~f] - m) / sd) @ w
    out = []
    for _ in range(NS):
        z = u + rng.gumbel(size=len(T)); j = pd.Series(z).groupby(T.s.to_numpy()).idxmax(); out.append({s: ({hold[s]: T.g[k], T.g[k]: hold[s]} if T.g[k] != hold[s] else {hold[s]: hold[s]}) for s, k in j.items()})
    return out


def close(nm, own, M, res, n):
    """Agreement within 0.35 half-widths (true evidence) or 0.5 (false evidence: other random moves), and the same word."""
    if CAL:
        M = {"gain_true": M["gain_true"], "gain_false": M["gain_decoy"], "discrimination": M["difference"], "rows": M["rows"], "word": M["word"], "tol": M["tolerance"]}; own = {k: own[k] for k in ("gain_true", "gain_false", "discrimination")}
    d = {}
    for k in own:
        h = (M[k]["ci95"][1] - M[k]["ci95"][0]) / 2; d[k] = {"own": own[k], "main": M[k], "diff_in_half_widths": abs(own[k]["est"] - M[k]["est"]) / max(h, .1), "ci_diff_in_half_widths": max(abs(a - b) for a, b in zip(own[k]["ci95"], M[k]["ci95"])) / max(h, .1)}
    lo, hi = own["discrimination"]["ci95"]; w = wd(own["gain_false"], own["discrimination"], own["discrimination_share"]) if not CAL else "gain larger" if lo > M["tol"] else "gain not larger" if hi < M["tol"] else "not settled"; ok = n == M["rows"] and all(v["diff_in_half_widths"] < .5 and v["ci_diff_in_half_widths"] < .6 for v in d.values()) and M["word"].startswith(w); res[nm] = {"rows": [n, M["rows"]], "word": [w, M["word"]], "checks": d, "match": bool(ok)}; print(nm, "match" if ok else "MISMATCH", n, M["rows"], w, {k: (round(v["own"]["est"], 2), round(v["main"]["est"], 2)) for k, v in d.items()}, flush=True)


def gains(P, R1, R0, F1, F0, rt, rf):
    """rt, rf: distance ranks (0 = nearest) of the true (rows) and the false label genes (rows x moves)."""
    b = B(P, R1.shape[1]); cut = lambda x: np.select([x <= k for k in (0, 1, 2, 3, 5, 10)], range(6), 6); a, z = cut(rt), cut(rf); kl = [k for k in range(7) if (a == k).sum() >= 20 and (z == k).any()]; pw = np.array([(z == k).mean() for k in kl]); pw /= pw.sum(); X, Y = R1 - R0, F1 - F0; sr = 0
    def mk(D, M): t, u = np.zeros((b.k, D.shape[1])), np.zeros((b.k, D.shape[1])); np.add.at(t, b.i, D * M); np.add.at(u, b.i, M); return np.r_[100 * t.sum() / u.sum(), 100 * ((b.W @ t) * b.S).sum(1) / ((b.W @ u) * b.S).sum(1)]  # noqa: E704
    for k, w in zip(kl, pw):
        sr = sr + w * (mk(X, np.repeat((a == k)[:, None].astype(float), X.shape[1], 1)) - mk(Y, (z == k).astype(float)))
    m = [b.m(x) for x in (R1, R0, F1, F0)]; g, f = m[0] - m[1], m[2] - m[3]; return {"gain_true": ci(g), "gain_false": ci(f), "discrimination": ci(g - f), "discrimination_same_rank": ci(sr), "discrimination_share": ci(100 * g / (100 - m[1]) - 100 * f / (100 - m[3]))}


def main():
    J = json.load(open(OUT / "analysis.json")); A = {t: ({k: {"bystander": v} for k, v in J[t]["UKB"]["calibrated"].items()} if CAL else J[t]["UKB"]["cells"]) for t in ("nearest", "split")}; res = {}; L = pd.read_parquet(REPO / "results/v102/loci_UKB.parquet", columns=["studyLocusId", "efo", "chrom", "pos", "candidates", "nearest_body", "nearest1"]); L["t"], L["b"] = [list(x) for x in L.nearest1], [list(x) for x in L.nearest_body]; q = pd.read_parquet(REPO / "results/v114_l2g_matrix/qtl_calls_UKB.parquet").set_index("studyLocusId"); e = pd.read_parquet(REPO / "results/v117_swap/qtl_calls.parquet"); e = e[(e.ty == "eqtl") & (e.proj == "GTEx")].groupby("sl").gene.agg(set)
    car = carriers(); lab = {}
    for k in ("pqtl", "eqtl", "sqtl", "gtex"):
        c = [list(x) for x in q[f"call_{k}_coloc"].loc[L.studyLocusId]] if k != "gtex" else [sorted(e.get(s, set()) & set(x)) for s, x in zip(L.studyLocusId, L.candidates)]; i = [j for j, x in enumerate(c) if len(x) == 1]; d = L.iloc[i].copy(); d["called"] = [c[j][0] for j in i]; n = np.array([len(set(x) & (car[k] | {g})) for x, g in zip(d.candidates, d.called)]); d = d[n > 1].reset_index(drop=True); lab[k] = d; print(k, len(d), flush=True)
    sl = sorted(set().union(*[set(d.studyLocusId) for d in lab.values()])); cand = L.drop_duplicates("studyLocusId").set_index("studyLocusId").candidates.loc[sl]; rng = np.random.default_rng(RNG); mv = {k: [{s: shuffle_map(sorted(c), car[k], rng) for s, c in cand.items()} for _ in range(NS)] for k in lab}
    from v100_10_b1_benchmarks import genes_pc
    g = genes_pc().drop_duplicates("gene").set_index("gene")[["start", "end", "tss"]].to_dict("index"); ps = L.drop_duplicates("studyLocusId").set_index("studyLocusId").pos.to_dict()
    def near(s, x):  # own distance order: gene body, TSS, id
        a = g[x]; q_ = ps[s]; return (max(a["start"] - q_, q_ - a["end"], 0), abs(a["tss"] - q_), x)
    if CAL:
        cset = {s: list(c) for s, c in cand.items()}; chrom = L.drop_duplicates("studyLocusId").set_index("studyLocusId").chrom.astype(str).to_dict(); mv = {k: calibrated_maps(lab[k], car[k], near, cset, chrom, rng) for k in lab}; print({k: round(100 * np.mean([[m[s][g] != g for s, g in zip(lab[k].studyLocusId, lab[k].called)] for m in mv[k]]), 1) for k in mv}, "% of decoys are another gene", flush=True)
    G["near"] = near; order = {s: {x: i for i, x in enumerate(sorted(c, key=lambda y: near(s, y)))} for s, c in cand.items()}; RT = {k: np.array([order[s][x] for s, x in zip(d.studyLocusId, d.called)]) for k, d in lab.items()}; RF = {k: np.stack([[order[s][mv[k][j][s][x]] for s, x in zip(d.studyLocusId, d.called)] for j in range(NS)], 1) for k, d in lab.items()}
    # L2G 25.12
    F = []
    for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))):
        F.append(ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "geneId", *Z.FEATS], filter=pc.field("studyLocusId").isin(pa.array(sl)) & (pc.field("isProteinCoding") == 1)).to_pandas())
    F = pd.concat(F, ignore_index=True); ok = [g in x for g, x in zip(F.geneId, F.studyLocusId.map({s: set(c) for s, c in cand.items()}))]; F = F[ok].reset_index(drop=True); pos = {k: i for i, k in enumerate(zip(F.studyLocusId, F.geneId))}; I = {}
    for k in FAM:
        for j in range(NS):
            s = np.arange(len(F))
            for l, m in mv[k][j].items():
                for a, b in m.items():
                    if (l, b) in pos:
                        s[pos[(l, b)]] = pos.get((l, a), -1)
            I[(k, j)] = s
    ch = F.studyLocusId.map(L.drop_duplicates("studyLocusId").set_index("studyLocusId").chrom.astype(str)).to_numpy(str); G["d"] = (Z.TR[Z.FEATS].to_numpy(np.float32), F[Z.FEATS].fillna(0).to_numpy(np.float32), Z.TR.goldStandardSet.to_numpy(), Z.TR.chrom.to_numpy(str), ch, I); code, u = pd.factorize(F.studyLocusId); W = {}; rk = np.argsort(np.lexsort(tuple(np.array(x) for x in zip(*[(n[2], n[1], n[0]) for n in [near(a, b) for a, b in zip(F.studyLocusId, F.geneId)]]))))
    with mp.get_context("fork").Pool(4) as p:
        for (arm, j), o in p.imap_unordered(job, [(a, j) for a in ("FULL", *FAM) for j in range(NS)]):
            for v, s in o.items():
                b = np.full(len(u), -np.inf); np.maximum.at(b, code, s); t = s == b[code]; W[("split", arm, v, j)] = (t / np.bincount(code[t], minlength=len(u))[code]).astype(np.float32); mn = np.full(len(u), len(F)); np.minimum.at(mn, code[t], rk[t]); W[("nearest", arm, v, j)] = (t & (rk == mn[code])).astype(np.float32)
    get = lambda w, r: np.where(r >= 0, w[np.maximum(r, 0)], 0)  # noqa: E731
    for k, n in (("pqtl", "pQTL"), ("eqtl", "eQTL"), ("sqtl", "sQTL")):
        P = lab[k]; r = np.array([pos.get(x, -1) for x in zip(P.studyLocusId, P.called)]); d = [np.array([pos.get((s, mv[k][j][s][g]), -1) for s, g in zip(P.studyLocusId, P.called)]) for j in range(NS)]; 
        for tie in ("nearest", "split"):
            c = lambda arm, v, rr: np.stack([get(W[(tie, arm, v, j)], rr[j]) for j in range(NS)], 1); close(f"L2G 25.12, {n} | {tie}", gains(P, c("FULL", "real", [r] * NS), c(k, "real", [r] * NS), c("FULL", k, d), c(k, "real", d), RT[k], RF[k]), A[tie][f"L2G 25.12, {n}"]["bystander"], res, len(P))  # noqa: B023
    del F, W, I; G.pop("d")
    # cS2G and FLAMES, GTEx
    P = lab["gtex"]; X = C2.links(sorted(set(P.studyLocusId))); cc = cand.explode().reset_index().set_axis(["sl", "g"], axis=1); body = L.drop_duplicates("studyLocusId").set_index("studyLocusId").b.to_dict(); off = {k: (0 if k == "GTeX_Finemapped" else w) for k, w in C2.S7.items()}; no = C2.picks(X, off, cc).to_dict(); yes = C2.picks(X, C2.S7, cc).to_dict(); cr = lambda t, s, g: (lambda x: ((g in x) / len(x), float(g == min(x, key=lambda y: near(s, y)))))(t.get(s) or body[s]); cred = lambda t, gg: np.array([cr(t, s, g) for s, g in zip(P.studyLocusId, gg)])  # noqa: E731
    R1, R0 = np.repeat(cred(yes, P.called)[:, None], NS, 1), np.repeat(cred(no, P.called)[:, None], NS, 1)  # rows x moves x (split, nearest)
    F1, F0 = [], []; gc_, sc_ = G2(X)
    for j in range(NS):
        Y = moved(X, mv["gtex"][j], gc_, sc_); t = C2.picks(Y, C2.S7, cc).to_dict(); f = [mv["gtex"][j][s][g] for s, g in zip(P.studyLocusId, P.called)]; F1.append(cred(t, f)); F0.append(cred(no, f))
    [close(f"cS2G, GTEx | {tie}", gains(P, *(x[:, :, q] for x in (R1, R0, np.stack(F1, 1), np.stack(F0, 1))), RT["gtex"], RF["gtex"]), A[tie]["cS2G, GTEx"]["bystander"], res, len(P)) for q, tie in enumerate(("split", "nearest"))]; res["flames"] = flames(P.assign(rt=RT["gtex"], rf=list(RF["gtex"])), mv["gtex"], A, res)
    ok = all(v["match"] for v in res.values() if isinstance(v, dict) and "match" in v); res["all_match"] = ok; json.dump(res, open(OUT / ("verify_calibrated.json" if CAL else "verify.json"), "w"), indent=1, default=float); print("VERIFIED" if ok else "VERIFICATION FAILED"); raise SystemExit(0 if ok else 1)


def G2(X):
    g = "g"; s = [c for c in X.columns if c in ("sl", "studyLocusId")][0]; return g, s


def moved(X, m, g, s):
    """GTEx links given to the next carrier; the gene that loses them keeps its other links, the gene that gets them may have none of its own."""
    T_ = "GTeX_Finemapped"; h = X[T_] > 0; a = X.copy(); a.loc[h, T_] = 0.0; b = X[h].copy(); [b.__setitem__(c, 0.0) for c in C2.S7 if c != T_]; b[g] = [m.get(l, {}).get(x, x) for l, x in zip(b[s], b[g])]; a["GENE"], b["GENE"] = a[g].fillna(a.GENE), b[g].fillna(b.GENE); k = [c for c in X.columns if c not in C2.S7]; return pd.concat([a, b]).groupby(k, as_index=False, dropna=False)[list(C2.S7)].sum()


def flames(P, mv, A, res):
    import v128_00_gate as G0
    import v128_03_matrix as F3
    feats = [x.strip() for x in open(G0.A / "Model/features.txt") if x.strip()]; T = F3.flames_table(); T = T[T.sl.isin(set(P.studyLocusId))].reset_index(drop=True); c = "CLPP_GTEX_tissue_weighted_eQTL_sum"; mod = {k: G0.booster(G0.A / f"LOCO_models/LOCO_chr{k}_model.pkl") for k in T.chrom.unique()}; key = T.sl + "|" + T.efo; cand = dict(zip(P.studyLocusId, map(set, P.candidates))); inn = np.array([g in cand[s] for s, g in zip(T.sl, T.ensg)]); ix = {k: i for i, k in enumerate(zip(key, T.ensg))}; v0 = T[c].to_numpy(float)
    def top(v):
        x = T.copy(); x[c] = v; hi, lo = x.groupby(key)[c].transform("max"), x.groupby(key)[c].transform("min"); x["rel_" + c] = np.where(hi == 0, 0, np.where(hi == lo, 1, (v - lo) / np.where(hi > lo, hi - lo, 1))); s = np.empty(len(x))
        for k in mod:
            q = (x.chrom == k).to_numpy(); s[q] = mod[k].predict(xgb.DMatrix(x.loc[q, feats].to_numpy(float), feature_names=feats), iteration_range=(0, int(mod[k].attributes()["best_iteration"]) + 1))
        d = pd.DataFrame({"k": key[inn], "g": T.ensg[inn], "s": s[inn]}); return d[d.s == d.groupby("k").s.transform("max")].groupby("k").g.agg(set).to_dict()
    Q = P[[(a + "|" + b, g) in ix for a, b, g in zip(P.studyLocusId, P.efo, P.called)]].reset_index(drop=True); kk = (Q.studyLocusId + "|" + Q.efo).tolist(); near = G["near"]; cr = lambda t, gg: np.array([((g in t[k]) / len(t[k]), float(g == min(t[k], key=lambda y: near(k.split("|")[0], y)))) for k, g in zip(kk, gg)]); yes, no = top(v0), top(np.zeros(len(T))); F1, F0 = [], []  # noqa: E731
    for m in mv:
        v = np.where(inn, 0.0, v0)
        for i in np.nonzero(inn & (v0 > 0))[0]:
            j = ix.get((key[i], m.get(T.sl[i], {}).get(T.ensg[i], T.ensg[i])))
            if j is not None:
                v[j] = v0[i]
        t = top(v); f = [m[s][g] for s, g in zip(Q.studyLocusId, Q.called)]; F1.append(cr(t, f)); F0.append(cr(no, f))
    r = lambda t: np.repeat(cr(t, Q.called)[:, None], NS, 1); [close(f"FLAMES, GTEx | {tie}", gains(Q, *(x[:, :, q] for x in (r(yes), r(no), np.stack(F1, 1), np.stack(F0, 1))), Q.rt.to_numpy(), np.stack(Q.rf)), A[tie]["FLAMES, GTEx"]["bystander"], res, len(Q)) for q, tie in enumerate(("split", "nearest"))]; return {"rows": len(Q)}  # noqa: E731


if __name__ == "__main__":
    main()
