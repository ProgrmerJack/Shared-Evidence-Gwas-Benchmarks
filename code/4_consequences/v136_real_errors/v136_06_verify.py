"""v136_06 — separate recomputation of Amendment 44. Own code from raw tables: gene positions (GTF), loci and candidates, truth flags, colocalisation (per chromosome, sorted-array joins), calls, cS2G by the parser of v122_03, native xgboost refits of L2G
(BASE, noE, noS; 5 of the 20 seeds; rebuilt feature table fm.parquet, which equals the release on the gate), single picks with ties to the nearest, gene weights, blocks, bootstrap, words. Nothing is imported from v136_*.
NOT recomputed: the GTEx-only L2G arm, FLAMES, tissue table. Writes verify.json; exit 1 on mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v136_real_errors/ (F61, F62); amendments named in its code: Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v113_l2g_drug, v114_l2g_matrix, v117_swap, v122_second_method, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_06/evidence/sourceId=, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12/variant, Data/ot_gold_standards and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v136_real_errors/v136_06_verify.py  (logged runtime 7 min, logs/v136/v136_06_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/30_v136/v136_06_verify.py
End of reproduction notes.
"""
import collections
import glob
import gzip
import json
import multiprocessing as mp
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb

R = Path(__file__).resolve().parents[3]; O = R / "results/v136_real_errors"; sys.path[:0] = [str(R / p) for p in ("code/2_evidence_sharing/v108_v119_l2g_refits", "code/2_evidence_sharing/v122_second_method", "code/1_core/v100_v104_corrected_pipeline")]
import v113_02_verify as Z  # noqa: E402
import v122_03_verify as C2  # noqa: E402
import v100_10_b1_benchmarks as GT  # noqa: E402  (only the path of the GTF file)

CS = sorted(glob.glob(str(Z.OT / "credible_set_25.12/*.parquet"))); BAD = {"SO_0001583", "SO_0001587", "SO_0001578", "SO_0002012", "SO_0001589", "SO_0001821", "SO_0001822", "SO_0001818", "SO_0001574", "SO_0001575"}; KIND = {"gtex": {"eqtl"}, "eother": {"eqtl"}, "eqtl": {"eqtl", "sceqtl"}, "sqtl": {"sqtl", "tuqtl", "scsqtl", "sctuqtl"}}; G = {}; NS = 5


def gtf():
    o = {}
    with gzip.open(GT.GTF, "rt") as fh:
        for l in fh:
            a = l.split("\t", 8)
            if len(a) > 8 and a[2] == "gene" and 'gene_type "protein_coding"' in a[8]:
                i = re.search(r'gene_id "([^".]+)', a[8])[1]; c = a[0][3:]
                if i not in o and (c.isdigit() or c == "X"):
                    s, e = int(a[3]), int(a[4]); o[i] = (c, s, e, s if a[6] == "+" else e)
    return o


def read(types, cols):
    return pd.concat([ds.dataset(f, format="parquet").to_table(columns=cols, filter=pc.field("studyType").isin(types)).to_pandas() for f in CS], ignore_index=True)


def build():
    g = gtf(); st = ds.dataset(sorted(glob.glob(str(Z.OT / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "studyType", "projectId", "geneId"]).to_pandas().drop_duplicates("studyId").set_index("studyId"); P = read(["pqtl"], ["studyLocusId", "studyId", "chromosome", "position", "isTransQtl", "credibleSetlog10BF", "locus"]); P = P[~P.isTransQtl.fillna(False).astype(bool)]; P["t"] = P.studyId.map(st.geneId); P["src"] = P.studyId.map(st.projectId); P = P[[x in g and g[x][0] == str(c) and abs(g[x][3] - p) <= 1e6 and str(c) != "X" for x, c, p in zip(P.t, P.chromosome, P.position)]]; by = collections.defaultdict(list); [by[v[0]].append((v[3], k)) for k, v in g.items()]; [v.sort() for v in by.values()]; C = {}
    for s, c, p in zip(P.studyLocusId, P.chromosome, P.position):
        v = by[str(c)]; i = np.searchsorted([x[0] for x in v], p - 500_000) if False else None; C[s] = [(max(g[k][1] - p, p - g[k][2], 0), abs(t - p), k) for t, k in v if abs(t - p) <= 500_000]
    P = P[[t in {x[2] for x in C[s]} for s, t in zip(P.studyLocusId, P.t)]].reset_index(drop=True); C = {s: sorted(C[s]) for s in P.studyLocusId}; seen = set(pd.read_parquet(R / "results/v125_qtl_new_labels/panel.parquet").query("set == 'protein'").gene); P["seen"] = P.t.isin(seen); return g, st, P, C


def coloc(P, st, g, C):
    """Calls per source: {source: {locus: set of genes}}."""
    v = pd.DataFrame([(s, x["variantId"], x["posteriorProbability"] or 0.0) for s, l in zip(P.studyLocusId, P.locus) for x in l], columns=["s", "v", "p"]); sp = v.groupby("s").p.sum().to_dict(); at = v.groupby("v").indices; va = pa.array(sorted(at)); sv, pv = v.s.to_numpy(), v.p.to_numpy(); cand = {s: {x[2] for x in c} for s, c in C.items()}; out = {k: collections.defaultdict(set) for k in KIND}
    for f in CS:
        t = ds.dataset(f, format="parquet").to_table(columns=["studyId", "chromosome", "position", "locus"], filter=pc.field("studyType").isin(sorted(set().union(*KIND.values())))); ids, chs, ps = t["studyId"].to_pylist(), t["chromosome"].to_pylist(), t["position"].to_pylist()
        col = t["locus"].combine_chunks(); fl = pc.struct_field(pc.list_flatten(col), "variantId"); hit = np.unique(pc.list_parent_indices(col).to_numpy()[pc.is_in(fl, value_set=va).to_numpy(zero_copy_only=False)])  # only sets that share a variant
        for i in hit.tolist():
            l = col[i]; q = st.loc[ids[i]]; ge = q.geneId
            if ge not in g or g[ge][0] != str(chs[i]) or abs(g[ge][3] - ps[i]) > 1e6:
                continue
            l = l.as_py(); S = collections.defaultdict(float); tot = 0.0
            for x in l:
                b = x["posteriorProbability"] or 0.0; tot += b
                for j in at.get(x["variantId"], ()):
                    S[sv[j]] += pv[j] * b
            for s, z in S.items():
                if ge in cand[s] and z > 0 and z / (z + 1e-3 * max(sp[s] * tot - z, 0)) >= .8:
                    for k, ty in KIND.items():
                        if q.studyType in ty and (k not in ("gtex", "eother") or (q.projectId == "GTEx") == (k == "gtex")):
                            out[k][s].add(ge)
    return out


def flags(P, C):
    """Probability of protein-altering variants per (locus, gene); paralogues per gene."""
    v = collections.defaultdict(list); [v[x["variantId"]].append((s, x["posteriorProbability"] or 0.0)) for s, l in zip(P.studyLocusId, P.locus) for x in l]; a = collections.defaultdict(float)
    for f in sorted(glob.glob(str(R / "Data/ot_25_12/variant/*.parquet"))):
        for b in ds.dataset(f, format="parquet").to_batches(columns=["variantId", "transcriptConsequences"], filter=pc.field("variantId").isin(list(v)), batch_size=5000):
            for i, t in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
                for k in {x["targetId"] for x in t or () if BAD & set(x["variantFunctionalConsequenceIds"] or ())}:
                    for s, p in v[i]:
                        a[(s, k)] += p
    par = {}
    for f in sorted(glob.glob(str(R / "Data/ot_25_12/target/*.parquet"))):
        for r in ds.dataset(f, format="parquet").to_table(columns=["id", "homologues"]).to_pylist():
            par[r["id"]] = {h["targetGeneId"] for h in r["homologues"] or () if h["speciesId"] == "9606" and "paralog" in h["homologyType"]}
    return a, par


def job(a):
    arm, j = a; Xt, X, y, ct, ch = G["d"]; keep = [i for i, f in enumerate(Z.FEATS) if not f.startswith({"BASE": ("pQtl",), "noE": ("pQtl", "eQtl"), "noS": ("pQtl", "sQtl")}[arm])]; o = np.empty(len(X), np.float32)
    for c in np.unique(ch):
        o[ch == c] = xgb.train(dict(Z.PAR, seed=601 + j, nthread=1), xgb.DMatrix(Xt[ct != c][:, keep], label=y[ct != c]), Z.NR).predict(xgb.DMatrix(X[ch == c][:, keep]))
    return a, o


def stat(D, gene, block, k, n=4000):
    """Every gene weight 1; blocks and columns (seeds) resampled. Returns estimate and interval in percent."""
    D, ge, bl = D[k], gene[k], block[k]; c = collections.Counter(ge); w = np.array([1 / c[x] for x in ge]); u, i = np.unique(bl, return_inverse=True); r = np.random.default_rng(4242); t = np.zeros((len(u), D.shape[1])); np.add.at(t, i, D * w[:, None]); m = np.bincount(i, w); W = r.multinomial(len(u), np.full(len(u), 1 / len(u)), n); S = r.multinomial(D.shape[1], np.full(D.shape[1], 1 / D.shape[1]), n) / D.shape[1]; b = 100 * ((W @ t) * S).sum(1) / (W @ m); return {"est": 100 * float(t.sum() / D.shape[1] / m.sum()), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])]}


def main():
    g, st, P, C = build(); P = P.sort_values(["chromosome", "position"]).reset_index(drop=True); c_, p_ = P.chromosome.astype(str).to_numpy(), P.position.to_numpy(); P["block"] = np.cumsum(np.r_[True, (c_[1:] != c_[:-1]) | (np.diff(p_) > 1_000_000)]); print("loci", len(P), "new genes", P.t[~P.seen].nunique(), flush=True); N = P[~P.seen].reset_index(drop=True); calls = coloc(N, st, g, C); alt, par = flags(N, C); print("calls", {k: len(v) for k, v in calls.items()}, flush=True); A = json.load(open(O / "analysis.json")); E = json.load(open(O / "corrected.json")); res = {}
    L2 = C2.links(sorted(N.studyLocusId)); cc = pd.DataFrame([(s, x[2]) for s in N.studyLocusId for x in C[s]], columns=["sl", "g"]); rk = {s: {x[2]: i for i, x in enumerate(C[s])} for s in N.studyLocusId}; pk = {}
    for nm, w in (("FULL", C2.S7), ("noG", {**C2.S7, "GTeX_Finemapped": 0})):
        d = C2.picks(L2, w, cc).to_dict(); pk[nm] = {s: min(d.get(s, [C[s][0][2]]), key=lambda x: rk[s][x]) for s in N.studyLocusId}
    F = pd.read_parquet(O / "fm.parquet"); F = F[F.studyLocusId.isin(set(N.studyLocusId))]; F = F[[b in rk[a] for a, b in zip(F.studyLocusId, F.geneId)]].reset_index(drop=True); ch = F.studyLocusId.map(dict(zip(N.studyLocusId, N.chromosome.astype(str)))).to_numpy(str); G["d"] = (Z.TR[Z.FEATS].to_numpy(np.float32), F[Z.FEATS].to_numpy(np.float32), Z.TR.goldStandardSet.to_numpy(), Z.TR.chrom.to_numpy(str), ch); code, u = pd.factorize(F.studyLocusId); rr = np.array([rk[a][b] for a, b in zip(F.studyLocusId, F.geneId)]); lp = {}
    with mp.get_context("fork").Pool(4) as pool:
        for (arm, j), v in pool.imap_unordered(job, [(a, j) for a in ("BASE", "noE", "noS") for j in range(NS)]):
            o = np.lexsort((rr, -v.astype(float), code)); f = o[np.r_[True, code[o][1:] != code[o][:-1]]]; lp[(arm, j)] = dict(zip(u, F.geneId.to_numpy()[f]))
    print("fits done", flush=True); S1, S2, S3 = "PRIMARY: new genes, clean truth (no altering variant in either gene, called gene no paralogue)", "new genes, all signals", "new genes, strongest signal only"; N["p"] = (N.src != "UKB_PPP_EUR").astype(int); best = set(N.sort_values(["p", "credibleSetlog10BF", "studyLocusId"], ascending=[True, False, True]).drop_duplicates("t").studyLocusId)
    cells = {"cS2G, GTEx": ("gtex", [pk["FULL"]], [pk["noG"]]), "L2G, eQTL": ("eqtl", [lp[("BASE", j)] for j in range(NS)], [lp[("noE", j)] for j in range(NS)]), "L2G, sQTL": ("sqtl", [lp[("BASE", j)] for j in range(NS)], [lp[("noS", j)] for j in range(NS)])}; ok = True
    for nm, (s, a, b) in cells.items():
        Q = N[N.studyLocusId.isin(set(calls[s]))].reset_index(drop=True); cl = [calls[s][x] for x in Q.studyLocusId]; one = np.array([len(x) == 1 for x in cl]); cg = [next(iter(x)) if len(x) == 1 else "" for x in cl]; w = one & np.array([x != t for x, t in zip(cg, Q.t)]); clean = np.array([alt[(q, t)] <= .01 and (not c or (alt[(q, c)] <= .01 and c not in par.get(t, ()))) for q, t, c in zip(Q.studyLocusId, Q.t, cg)]); f1 = Q.studyLocusId.isin(best).to_numpy(); D1 = np.stack([[(x[q] == c) * 1.0 - (y[q] == c) for q, c in zip(Q.studyLocusId, cg)] for x, y in zip(a, b)], 1); D2 = np.stack([[(x[q] == t) * 1.0 - (y[q] == t) for q, t in zip(Q.studyLocusId, Q.t)] for x, y in zip(a, b)], 1); ge, bl = Q.t.to_numpy(), Q.block.to_numpy(); r = {}
        for sn, k in ((S1, clean), (S2, np.ones(len(Q), bool)), (S3, f1)):
            m = A["cells"][nm][sn]; o = {"A": (stat(D1, ge, bl, k & w), m["wrong"]["gain on the label built from the call"]), "B": (stat(D2, ge, bl, k & w), m["wrong"]["gain by the true gene"]), "benchmark": (stat(D1, ge, bl, k & one), m["single calls"]["gain reported by the benchmark built from the calls"]), "value": (stat(D2, ge, bl, k), m["all loci with a call"]["gain by the true gene"])}; n = {"any call": int(k.sum()), "single": int((k & one).sum()), "wrong": int((k & w).sum())}; hw = lambda e: max((e["ci95"][1] - e["ci95"][0]) / 2, .1); tol = 1e-9 if nm.startswith("cS2G") else .5  # noqa: E731
            d = {x: {"own": p, "main": q, "est_diff": abs(p["est"] - q["est"]), "ci_diff_in_half_widths": max(abs(i - j) for i, j in zip(p["ci95"], q["ci95"])) / hw(q)} for x, (p, q) in o.items()}; good = n == m["rows"] and all((x["est_diff"] <= tol if tol < 1e-6 else x["est_diff"] <= tol * hw(x["main"])) and x["ci_diff_in_half_widths"] < (.25 if tol < 1e-6 else .6) for x in d.values()); a_, b_ = d["A"]["own"], d["B"]["own"]; wd = ("real errors are rewarded and cost accuracy" if b_["ci95"][1] < 0 else "real errors are rewarded; a cost by the true gene is not shown") if a_["ci95"][0] > 0 else "reward for real errors not shown"; r[sn] = {"rows": [n, m["rows"]], "word": [wd, m["word"]], "checks": d, "match": bool(good and wd == m["word"])}; ok &= r[sn]["match"]; print(nm, "|", sn[:40], "match" if r[sn]["match"] else "MISMATCH", n, m["rows"], wd, {x: (round(v["own"]["est"], 2), round(v["main"]["est"], 2)) for x, v in d.items()}, flush=True)
        al = np.stack([[(x[q] == t) * 1.0 - (y[q] == t) for q, t in zip(N.studyLocusId, N.t)] for x, y in zip(a, b)], 1); o = stat(al, N.t.to_numpy(), N.block.to_numpy(), np.ones(len(N), bool)); m = E["value at all loci"][nm]["all new signals"]; mg = m["gain by the true gene"]; hw_ = (mg["ci95"][1] - mg["ci95"][0]) / 2; lo, hi = o["ci95"]; wd = "harms" if hi < 0 else "helps, at least 2 points" if lo >= 2 else "helps, less than 2 points" if lo > 0 and hi < 2 else "helps" if lo > 0 else "no material gain" if hi < 2 else "undecided"; good = len(N) == m["loci"] and abs(o["est"] - mg["est"]) <= (1e-9 if nm.startswith("cS2G") else .5 * hw_) and wd == m["word"]; r["value at ALL new loci (Note 44a)"] = {"own": o, "main": mg, "word": [wd, m["word"]], "match": bool(good)}; ok &= good; print(nm, "| value at all loci", "match" if good else "MISMATCH", o, mg, wd, flush=True)
        res[nm] = r
    i = [q for q in N.studyLocusId if len(calls["gtex"].get(q, ())) == 1 and len(calls["eother"].get(q, ())) == 1]; t = dict(zip(N.studyLocusId, N.t)); q = N[N.studyLocusId.isin(set(i))].reset_index(drop=True); x = np.array([(next(iter(calls["gtex"][s])), next(iter(calls["eother"][s])), t[s]) for s in q.studyLocusId]); e = stat(((x[:, 0] == x[:, 1]) & (x[:, 0] != x[:, 2]))[:, None].astype(float), q.t.to_numpy(), q.block.to_numpy(), np.ones(len(q), bool)); m = E["shared"]["all new signals (DECIDES)"]; bad = x[:, 0] != x[:, 2]; e2 = stat((x[:, 0] == x[:, 1])[:, None].astype(float), q.t.to_numpy(), q.block.to_numpy(), bad); mm = m["if GTEx is wrong, the others make the same wrong call"]; m0 = m["both name the same WRONG gene, % of loci"]; near = lambda p, z: abs(p["est"] - z["est"]) < 1e-9 and max(abs(i - j) for i, j in zip(p["ci95"], z["ci95"])) < .25 * (z["ci95"][1] - z["ci95"][0]) / 2; good = len(q) == m["loci with one call each"] and near(e, m0) and near(e2, mm); res["repeat rate"] = {"own": e2, "main": mm, "match": bool(good)}; res["shared errors, all new signals"] = {"own": e, "main": m["both name the same WRONG gene, % of loci"], "rows": [len(q), m["loci with one call each"]], "match": bool(good)}; ok &= good; print("shared", "match" if good else "MISMATCH", len(q), e, flush=True)
    res["all_match"] = bool(ok); json.dump(res, open(O / "verify.json", "w"), indent=1, default=float); print("VERIFIED" if ok else "VERIFICATION FAILED"); raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
