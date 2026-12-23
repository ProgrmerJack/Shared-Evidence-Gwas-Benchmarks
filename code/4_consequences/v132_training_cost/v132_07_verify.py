"""v132_07 — separate recomputation of Amendment 39, written before its outcomes were read. Shares with the tests only rows.parquet, links.parquet and the list of weight vectors (read from v127); own features from the released files, own distances, clusters, draws, moves, credit and bootstrap.
 train     xgb: cost, cost without QTL features, same loci, matched, FALSEb, reward of true and false evidence (XGBClassifier interface, other seeds)
 cs2g      choosing on true and false (bystander) evidence among every 4th weight vector      l2g   the same for L2G among the 66 published-regularisation blends and 10 joint models
Writes results/v132_training_cost/verify_<part>.json

Reproduction (see reproduce/manifest.yaml):
  Result: results/v132_training_cost/ (F59, F60); amendments named in its code: Amendment 39, Amendment 38, Amendment 34, Amendment 41.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v127_selection_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12/config.json, Data/ot_l2g_model_25_12/train.parquet.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v132_training_cost/v132_07_verify.py train  (log logs/v132_07_train.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v132/v132_07_verify.py
End of reproduction notes.
"""
import glob
import itertools
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v132_training_cost"; TEACH = {"BURDEN": ("CRISPRI", "METAB"), "CRISPRI": ("BURDEN", "METAB"), "METAB": ("BURDEN", "CRISPRI")}; UKB, OTH = ("EQTL", "SQTL", "PQTL"), {"l2g": ("XE", "XS", "XP"), "cs2g": ("XG",)}; NGENE, G = 240, {}


def genes():
    sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline")); from v100_10_b1_benchmarks import genes_pc; return genes_pc().drop_duplicates("gene").set_index("gene")


def own_qtl():
    """Genes with a QTL credible set of their own that is not flagged trans: any kind, and GTEx eQTL."""
    O = Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction"; s = ds.dataset(sorted(glob.glob(str(O / "study_25.12/*.parquet")))).to_table(columns=["studyId", "studyType", "projectId", "geneId"]).to_pandas().dropna(subset=["geneId"]).drop_duplicates("studyId"); s = s[s.studyType != "gwas"]; c = ds.dataset(sorted(glob.glob(str(O / "credible_set_25.12/*.parquet")))).to_table(columns=["studyId", "isTransQtl"], filter=ds.field("studyType") != "gwas").to_pandas(); c = set(c.studyId[~(c.isTransQtl == True)]); s = s[s.studyId.isin(c)]; return set(s.geneId[s.studyType.isin(["eqtl", "sceqtl", "pqtl", "sqtl", "tuqtl", "scsqtl", "sctuqtl"])]), set(s.geneId[(s.studyType == "eqtl") & (s.projectId == "GTEx")])  # noqa: E712


def rows(types):
    P = pd.read_parquet(OUT / "rows.parquet"); P = P[P.type.isin(types)].reset_index(drop=True); e = P.explode("body"); i, n = pd.factorize(pd.concat([e.gene, e.body])); c = connected_components(coo_matrix((np.ones(len(e)), (i[:len(e)], i[len(e):])), shape=(len(n), len(n))), directed=False)[1]; P["cluster"] = P.gene.map(dict(zip(n, c))); ch = sorted(P.chromosome.unique()); w = P.groupby("chromosome").gene.nunique(); f, load = {}, [0] * 7
    for x in sorted(ch, key=lambda x: -w[x]):  # 7 groups of chromosomes, another split than in the test
        k = int(np.argmin(load)); f[x] = k; load[k] += w[x]
    P["fold"] = P.chromosome.map(f); P["key"] = P.type + P.gene; P["stratum"] = np.where(P["rank"] > 0, 2, np.where(P.d_called == 0, 0, 1)) * 2 + P.coding_in_set.astype(int); return P


def candidates(P, gp):
    """Long table locus x candidate with the distance to the body, then the TSS."""
    e = P.drop_duplicates("studyLocusId")[["studyLocusId", "position", "cands"]].explode("cands").rename(columns={"cands": "gene"}); g = gp.loc[e.gene]; p = e.position.to_numpy(); s, t = g.start.to_numpy(), g.end.to_numpy(); e["far"] = np.where((p >= s) & (p <= t), 0, np.minimum(abs(p - s), abs(p - t))) * 1e8 + abs(p - g.tss.to_numpy()); return e.drop(columns="position").sort_values(["studyLocusId", "gene"]).reset_index(drop=True)


def shuffle(T, can, rng):
    """New holder (row of T) of each row's evidence: a random cycle among the genes of the locus that may carry it."""
    k = np.nonzero(can)[0]; o = k[np.lexsort((rng.random(len(k)), T.loc_.to_numpy()[k]))]; l = T.loc_.to_numpy()[o]; nxt = np.arange(len(T))
    for part in np.split(o, np.nonzero(np.diff(l))[0] + 1):
        nxt[part] = np.roll(part, -1)
    return nxt


def winners(T, s):
    """Row of the named gene per locus (-1 if no gene has a finite score)."""
    d = pd.DataFrame({"l": T.loc_, "s": s, "f": T.far}); d = d[np.isfinite(d.s)].sort_values(["l", "s", "f"], ascending=[True, False, True], kind="stable").drop_duplicates("l"); w = np.full(T.loc_.max() + 1, -1); w[d.l] = d.index; return w


def interval(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


# ----------------------------------------------------------------------------------------------------------- train
def one_train(a):
    """Seed or replicate: accuracy per arm on every test gene, and the two rewards."""
    from xgboost import XGBClassifier
    seed, rep = a; P, T, X, qi, can = (G[k] for k in ("P", "T", "X", "qi", "can")); rng = np.random.default_rng([4242, seed]); mult = np.ones(G["nc"], int) if rep < 0 else np.bincount(rng.integers(0, G["nc"], G["nc"]), minlength=G["nc"]); by, fold, typ, hit, loc, clu, span = (G[k] for k in ("by", "fold", "typ", "hit", "loc", "clu", "span")); all_, plain = np.arange(X.shape[1]), np.setdiff1d(np.arange(X.shape[1]), qi); nx = shuffle(T, can, rng); XF = X.copy(); XF[:, qi] = 0; XF[np.ix_(nx, qi)] = X[:, qi]; moved = nx != np.arange(len(T)); res = {}; own = [[], [], [], []]

    def sample(types, f, sizes=None, strat=None, second=False):
        k = [g for g in (G["keys2"] if second else G["keys"]) if typ[by[g][0]] in types and fold[by[g][0]] != f]; k = [g for g in k for _ in range(mult[clu[by[g][0]]])]; k = [k[i] for i in rng.permutation(len(k))]
        if sizes is None:
            return k[:NGENE]
        out = []; left = {}
        for g in k:
            left.setdefault((min(len(by[g]), 5), G["strat"][g] if strat is not None else 0), []).append(g)
        for i in np.argsort(-np.asarray(sizes), kind="stable"):
            for s in ([strat[i]] if strat is not None else [0]) + (list(range(6)) if strat is not None else []):
                z = [c for c in range(sizes[i], 6) if left.get((c, s))]
                if z:
                    z = z[rng.choice(len(z), p=np.array([len(left[(c, s)]) for c in z]) / sum(len(left[(c, s)]) for c in z))]; out.append(left[(z, s)].pop()); break
        return out

    def fit(r, h, cols, XX):
        i = np.concatenate([np.arange(*span[loc[x]]) for x in r]); y = np.zeros(len(i), int); o = np.cumsum([0] + [span[loc[x]][1] - span[loc[x]][0] for x in r])[:-1]; y[o + np.array([hh - span[loc[x]][0] for x, hh in zip(r, h)])] = 1; return XGBClassifier(n_estimators=100, objective="binary:logistic", max_depth=5, min_child_weight=10, subsample=.8, colsample_bytree=.8, reg_alpha=1, reg_lambda=1, scale_pos_weight=.8, learning_rate=.05, random_state=seed, n_jobs=1).fit(XX[i][:, cols], y)

    def right(m, cols, XX, r, h):
        i = np.concatenate([np.arange(*span[loc[x]]) for x in r]); s = np.full(len(T), np.nan); s[i] = m.predict_proba(XX[i][:, cols])[:, 1]; w = winners(T, s); return (w[loc[r]] == h).astype(float)
    for t, teach in TEACH.items():
        for f in range(7):
            te = np.nonzero((typ == t) & (fold == f))[0]
            if not len(te):
                continue
            kl = sample(teach, f); n = [min(len(by[g]), 5) for g in kl]; take = lambda ks, n: np.concatenate([rng.permutation(by[g])[:c] for g, c in zip(ks, n)])  # noqa: E731
            rl = take(kl, n); rq = take(sample(UKB, f, n), n); rm = take(sample(UKB, f, n, [G["strat"][g] for g in kl]), n); k2 = sample(teach, f, None, None, True); r2 = np.concatenate([rng.permutation(G["by2"][g])[:5] for g in k2]); j2 = np.array([rng.choice(G["second"][x]) for x in r2]); mq = moved[hit[rq]]; rf = rq[mq]
            for nm, r, h, c, XX in (("L", rl, hit[rl], all_, X), ("Q", rq, hit[rq], all_, X), ("L0", rl, hit[rl], plain, X), ("Q0", rq, hit[rq], plain, X), ("M", rm, hit[rm], all_, X), ("SL", r2, hit[r2], all_, X), ("SQ", r2, j2, all_, X), ("F", rf, nx[hit[rf]], all_, XF), ("F0", rf, nx[hit[rf]], plain, XF)):
                m = fit(r, h, c, XX); res.setdefault(nm, np.full(len(P), np.nan))[te] = right(m, c, X, te, hit[te])
                if nm in ("Q", "Q0", "F", "F0"):
                    ho = G["hold"][f]; ho = ho[moved[hit[ho]]] if nm[0] == "F" else ho; v = right(m, c, XX, ho, nx[hit[ho]] if nm[0] == "F" else hit[ho]); own[("Q", "Q0", "F", "F0").index(nm)].append((v * mult[clu[ho]]).sum() / mult[clu[ho]].sum())
    k = np.isin(typ, list(TEACH)); A = pd.DataFrame({"key": P.key[k], "c": clu[k], **{n: v[k] for n, v in res.items()}}).groupby("key").mean(); w = mult[A.c.astype(int)]; acc = {n: 100 * float((A[n] * w).sum() / w.sum()) for n in res}; o = [100 * float(np.mean(x)) for x in own]; return rep, {"cost": acc["L"] - acc["Q"], "cost without QTL features": acc["L0"] - acc["Q0"], "due to shared evidence": acc["L"] - acc["Q"] - acc["L0"] + acc["Q0"], "cost, same loci, two judges": acc["SL"] - acc["SQ"], "cost, matched": acc["L"] - acc["M"], "cost of FALSEb": acc["L"] - acc["F"], "cost of FALSEb_noQ": acc["L"] - acc["F0"], "reward true": o[0] - o[1], "reward false bystander": o[2] - o[3], **{f"accuracy {n}": v for n, v in acc.items()}}


def features(T, names):
    want = pd.Index(T.studyLocusId + T.gene); X = np.full((len(T), len(names)), np.nan, np.float32); ids = sorted(T.studyLocusId.unique())
    for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))):
        t = ds.dataset(f).to_table(columns=["studyLocusId", "geneId", *names], filter=ds.field("studyLocusId").isin(ids)).to_pandas(); i = want.get_indexer(t.studyLocusId + t.geneId); X[i[i >= 0]] = t[names].to_numpy(np.float32)[i >= 0]
    return X


def part_train():
    names = json.load(open(REPO / "Data/ot_l2g_model_25_12/config.json"))["sklearn"]["columns"][3:]; P = rows([*TEACH, *UKB]); T = candidates(P, genes()); X = features(T, names); ok = np.isfinite(X).all(1); T, X = T[ok].reset_index(drop=True), X[ok]; T["loc_"] = pd.factorize(T.studyLocusId)[0]; at = pd.Series(np.arange(len(T)), index=T.studyLocusId + T.gene); P["hit"] = at.reindex(P.studyLocusId + P.gene).to_numpy(); lost = int(P.hit.isna().sum()); P = P[P.hit.notna()].reset_index(drop=True); lo = T.drop_duplicates("loc_").set_index("studyLocusId").loc_; cut = np.r_[np.nonzero(np.r_[True, np.diff(T.loc_) > 0])[0], len(T)]; any_, _ = own_qtl()
    sec = {}
    for i, (s, *q) in enumerate(zip(P.studyLocusId, P.q_e, P.q_s, P.q_p)):
        z = [int(at[s + g]) for g in q if isinstance(g, str) and (s + g) in at.index]
        if z and P.type[i] in TEACH:
            sec[i] = z
    by = {k: v.to_numpy() for k, v in P.groupby("key").groups.items()}; r2 = {k: np.array([x for x in v if x in sec]) for k, v in by.items()}; rng = np.random.default_rng(8); hold = {f: (lambda x: rng.permutation(x)[:350])(P.drop_duplicates("key").index[(P.drop_duplicates("key").type.isin(UKB)) & (P.drop_duplicates("key").fold == f)].to_numpy()) for f in range(7)}
    G.update(P=P, T=T, X=X, qi=np.array([i for i, n in enumerate(names) if "Qtl" in n]), can=T.gene.isin(any_).to_numpy(), nc=int(P.cluster.max()) + 1, by=by, keys=sorted(by), by2={k: v for k, v in r2.items() if len(v)}, keys2=sorted(k for k, v in r2.items() if len(v)), second=sec, strat={k: int(P.stratum.iloc[v].mode()[0]) for k, v in by.items()}, fold=P.fold.to_numpy(), typ=P.type.to_numpy(), hit=P.hit.to_numpy(int), loc=lo.loc[P.studyLocusId].to_numpy(), clu=P.cluster.to_numpy(), span=np.column_stack([cut[:-1], cut[1:]]), hold=hold)
    with mp.get_context("fork").Pool(int(os.environ.get("V132_PROC", 8))) as p:
        z = list(p.imap_unordered(one_train, [(s, -1) for s in range(12)] + [(100 + r, r) for r in range(150)], chunksize=1))
    a, b = [x for r, x in z if r < 0], [x for r, x in z if r >= 0]; return {"test rows without features": lost, "seeds": len(a), "replicates": len(b), **{k: {"est": float(np.mean([x[k] for x in a])), "ci95": interval([x[k] for x in b])} for k in a[0]}}


# ----------------------------------------------------------------------------------------------------------- choosing
def choosing(P, real, false, fl, noq, own_types, n0=200, nb=400):
    """real, false: rows x settings (credit); fl: rows whose label could be moved. Tuning on 240 genes of the other folds."""
    rng = np.random.default_rng(77); u = P.drop_duplicates("key"); k = pd.Index(u.key); i = k.get_indexer(P.key); m = lambda C, w: (lambda S, n: S / np.maximum(n, 1)[:, None])(np.array(coo_matrix((w.astype(float), (i, np.arange(len(P)))), shape=(len(k), len(P))).tocsr() @ C), np.bincount(i, w, len(k)))  # noqa: E731
    R, F = m(real, np.ones(len(P))), m(false, fl.astype(float)); hasf = np.bincount(i, fl, len(k)) > 0; ty, fo, cl = u.type.to_numpy(), u.fold.to_numpy(), u.cluster.to_numpy(); nc = cl.max() + 1; isq = np.isin(ty, own_types); out = []

    def pick(C, ix, mask=None):
        s = C[ix].mean(0); s = s if mask is None else np.where(mask, s, -1); t = s >= s.max() - 1e-9; return t / t.sum()
    for b in range(n0 + nb):
        w = np.ones(nc, int) if b < n0 else np.bincount(rng.integers(0, nc, nc), minlength=nc); s = np.zeros((6, 2))
        for t, teach in TEACH.items():
            for f in range(7):
                te = np.nonzero((ty == t) & (fo == f))[0]; ho = np.nonzero(isq & (fo == f))[0]; hf = ho[hasf[ho]]; dr = lambda q: (lambda e: rng.choice(e, min(NGENE, len(e)), replace=False))(np.repeat(q, w[cl[q]]))  # noqa: E731,B023
                l, q, g = dr(np.nonzero(np.isin(ty, teach) & (fo != f))[0]), dr(np.nonzero(isq & (fo != f))[0]), dr(np.nonzero(isq & hasf & (fo != f))[0]); a, c, d, d0 = pick(R, l), pick(R, q), pick(F, g), pick(F, g, noq)
                for j, (C, ix, z) in enumerate(((R, te, a), (R, te, c), (R, te, d), (F, hf, d), (F, hf, d0), (R, te, np.eye(len(noq))[0]))):
                    s[j] += [(w[cl[ix]] * (C[ix] @ z)).sum(), w[cl[ix]].sum()]
        out.append(100 * s[:, 0] / s[:, 1])
    o = np.array(out); q = {"cost, true evidence": o[:, 0] - o[:, 1], "cost, false evidence (bystander)": o[:, 0] - o[:, 2], "reward false bystander": o[:, 3] - o[:, 4], "published minus FALSEb": o[:, 5] - o[:, 2]}; return {"genes": int(np.isin(ty, list(TEACH)).sum()), "accuracy": dict(zip(("LITTLE", "SHARED", "FALSEb", "own FALSEb", "own FALSEb noQ", "PUBLISHED"), o[:n0].mean(0).tolist())), **{n: {"est": float(v[:n0].mean()), "ci95": interval(v[n0:])} for n, v in q.items()}}


def part_cs2g():
    K7 = ["Exon", "Promoter", "GTeX_Finemapped", "eQTLGen_Finemapped", "EpiMap", "ABC", "Cicero"]; W = np.load(REPO / "results/v127_selection_cost/grid_cs2g.npz", allow_pickle=False)["G"][::4]; P = rows([*TEACH, *OTH["cs2g"]]); T = candidates(P, genes()); T["loc_"] = pd.factorize(T.studyLocusId)[0]; L = pd.read_parquet(OUT / "links.parquet"); L = L[L.studyLocusId.isin(set(P.studyLocusId))].reset_index(drop=True); at = pd.Series(np.arange(len(T)), index=T.studyLocusId + T.gene); L["c"] = at.reindex(L.studyLocusId + L.gene.fillna("-")).fillna(-1).astype(int).to_numpy(); L["v"] = L.groupby(["vid", "snp"], sort=False).ngroup(); L = L[L.pip > 0]; ok = set(L.studyLocusId[(L.c >= 0) & (L[K7].to_numpy() > 0).any(1)]); P = P[P.studyLocusId.isin(ok)].reset_index(drop=True); hit = at.loc[P.studyLocusId + P.gene].to_numpy(); loc = T.loc_.to_numpy()[hit]; _, gt = own_qtl(); nx = shuffle(T, T.gene.isin(gt).to_numpy(), np.random.default_rng(31)); out = []
    for d in (np.arange(len(T)), nx):
        a, b = L.copy(), L[L.GTeX_Finemapped > 0].copy(); a["GTeX_Finemapped"] = 0.0; b[[k for k in K7 if k != "GTeX_Finemapped"]] = 0.0; b["c"] = np.where(b.c >= 0, d[np.maximum(b.c, 0)], b.c); S = pd.concat([a, b]); S["cc"] = np.where(S.c >= 0, S.c, -1 - pd.factorize(S.gene.fillna("?"))[0] - np.where(S.gene.isna(), np.arange(len(S)), 0) * 10**5); S = S.groupby(["v", "cc"], sort=False).agg({**{k: "sum" for k in K7}, "pip": "first"}).reset_index(); A = S[K7].to_numpy(float); v, c, pip = S.v.to_numpy(), S.cc.to_numpy(), S.pip.to_numpy(); kc = c >= 0; lab = d[hit]; Y = np.empty((len(P), len(W)), np.float32)
        for j, w in enumerate(W):
            r = A @ w; t = np.bincount(v, r); z = np.bincount(c[kc], (pip * np.round(r / np.where(t[v] > 1, t[v], 1), 3))[kc], len(T)); z = np.where(z > 1e-12, np.round(z, 12), np.nan); Y[:, j] = winners(T, z)[loc] == (lab if len(out) else hit)
        out.append(Y)
    moved = nx[hit] != hit; isq = P.type.isin(OTH["cs2g"]).to_numpy(); return choosing(P, out[0], out[1], moved & isq, W[:, 2] == 0, OTH["cs2g"])


def fit_part(a):
    from xgboost import XGBClassifier
    f, c = a; t = G["tr"]; k = t["fold"] != f; m = XGBClassifier(n_estimators=100, objective="binary:logistic", max_depth=5, min_child_weight=10, subsample=.8, colsample_bytree=.8, reg_alpha=1, reg_lambda=1, scale_pos_weight=.8, learning_rate=.05, random_state=11, n_jobs=1).fit(t["X"][k][:, G["sets"][c]], t["y"][k]); e = G["tf"] == f; return f, c, m.predict_proba(G["X"][e][:, G["sets"][c]])[:, 1], m.predict_proba(G["XF"][e][:, G["sets"][c]])[:, 1]


def part_l2g():
    names = json.load(open(REPO / "Data/ot_l2g_model_25_12/config.json"))["sklearn"]["columns"][3:]; P = rows([*TEACH, *OTH["l2g"]]); T = candidates(P, genes()); X = features(T, names); ok = np.isfinite(X).all(1); T, X = T[ok].reset_index(drop=True), X[ok]; T["loc_"] = pd.factorize(T.studyLocusId)[0]; at = pd.Series(np.arange(len(T)), index=T.studyLocusId + T.gene); P = P[(P.studyLocusId + P.gene).isin(at.index)].reset_index(drop=True); hit = at.loc[P.studyLocusId + P.gene].to_numpy(); loc = T.loc_.to_numpy()[hit]; any_, _ = own_qtl(); nx = shuffle(T, T.gene.isin(any_).to_numpy(), np.random.default_rng(32)); qi = [i for i, n in enumerate(names) if "Qtl" in n]; XF = X.copy(); XF[:, qi] = 0; XF[np.ix_(nx, qi)] = X[:, qi]; tr = pd.read_parquet(REPO / "Data/ot_l2g_model_25_12/train.parquet"); ids = sorted(tr.studyLocusId.unique()); cs = ds.dataset(sorted(glob.glob(str(Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction/credible_set_25.12/*.parquet")))).to_table(columns=["studyLocusId", "chromosome"], filter=ds.field("studyLocusId").isin(ids)).to_pandas().drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome.astype(str); fm = P.drop_duplicates("chromosome").set_index("chromosome").fold
    pos = [i for i, n in enumerate(names) if n.startswith("distance") or "Count500kb" in n or n == "credibleSetConfidence"]; vep = [i for i, n in enumerate(names) if n.startswith("vep")]; pre = lambda p: [i for i in qi if not names[i].startswith(p)]; sets = [sorted(x) for x in (pos + vep + qi, pos, vep, qi, pos + vep, pos + qi, vep + qi, pos + vep + pre("pQtl"), pos + vep + pre("eQtl"), pos + vep + pre("sQtl"))]  # noqa: E731
    G.update(X=X, XF=XF, sets=sets, tr={"X": tr[names].to_numpy(np.float32), "y": tr.goldStandardSet.to_numpy(), "fold": tr.studyLocusId.map(cs).map(fm).fillna(-1).to_numpy()}, tf=P.drop_duplicates("studyLocusId").set_index("studyLocusId").fold.reindex(T.studyLocusId).fillna(-2).to_numpy()); S = np.full((2, len(sets), len(T)), np.nan)
    with mp.get_context("fork").Pool(int(os.environ.get("V132_PROC", 8))) as p:
        for f, c, a, b in p.imap_unordered(fit_part, itertools.product(range(7), range(len(sets)))):
            e = G["tf"] == f; S[0, c, e], S[1, c, e] = a, b
    O = np.log(np.clip(S, 1e-6, 1 - 1e-6) / (1 - np.clip(S, 1e-6, 1 - 1e-6))); out = []; bl = [(a, b) for a in range(11) for b in range(11 - a)]; noq = np.array([c in (1, 2, 4) for c in range(10)] + [a + b == 10 for a, b in bl])
    for w in (0, 1):
        col = [O[w, c] for c in range(10)] + [(a * O[w, 1] + b * O[w, 2] + (10 - a - b) * O[w, 3]) / 10 for a, b in bl]; lab = nx[hit] if w else hit; out.append(np.column_stack([winners(T, s)[loc] == lab for s in col]).astype(np.float32))
    moved = nx[hit] != hit; isq = P.type.isin(OTH["l2g"]).to_numpy(); return choosing(P, out[0], out[1], moved & isq, noq, OTH["l2g"])


if __name__ == "__main__":
    n = sys.argv[1]; r = {"train": part_train, "cs2g": part_cs2g, "l2g": part_l2g}[n](); json.dump(r, open(OUT / f"verify_{n}.json", "w"), indent=1); print(json.dumps(r, indent=1))
