"""v136_02 — Amendment 44: picks of L2G 25.12 and cS2G at the cis-pQTL loci, with and without eQTL / sQTL evidence. No pick is compared with the encoding gene or with a call.
The protein is the trait, so NO model has pQTL features. L2G: published training table and hyperparameters, LOCO, seeds 601-620; arms BASE (no pQTL features), noE, noS, noES, GT (eQTL features from GTEx only; its baseline is noE).
cS2G: published weights, with and without the GTEx strategy. Ties go to the gene nearest to the lead (gene body, TSS, id); where cS2G is silent the nearest gene body answers. Steps: cs2g | l2g.
Writes results/v136_real_errors/{picks_cs2g,picks_l2g}.npz: chosen row of cand.parquet per locus.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v136_real_errors/ (F61, F62); amendments named in its code: Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v122_second_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v136_real_errors/v136_02_picks.py cs2g  (logged runtime 16 s, logs/v136/v136_02_cs2g.log)
  Run: .venv/bin/python code/4_consequences/v136_real_errors/v136_02_picks.py l2g  (logged runtime 6 min, logs/v136/v136_02_l2g.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/30_v136/v136_02_picks.py
End of reproduction notes.
"""
import gc
import gzip
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v136_real_errors"; sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "code/2_evidence_sharing/v117_v118_swap"), str(REPO / "code/2_evidence_sharing/v122_second_method"), str(REPO / "code/1_core/v100_v104_corrected_pipeline"), str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits")]
SEEDS = list(range(601, 621)); G = {}; ARMS = {"BASE": ("PQTL",), "noE": ("PQTL", "EQTL"), "noS": ("PQTL", "SQTL"), "noES": ("PQTL", "EQTL", "SQTL"), "GT": ("PQTL",)}


class Cand:
    """Candidates of every locus, sorted by locus and gene; one(): best-scored row per locus, ties to the nearest."""

    def __init__(self):
        K = pd.read_parquet(OUT / "cand.parquet"); self.K = K; self.sl, self.code = np.unique(K.studyLocusId.to_numpy(str), return_inverse=True); self.rank = K["rank"].to_numpy(); self.ix = pd.Series(np.arange(len(K)), index=pd.MultiIndex.from_arrays([K.studyLocusId, K.gene])); assert (np.diff(self.code) >= 0).all(); self.nearest = np.nonzero(self.rank == 0)[0]

    def row(self, s, g):
        return self.ix.reindex(pd.MultiIndex.from_arrays([s, g])).fillna(-1).astype(int).to_numpy()

    def one(self, score, rel=0.0):
        mx = np.full(len(self.sl), -np.inf); np.maximum.at(mx, self.code, score); h = np.nonzero(np.isfinite(score) & (score >= mx[self.code] - rel * np.abs(np.where(np.isfinite(mx[self.code]), mx[self.code], 0))))[0]; h = h[np.lexsort((self.rank[h], self.code[h]))]; c = self.code[h]; f = np.r_[True, c[1:] != c[:-1]]; o = np.full(len(self.sl), -1, np.int32); o[c[f]] = h[f]; return o, np.bincount(c, minlength=len(self.sl))


def cs2g(C):
    from pyliftover import LiftOver
    from v100_10_b1_benchmarks import genes_pc
    from v102_01_build import CS2G, cs2g_idpos
    from v122_lib import K, W
    V = pd.read_parquet(OUT / "var.parquet"); V = V[V.studyLocusId.isin(set(C.sl))]; lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); m = {}
    for v in V.variantId.unique():
        c, p = v.split("_")[:2]; r = lo.convert_coordinate(f"chr{c}", int(p)) if p.isdigit() else None; m[v] = int(r[0][1]) if r else -1
    V = V.assign(pos=V.variantId.map(m), chrom=V.variantId.str.split("_").str[0]); n0 = len(V); V = V[V.pos > 0].reset_index(drop=True); V["vid"] = np.arange(len(V)); need = {c: set(g.pos) for c, g in V.groupby("chrom")}; ids = cs2g_idpos(need); sym = genes_pc().drop_duplicates("symbol").set_index("symbol").gene.to_dict(); P = []; print("variant rows", n0, "lifted", len(V), flush=True); w = np.array(W, float); g_ = K.index("GTeX_Finemapped")
    for c in map(str, range(1, 23)):
        want = need.get(c, set()); R = []; last = None; g = -1
        with gzip.open(CS2G / f"cS2G.{c}.SGscore.gz", "rt") as fh:
            fh.readline()
            for line in fh:
                s, rest = line.split("\t", 1)
                if s != last:
                    g += 1; last = s; q = s.split(":")[1].split("_")[0] if ":" in s else None; p = (int(q) if q.isdigit() else -1) if q is not None else ids.get(s, -1); use = p in want
                if use:
                    gene, _, info = rest.rstrip("\n").split("\t"); d = dict(a.split("=") for a in info.strip("|").split("|")); x = np.array([float(d.get(k, 0)) for k in K]) * w; R.append((g, p, gene, x.sum() - x[g_], x[g_]))
        x = V[V.chrom == c].merge(pd.DataFrame(R, columns=["snp", "pos", "symbol", "rest", "gtex"]), on="pos"); x["snp"] = c + ":" + x.snp.astype(str); P.append(x)
    X = pd.concat(P, ignore_index=True); key = pd.factorize(X.vid.astype(str) + "|" + X.snp)[0]; r = C.row(X.studyLocusId, X.symbol.map(sym).fillna("?")); o = {}
    for nm, v in (("FULL", (X.rest + X.gtex).to_numpy()), ("noGTEX", X.rest.to_numpy())):
        t = np.bincount(key, v); s = X.pip.to_numpy() * np.round(v / np.maximum(t[key], 1), 3); k = r >= 0; z = np.bincount(r[k], s[k], len(C.K)); p, n = C.one(np.where(z > 1e-12, z, -np.inf), 1e-12); o[nm + "_answers"] = p >= 0; o[nm + "_tied"] = n > 1; o[nm] = np.where(p >= 0, p, C.nearest)
    r_ = X[(X.gtex > 0)]; o["gtex_link"] = np.isin(C.sl, r_.studyLocusId.unique()); np.savez_compressed(OUT / "picks_cs2g.npz", sl=C.sl, **o); print({k: round(float(o[k].mean()), 4) for k in o if o[k].dtype == bool}, "pick differs", round(float((o["FULL"] != o["noGTEX"]).mean()), 4))


def job(a):
    arm, j = a; X, Xt, y, ct, ch, here = (G[k] for k in ("X", "Xt", "y", "ct", "ch", "here")); F = G["feats"]; T = G["T"]; no = {x for f in ARMS[arm] for x in T.FAMILIES[f]}; fi = [i for i, f in enumerate(F) if f not in no]; s = np.full(len(X), -np.inf, np.float32)
    if arm == "GT":
        e = [F.index(x) for x in T.FAMILIES["EQTL"]]; X, Xt = X.copy(), Xt.copy(); X[:, e], Xt[:, e] = G["gt"]
    for c in np.unique(ch):
        k, t = ct != c, np.nonzero((ch == c) & here)[0]; s[t] = T.M.xgb.XGBClassifier(**dict(G["params"], random_state=SEEDS[j]), n_jobs=1).fit(Xt[k][:, fi], y[k]).predict_proba(X[t][:, fi])[:, 1]
    p, n = G["C"].one(s); return a, p, float((n > 1).mean())


def l2g(C):
    import v113_lib as T
    from v117_01_features import features
    t0 = time.time(); params, feats, _ = T.M.published_model(); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); fm = pd.read_parquet(OUT / "fm.parquet"); r = C.row(fm.studyLocusId, fm.geneId); k = r >= 0; X = np.zeros((len(C.K), len(feats)), np.float32); X[r[k]] = fm.loc[k, feats].to_numpy(np.float32); here = np.zeros(len(X), bool); here[r[k]] = True; ids = fm[["studyLocusId", "geneId"]].reset_index(drop=True); print("candidate rows", len(X), "without a feature row", int((~here).sum()), flush=True)
    # eQTL features from GTEx bulk only, for the loci (own colocalisations) and for the training loci (v117)
    q = pd.read_parquet(OUT / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "trans", "clpp", "h4"]); q = q[(q.kind == "eqtl") & (q.project == "GTEx") & ~q.trans].groupby(["studyLocusId", "geneId"], as_index=False)[["clpp", "h4"]].max(); f = features(ids, q, np.ones(len(q), bool), "eQtl")[T.FAMILIES["EQTL"]].to_numpy(np.float32); te = np.zeros((len(X), 4), np.float32); te[r[k]] = f[k]
    c = pd.read_parquet(REPO / "results/v117_swap/coloc_max.parquet"); c = c[(c.kind == "eqtl") & (c.source == "A")]; trf = T.M.load_fm(set(tr.studyLocusId), [feats[0]])[["studyLocusId", "geneId"]]; t2 = tr[["studyLocusId", "geneId"]].merge(pd.concat([trf, features(trf, c, np.ones(len(c), bool), "eQtl")], axis=1), on=["studyLocusId", "geneId"], how="left", validate="one_to_one")[T.FAMILIES["EQTL"]].to_numpy(np.float32); assert not np.isnan(t2).any(); del fm, trf, c, q; gc.collect()
    ch = pd.read_parquet(OUT / "loci.parquet", columns=["studyLocusId", "chromosome"]).drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome.loc[C.sl].to_numpy(str)[C.code]; G.update(T=T, C=C, X=X, Xt=tr[feats].to_numpy(np.float32), y=tr.goldStandardSet.to_numpy(), ct=tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str)).to_numpy(str), ch=ch, here=here, feats=feats, params=params, gt=(te, t2)); o = {}; ties = {}
    with mp.get_context("fork").Pool(4) as p:
        for n, (a, h, t) in enumerate(p.imap_unordered(job, [(m, j) for m in ARMS for j in range(len(SEEDS))])):
            o[f"{a[0]}|{a[1]}"] = h; ties.setdefault(a[0], []).append(t)
            if n % 20 == 19:
                print(n + 1, round(time.time() - t0), "s", flush=True)
    np.savez_compressed(OUT / "picks_l2g.npz", sl=C.sl, **o); print("tied loci", {a: round(float(np.mean(v)), 5) for a, v in ties.items()}); print("pick differs", {f"{a} vs {b}": round(float(np.mean([(o[f'{a}|{j}'] != o[f'{b}|{j}']).mean() for j in range(len(SEEDS))])), 4) for a, b in (("BASE", "noE"), ("BASE", "noS"), ("BASE", "noES"), ("GT", "noE"))})


if __name__ == "__main__":
    C = Cand(); {"cs2g": cs2g, "l2g": l2g}[sys.argv[1]](C)
