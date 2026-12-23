"""v127_02 — credit of every candidate setting on every labelled row, summed up per gene and label type (analysis notes, Amendment 34). No mean accuracy is printed.
A developer's choice is then the setting with the highest mean credit on a tuning set (v127_03). Two design spaces:
 cs2g  weights of the seven cS2G strategies on values of the authors' own grid (Gazal 2022, Methods: 0 to 2.5, 5, 7.5, 10, 25, 50, 75, 100); 6,000 random vectors, the published vector (index 0) and equal weights (index 1).
 l2g   L2G 25.12 refitted leave-one-chromosome-out on its published training table: 10 feature sets x 3 regularisations, and blends of three separately fitted parts (position, variant effect, QTL) with weights in steps of 0.1 x 3 regularisations.
       Index 0 is the published feature set and regularisation.
Credit: 1/ties if the called gene is among the top genes, 0 if not or if no gene is named. Writes results/v127_selection_cost/credit_<family>.npz and units_<family>.parquet.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v127_selection_cost/ (F49, F51); amendments named in its code: Amendment 34, Amendment 7.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v122_second_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v127_selection_cost/v127_02_credit.py cs2g  (log logs/v127_02_cs2g_filtered.log; runtime not recorded)
  Run: .venv/bin/python code/4_consequences/v127_selection_cost/v127_02_credit.py l2g  (log logs/v127_02_l2g_filtered.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v127/v127_02_credit.py
End of reproduction notes.
"""
import glob
import itertools
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v127_selection_cost" / os.environ.get("V127_SET", "")
sys.path[:0] = [str(REPO / "code" / d) for d in ("2_evidence_sharing/v122_second_method", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits")]
import v102_lib as V  # noqa: E402
from v122_lib import K, W, Locus  # noqa: E402

LV, NG, GSEED, PSEED, SEEDS = [0, 0.1, 0.3, 1.0, 2.5, 7.5, 25.0, 100.0], 6000, 20261341, 20261342, (101, 102, 103)
REG = {"published": {}, "light": {"max_depth": 8, "min_child_weight": 2, "reg_alpha": 0, "reg_lambda": 0.5}, "strong": {"max_depth": 2, "min_child_weight": 50, "reg_alpha": 5, "reg_lambda": 10}}
TYPES = {"cs2g": ["BURDEN", "CRISPRI", "METAB", "CODING_IND", "PROTEIN", "GTEX", "EQTL_OTHER", "CODING_OWN", "PLACEBO"], "l2g": ["BURDEN", "CRISPRI", "METAB", "CODING_IND", "PROTEIN", "EQTL", "SQTL", "PQTL", "CODING_OWN", "PLACEBO"]}


def rows(fam, linked):
    """linked: {studyLocusId: genes that can be named}. Rows where no setting can name a gene are dropped (0 for all). PLACEBO: the loci of the shared type with a random nameable gene as label."""
    P = pd.read_parquet(OUT / "rows.parquet"); src = P[P.type.isin(["GTEX"] if fam == "cs2g" else ["EQTL"])]; r = np.random.default_rng(PSEED); g = src[[len(linked.get(s, ())) > 1 for s in src.studyLocusId]].copy(); g["gene"] = [linked[s][r.integers(len(linked[s]))] for s in g.studyLocusId]; g["type"] = "PLACEBO"
    P["rows_all"] = 1; P = pd.concat([P, g], ignore_index=True); n0 = P.type.value_counts(); P = P[P.type.isin(TYPES[fam]) & [len(linked.get(s, ())) > 0 for s in P.studyLocusId]].reset_index(drop=True); print("rows kept", {t: f"{(P.type == t).sum()}/{n0[t]}" for t in TYPES[fam] if t in n0}, flush=True); return P


def units(P, extra):
    P = P.assign(**extra); P["unit"] = P.type + "|" + P.gene; P["cl"] = V.gene_clusters([sorted({g, *b}) for g, b in zip(P.gene, P.body)])
    U = P.groupby("unit", sort=True).agg(type=("type", "first"), gene=("gene", "first"), chrom=("chromosome", "first"), n=("gene", "size"), nearest=("rank", lambda x: (x == 0).mean()), inside=("d_called", lambda x: (x == 0).mean()), coding=("coding_in_set", "mean"), cl=("cl", "first"), n_chrom=("chromosome", "nunique"), n_cl=("cl", "nunique"), **{k: (k, "mean") for k in extra}).reset_index()
    if U.n_chrom.max() > 1 or U.n_cl.max() > 1:
        raise RuntimeError("a gene on two chromosomes or in two clusters")
    return P, U, pd.Index(U.unit).get_indexer(P.unit)


TIE = os.environ.get("V127_TIE") == "body"; DST = OUT / "tie" if TIE else OUT  # Note 34c: ties broken by the distance to the gene body; results go to a folder of their own


def body_distance(sl, ge):
    """Distance from the lead variant to the body of every candidate gene (0 inside)."""
    from v100_10_b1_benchmarks import genes_pc
    g = genes_pc().drop_duplicates("gene").set_index("gene"); p = pd.read_parquet(OUT / "rows.parquet", columns=["studyLocusId", "position"]).drop_duplicates("studyLocusId").set_index("studyLocusId").position.loc[sl].to_numpy(); a, b = g.start.loc[ge].to_numpy(), g.end.loc[ge].to_numpy(); return np.where((a <= p) & (p <= b), 0, np.minimum(abs(a - p), abs(b - p))).astype(float)


class Pick:
    """Top genes per locus from a score per (locus, gene) pair; pairs sorted by locus."""

    def __init__(self, sl, ge, P):
        self.st = np.r_[0, np.nonzero(sl[1:] != sl[:-1])[0] + 1]; self.ln = np.diff(np.r_[self.st, len(sl)]); self.loc = pd.Index(sl[self.st]).get_indexer(P.studyLocusId); ix = pd.Index(sl + "|" + ge); self.called = ix.get_indexer(P.studyLocusId + "|" + P.gene); self.ge = ge; self.tb = body_distance(sl, ge) if TIE else None; self.tied = None

    def hits(self, s):
        m = np.maximum.reduceat(s, self.st); h = (s >= np.repeat(m - np.abs(m) * 1e-12, self.ln)) & np.repeat(m > -np.inf, self.ln); self.tied = np.add.reduceat(h.astype(np.int32), self.st) > 1
        if self.tb is not None:
            d = np.where(h, self.tb, np.inf); h = h & (d <= np.repeat(np.minimum.reduceat(d, self.st), self.ln))
        return h, np.add.reduceat(h.astype(np.int32), self.st)

    def credit(self, s):
        h, k = self.hits(s); return np.where(self.called >= 0, h[self.called] / np.maximum(k[self.loc], 1), 0.0)


TIED = {}


def store(fam, P, U, ui, col, cfg, n_pairs, test_sl):
    """col: function index -> (credit per row, hit vector per pair)."""
    n = np.bincount(ui); C = np.empty((len(U), len(cfg)), np.float32); pick = None
    tied = np.empty((len(U), len(cfg)), np.float32)
    for j in range(len(cfg)):
        c, h, pk = col(j); C[:, j] = np.bincount(ui, c, len(U)) / n; tied[:, j] = np.bincount(ui, TIED["q"].tied[TIED["q"].loc], len(U)) / n
        if pick is None:
            pick = np.empty((len(pk), len(cfg)), np.int16)
        pick[:, j] = pk
        if j % 1000 == 999:
            print(fam, j + 1, flush=True)
    DST.mkdir(exist_ok=True); np.savez_compressed(DST / f"credit_{fam}.npz", C=C, pick=pick, test_sl=test_sl, tied=tied); U.to_parquet(DST / f"units_{fam}.parquet", index=False); P.drop(columns=["cands", "body"]).assign(ui=ui).to_parquet(DST / f"unit_rows_{fam}.parquet", index=False)


def local_pick(Q, sel):
    """First top gene of each test locus as its position within the locus (-1: none); used for label-free counts of changed picks."""
    def f(h):
        i = np.arange(len(h)); x = np.where(h, i, len(h) + 1); m = np.minimum.reduceat(x, Q.st); return np.where(m < len(h), m - Q.st, -1)[sel].astype(np.int16)
    return f


def cs2g():
    X = pd.read_parquet(OUT / "links.parquet"); R0 = pd.read_parquet(OUT / "rows.parquet", columns=["studyLocusId", "cands"]).drop_duplicates("studyLocusId").rename(columns={"cands": "candidates"}); S = Locus(X); ok = S.mask(R0); o = np.lexsort((S.ge, S.sl)); o = o[ok[o]]; sl, ge = S.sl[o], S.ge[o]
    raw = np.column_stack([S.scores(np.eye(7)[k])[o] for k in range(7)]); an = raw.max(1) > 1e-12; sl, ge, o, raw = sl[an], ge[an], o[an], raw[an]; linked = pd.Series(ge).groupby(sl).agg(list).to_dict(); P = rows("cs2g", linked); Q = TIED["q"] = Pick(sl, ge, P)
    ext = {f"link_{k}": np.where(Q.called >= 0, raw[Q.called, i] > 1e-12, False).astype(float) for i, k in enumerate(K)}; P, U, ui = units(P, ext)
    r = np.random.default_rng(GSEED); G = np.array(LV)[r.integers(0, len(LV), (NG, 7))]; G = G[G.sum(1) > 0]; G = np.vstack([W, np.ones(7), G]); test = np.isin(sl[Q.st], P.studyLocusId[P.type.isin(["BURDEN", "CRISPRI", "METAB", "CODING_IND", "PROTEIN"])].unique()); lp = local_pick(Q, test)
    ref = {}  # gene named by one strategy alone, where it is single and another gene is linked: how often does a setting follow it (label-free)
    for k in ("GTeX_Finemapped", "Exon"):
        h, n = Q.hits(np.where(raw[:, K.index(k)] > 1e-12, raw[:, K.index(k)], -np.inf)); e = (n == 1) & (Q.ln > 1); ref[k] = (np.nonzero(h & np.repeat(e, Q.ln))[0], np.nonzero(e)[0])
    fol = {k: np.empty((len(U), len(G)), np.float32) for k in ref}; den = {k: np.bincount(ui, np.isin(Q.loc, e).astype(float), len(U)) for k, (_, e) in ref.items()}

    def col(j):
        s = S.scores(G[j])[o]; s = np.where(s > 1e-12, s, -np.inf); h, n = Q.hits(s); c = np.where(Q.called >= 0, h[Q.called] / np.maximum(n[Q.loc], 1), 0.0)
        for k, (p, e) in ref.items():
            f = np.zeros(len(Q.st)); f[e] = h[p] / np.maximum(n[e], 1); fol[k][:, j] = np.bincount(ui, f[Q.loc], len(U)) / np.maximum(den[k], 1)
        return c, h, lp(h)
    store("cs2g", P, U, ui, col, G, len(sl), sl[Q.st][test]); np.savez_compressed(DST / "grid_cs2g.npz", G=G, names=np.array(K), **{f"follow_{k}": v for k, v in fol.items()}, **{f"elig_{k}": v for k, v in den.items()})


def l2g():
    import v113_lib as T
    P0 = pd.read_parquet(OUT / "rows.parquet"); P0 = P0[P0.type.isin(TYPES["l2g"])]; cand = {s: set(c) for s, c in zip(P0.studyLocusId, P0.cands)}; params, feats, _ = T.M.published_model(); T.check_families(feats); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); tc = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome).astype(str); want = pa.array(sorted(cand)); fm = []
    for f in sorted(glob.glob(str(T.M.FM_DIR / "*.parquet"))):
        fm.append(pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(want)).to_pandas().astype({x: "float32" for x in feats}))
    fm = pd.concat(fm, ignore_index=True); have = set(fm.studyLocusId); print("credible sets without features", len(set(cand) - have), flush=True); S = T.Scorer(fm, {k: v for k, v in cand.items() if k in have}, feats, params, tr, tc); del fm; S.set_chrom(dict(zip(P0.studyLocusId, P0.chromosome)))
    F = T.FAMILIES; geo = F["DIST"] + F["CONTEXT"]; qtl = F["PQTL"] + F["EQTL"] + F["SQTL"]; sets = {"ALL": geo + F["VEP"] + qtl, "POS": geo, "VEP": F["VEP"], "QTL": qtl, "POS+VEP": geo + F["VEP"], "POS+QTL": geo + qtl, "VEP+QTL": F["VEP"] + qtl, "ALL-pQTL": geo + F["VEP"] + F["EQTL"] + F["SQTL"], "ALL-eQTL": geo + F["VEP"] + F["PQTL"] + F["SQTL"], "ALL-sQTL": geo + F["VEP"] + F["PQTL"] + F["EQTL"]}
    sets = {k: [f for f in feats if f in set(v)] for k, v in sets.items()}; ch = np.unique(S.chrom)

    def job(a):
        n, g, seed, c = a; fi = [feats.index(f) for f in sets[n]]; k, t = S.ctr != c, S.chrom == c; return a, T.M.xgb.XGBClassifier(**dict(params, random_state=seed, **REG[g]), n_jobs=1).fit(S.Xtr[k][:, fi], S.ytr[k]).predict_proba(S.X[t][:, fi])[:, 1]
    pr = {(n, g): np.zeros(len(S.X)) for n in sets for g in REG}; done = 0
    with ThreadPoolExecutor(6) as ex:
        for (n, g, s, c), p in ex.map(job, [(n, g, s, c) for n in sets for g in REG for s in SEEDS for c in ch]):
            pr[(n, g)][S.chrom == c] += p / len(SEEDS); done += 1
            if done % 220 == 0:
                print("fits", done, flush=True)
    lo = {k: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6))) for k, v in pr.items()}; sl = S.sl[S.code]; ge = S.gene; linked = pd.Series(ge).groupby(sl).agg(list).to_dict(); P = rows("l2g", linked); Q = TIED["q"] = Pick(sl, ge, P); qm = S.X[:, [feats.index(f) for f in qtl if not f.endswith("Neighbourhood")]].max(1)
    P, U, ui = units(P, {"link_QTL": np.where(Q.called >= 0, qm[Q.called] > 0, False).astype(float)}); cfg = [("joint", n, g, np.nan, np.nan, np.nan) for g in REG for n in sets] + [("blend", "blend", g, a / 10, b / 10, (10 - a - b) / 10) for g in REG for a, b in itertools.product(range(11), repeat=2) if a + b <= 10]
    test = np.isin(sl[Q.st], P.studyLocusId[P.type.isin(["BURDEN", "CRISPRI", "METAB", "CODING_IND", "PROTEIN"])].unique()); lp = local_pick(Q, test)
    h, n = Q.hits(np.where(np.repeat(np.maximum.reduceat(qm, Q.st) > 0, Q.ln), lo[("QTL", "published")], -np.inf)); e = n == 1; rp, re = np.nonzero(h & np.repeat(e, Q.ln))[0], np.nonzero(e)[0]; den = np.bincount(ui, np.isin(Q.loc, re).astype(float), len(U)); fol = np.empty((len(U), len(cfg)), np.float32)

    def col(j):
        k, nm, g, a, b, c = cfg[j]; s = lo[(nm, g)] if k == "joint" else a * lo[("POS", g)] + b * lo[("VEP", g)] + c * lo[("QTL", g)]; h, n = Q.hits(s); f = np.zeros(len(Q.st)); f[re] = h[rp] / np.maximum(n[re], 1); fol[:, j] = np.bincount(ui, f[Q.loc], len(U)) / np.maximum(den, 1); return np.where(Q.called >= 0, h[Q.called] / np.maximum(n[Q.loc], 1), 0.0), h, lp(h)
    store("l2g", P, U, ui, col, cfg, len(sl), sl[Q.st][test]); G = pd.DataFrame(cfg, columns=["kind", "features", "reg", "w_position", "w_variant_effect", "w_qtl"]); G.to_parquet(DST / "grid_l2g.parquet", index=False); np.savez_compressed(DST / "grid_l2g.npz", follow_QTL=fol, elig_QTL=den)


if __name__ == "__main__":
    {"cs2g": cs2g, "l2g": l2g}[sys.argv[1]]()
