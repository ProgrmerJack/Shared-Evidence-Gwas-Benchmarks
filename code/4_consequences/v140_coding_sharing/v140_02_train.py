"""v140_02 — does the published practice of training on genes named by coding evidence, with a coding feature, cost accuracy at loci and labels that do not rest on it? (Amendment 48)
Three published methods whose training tables are public. Every test gene's chromosome group is held out; ties are broken by the distance to the gene body; each labelled gene counts once.
 caldera  logistic regression on PoPS, distance, coding probability, number of genes; the authors' own training table (200 genes, taken from the released model file) and their own feature values at 22,244 loci (S1 Table).
 l2g26    Open Targets L2G 26.12: published training table, weights and hyperparameters (xgboost 3.4.1). Shared feature: the four variant-effect (VEP) features.
 flames   FLAMES' published training loci (1,181) with its SNP-to-gene features; MAGMA and CADD left out (not available at the test loci), GTEx without trait weights. Shared feature: VEP_max and its relative form.
Arms. PUB: published training. PUB_noC: the same without the coding feature(s). Equal-size series (same genes per arm, 1 to 5 loci per gene): PUBs (published table cut), NCs (published, training loci without a coding variant only), QTLs (labels from QTL colocalisation, which no model here may read: suffix _q = no QTL features), CODs (the
 gene that holds a coding variant of the locus itself: fully shared). l2g26, flames also: PUBnc (the published table without the loci that hold a coding variant: CALDERA's rule). caldera also: NAIVE and SAME (the 151 training genes whose coding signal is in S1 Table: trained at that coding signal, and at the authors' separate non-coding signal; both with a ridge penalty of 1 on standardised features, because the coding signals are perfectly separable), COV (the authors' version with gene covariates), QTLs.
Usage: v140_02_train.py <caldera|l2g26|flames> [--counts|--dry|--random]. Writes results/v140_coding_sharing/{cost,unit}_<method>. Run with .venv_xgb341.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v140_coding_sharing/ (F64); amendments named in its code: Amendment 48, Amendment 39, Amendment 35.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v127_selection_cost, v131_false_evidence, v132_training_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_gold_standards, Data/ot_l2g_model_26_12/metrics.json.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: P=10 .venv/bin/python code/4_consequences/v140_coding_sharing/v140_02_train.py caldera  (log logs/v140_02_caldera.log; runtime not recorded)
  Run: P=10 .venv/bin/python code/4_consequences/v140_coding_sharing/v140_02_train.py flames  (log logs/v140_02_flames.log; runtime not recorded)
  Run: P=10 .venv/bin/python code/4_consequences/v140_coding_sharing/v140_02_train.py l2g26  (log logs/v140_02_l2g26.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/33_v140/v140_02_train.py
End of reproduction notes.
"""
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v140_coding_sharing"; sys.path[:0] = [str(REPO / "code/4_consequences/v132_training_cost")]
import v132_03_train as T3  # noqa: E402  (match, credit)

M, CAP, NSEED, SEED0, MARGIN, NP, NG = 240, 5, 20, 801, 2.0, int(os.environ.get("V140_PROC", 12)), 8
TESTS = ["CRISPRI", "METAB", "MENDEL"]; SEP = ["BURDEN"]; QT = ["EQTL", "SQTL", "PQTL"]; G = {}
ARMS = {"caldera": ["PUB", "PUB_noC", "COV", "SAME", "SAME_noC", "NAIVE", "NAIVE_noC", "QTLs", "QTLs_noC"], "l2g26": ["PUB", "PUB_noC", "PUBnc", "PUBs", "PUBs_noC", "NCs", "PUBs_q", "PUBs_q_noC", "QTLs_q", "QTLs_q_noC", "CODs_q", "CODs_q_noC"], "flames": ["PUB", "PUB_noC", "PUBnc", "PUBs", "PUBs_noC", "NCs", "PUBs_q", "PUBs_q_noC", "QTLs_q", "QTLs_q_noC"]}
BOOT = {"caldera": 2000, "l2g26": 300, "flames": 400}


def word(lo, hi):
    """published practice against an alternative: positive = the published practice does worse"""
    return ("published practice costs accuracy" + (", below the margin" if hi < MARGIN else "")) if lo > 0 else "opposite" if hi < 0 else "no material cost" if hi < MARGIN else "undecided"


# ---------------------------------------------------------------------------------------------------------------- data
def groups(ch):
    t = pd.Series(ch).value_counts(); load = np.zeros(NG); g = {}
    for c, k in sorted(t.items(), key=lambda x: (-x[1], str(x[0]))):
        i = int(load.argmin()); g[c] = i; load[i] += k
    return g


def windows(genes):
    """Resampling unit: the 2 Mb window that holds the gene's start, so that neighbouring genes are drawn together (the second check of Amendment 39 used windows too). Genes without a position are their own unit."""
    if "win" not in G:
        sys.path[:0] = [str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
        from v100_10_b1_benchmarks import genes_pc
        g = genes_pc().drop_duplicates("gene"); G["win"] = dict(zip(g.gene, g.chrom.astype(str) + ":" + (g.tss // 2_000_000).astype(str)))
    return np.array([G["win"].get(x, x) for x in genes])


def finish(D, P):
    """P: label rows with type, gene, chrom, locus, hit, stratum. Adds genes x type units, clusters and groups."""
    sys.path[:0] = [str(REPO / "code/1_core/v105_v117_frozen_label_tests"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
    P = P.reset_index(drop=True); t = P.type.isin(TESTS + SEP); gm = groups(P[t].drop_duplicates(["type", "gene"]).chrom); P["group"] = P.chrom.map(gm).fillna(0).astype(int); P["cl"] = windows(P.gene); P["u"] = P.groupby(["type", "gene", "stratum"], sort=True).ngroup(); U = P.groupby("u").agg(type=("type", "first"), gene=("gene", "first"), stratum=("stratum", "first"), group=("group", "first"), n=("gene", "size"), cl=("cl", "first")).reset_index(drop=True)
    D.update(U=U, P=P, r_locus=P.locus.to_numpy(), r_hit=P.hit.to_numpy(), r_u=P.u.to_numpy(), gmap=gm, r_cl=P.cl.to_numpy()); return D


def load_caldera():
    d = pd.read_parquet(OUT / "caldera_loci.parquet"); R = pd.read_parquet(OUT / "caldera_labels.parquet"); d = d.sort_values(["locus", "ensgid"]).reset_index(drop=True); sl, start, n = np.unique(d.locus.to_numpy(str), return_index=True, return_counts=True); ix = pd.Index(d.locus + "|" + d.ensgid); k = d.n_genes.to_numpy(); X = np.column_stack([d.pops, -np.log10(d.dist + 1e3), d.coding, np.where(k < 2, np.log10(3.0), -np.log10(np.maximum(k, 2) - 1))]); S = {"no coding variant": "NC", "coding PIP up to 0.5": "SUB", "coding PIP above 0.5": "COD"}
    R = R[(R.chance <= .25) & (R.type != "CRISPRI")].replace({"type": {"CRISPRI_ANY": "CRISPRI"}}); mx = d.groupby("locus").coding.max(); Q = qtl_at_caldera(d); R = pd.concat([R[["locus", "type", "gene"]], Q], ignore_index=True); R["stratum"] = np.select([mx.loc[R.locus].to_numpy() == 0, mx.loc[R.locus].to_numpy() <= .5], ["NC", "SUB"], "COD"); R["chrom"] = R.locus.map(d.groupby("locus").chrom.first()); R["hit"] = ix.get_indexer(R.locus + "|" + R.gene); R["locus"] = pd.Index(sl).get_indexer(R.locus); R = R.drop_duplicates(["type", "locus"])
    D = finish({"X": X, "start": start, "n": n, "tb": d.dist.to_numpy(float), "sl": sl, "gene": d.ensgid.to_numpy(str)}, R); D["C"] = [2]; D["all"] = [0, 1, 2, 3]; D["noC"] = [0, 1, 3]
    T = pd.read_parquet(OUT / "caldera_train.parquet"); T["l"] = T.trait + "|" + T.region + "|" + T.cs_id.astype(int).astype(str); T = T.sort_values(["l", "ensgid"]).reset_index(drop=True); D["pub"] = table(T[["pops_glo", "dist_gene_glo", "coding_glo", "prior_n_genes_locus", "pLI_lt_0.1", "cds_bp_log10", "roadmap_bp_log10"]].to_numpy(float), T.causal.to_numpy(float), T.l, T.ensgid, T.chromosome.astype(int).astype(str), D["gmap"], T.groupby("l").coding_glo.transform("max").to_numpy())
    # the same trait-gene pairs at the coding signal that named the gene (coding probability above 0.5, one of the five strongest signals)
    c = T[T.causal == 1][["trait", "ensgid"]]; z = d[(d.coding > .5) & (d.cs <= 5)].merge(c, on=["trait", "ensgid"]).sort_values("cs").drop_duplicates(["trait", "ensgid"]); h = ix.get_indexer(z.locus + "|" + z.ensgid); l = pd.Index(sl).get_indexer(z.locus); i = np.concatenate([np.arange(start[a], start[a] + n[a]) for a in l]); y = np.isin(i, h).astype(float); D["naive"] = table(X[i], y, pd.Series(np.repeat(z.locus.to_numpy(str), n[l])), d.ensgid.iloc[i].reset_index(drop=True), d.chrom.iloc[i].reset_index(drop=True), D["gmap"], None); o = set(z.trait + z.ensgid); s = (T.trait + T.ensgid_c).isin(o).to_numpy(); S_ = T[s].reset_index(drop=True); D["same"] = table(S_[["pops_glo", "dist_gene_glo", "coding_glo", "prior_n_genes_locus"]].to_numpy(float), S_.causal.to_numpy(float), S_.l, S_.ensgid, S_.chromosome.astype(int).astype(str), D["gmap"], None); D["meta"] = {"training genes found at their coding signal": len(z), "of": len(c)}; return D


def qtl_at_caldera(d):
    """QTL-built labels (one gene called by eQTL, sQTL or pQTL colocalisation) of UK Biobank credible sets whose lead lies inside a CALDERA credible-set span."""
    f = OUT / "caldera_qtl.parquet"
    if f.exists():
        return pd.read_parquet(f)
    from pyliftover import LiftOver
    lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); P = pd.read_parquet(REPO / "results/v127_selection_cost/rows.parquet", columns=["studyLocusId", "chromosome", "position", "gene", "type"]); P = P[P.type.isin(QT)]; u = P.drop_duplicates(["chromosome", "position"]); m = {(c, p): (lambda r: r[0][1] if r else -1)(lo.convert_coordinate(f"chr{c}", int(p))) for c, p in zip(u.chromosome, u.position)}; P["p19"] = [m[k] for k in zip(P.chromosome, P.position)]; I = d.groupby("locus")[["chrom", "lo", "hi"]].first(); genes = d.groupby("locus").ensgid.agg(set); rows = []
    for (c, t), q in P.sort_values("p19").groupby(["chromosome", "type"]):
        p, g = q.p19.to_numpy(), q.gene.to_numpy(str)
        for i, a, b in zip(*(lambda s: (s.index, s.lo, s.hi))(I[I.chrom == str(c)])):
            x = set(g[np.searchsorted(p, a):np.searchsorted(p, b, side="right")]) & genes[i]
            if len(x) == 1:
                rows.append((i, t, x.pop()))
    o = pd.DataFrame(rows, columns=["locus", "type", "gene"]); o.to_parquet(f, index=False); return o


def table(X, y, locus, gene, chrom, gmap, cod, w=None):
    """A training table, loci contiguous. rows: loci with exactly one positive, by gene."""
    l, lu = pd.factorize(pd.Series(locus).reset_index(drop=True)); st = np.r_[0, np.nonzero(np.diff(l))[0] + 1]; n = np.diff(np.r_[st, len(l)]); g = np.array([gmap.get(str(c), -1) for c in chrom]); one = np.add.reduceat(y, st) == 1; h = np.array([a + int(np.argmax(y[a:a + b])) for a, b in zip(st, n)]); ge = np.asarray(gene).astype(str)
    c = np.zeros(len(st)) if cod is None else np.asarray(cod)[st]; r = np.nonzero(one)[0]; gu, gi = np.unique(ge[h[r]], return_inverse=True); return {"X": X, "y": y, "group": g, "start": st, "n": n, "hit": h, "lgroup": g[st], "lgene": ge[h], "one": one, "coding": c, "bygene": [r[gi == k] for k in range(len(gu))], "genes": gu, "w": np.ones(len(y)) if w is None else w}


def load_l2g26():
    z = np.load(OUT / "l2g26.npz", allow_pickle=False); U = pd.read_parquet(OUT / "l2g26_units.parquet"); D = {k: z[k] for k in ("X", "start", "n", "tb", "sl", "gene")}; P = pd.DataFrame({"type": U.type.to_numpy()[z["r_u"]], "gene": U.gene.to_numpy()[z["r_u"]], "locus": z["r_locus"], "hit": z["r_hit"], "stratum": np.where(z["r_coding"], "COD", "NC")}); R = pd.read_parquet(REPO / "results/v132_training_cost/rows.parquet", columns=["studyLocusId", "chromosome"]).drop_duplicates("studyLocusId"); C = pd.read_parquet(REPO / "results/v127_selection_cost/rows.parquet", columns=["studyLocusId", "chromosome"]).drop_duplicates("studyLocusId"); ch = pd.concat([R, C]).drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome.astype(str); P["chrom"] = ch.loc[z["sl"][z["r_locus"]]].to_numpy(); D = finish(D, P); f = [str(x) for x in z["feats"]]; D["C"] = [i for i, x in enumerate(f) if x.startswith("vep")]; q = [i for i, x in enumerate(f) if "Qtl" in x]; a = range(len(f)); D["all"] = list(a); D["noC"] = [i for i in a if i not in D["C"]]; D["q"] = [i for i in a if i not in q]; D["q_noC"] = [i for i in a if i not in q + D["C"]]
    t = np.load(OUT / "l2g26_train.npz", allow_pickle=False); cod = np.load(OUT / "l2g26_train_coding.npz", allow_pickle=False)["coding"]; l = np.repeat(np.arange(len(t["start"])), t["n"]); inv = {}
    for c, g in pd.read_parquet(OUT / "l2g26_units.parquet")[["gene", "group"]].drop_duplicates("gene").itertuples(index=False):
        inv[c] = g
    chrom = np.load(OUT / "l2g26_train_coding.npz", allow_pickle=False)["chrom"]; D["pub"] = table(t["X"], t["y"].astype(float), pd.Series(l), t["gene"], chrom[l], D["gmap"], cod[l].astype(float), t["w"]); D["feats"] = f; D["hp"] = json.load(open(REPO / "Data/ot_l2g_model_26_12/metrics.json"))["hyperparameters"]; return D


def load_flames():
    z = np.load(REPO / "results/v132_training_cost/data_flames.npz", allow_pickle=False); U = pd.read_parquet(REPO / "results/v132_training_cost/units_flames.parquet"); f = [str(x) for x in z["feats"]]; R = pd.read_parquet(REPO / "results/v132_training_cost/rows.parquet", columns=["studyLocusId", "chromosome", "coding_in_set"]).drop_duplicates("studyLocusId").set_index("studyLocusId"); s = z["sl"][z["r_locus"]]; P = pd.DataFrame({"type": U.type.to_numpy()[z["r_u"]], "gene": U.gene.to_numpy()[z["r_u"]], "locus": z["r_locus"], "hit": z["r_hit"], "stratum": np.where(R.coding_in_set.loc[s].to_numpy(bool), "COD", "NC"), "chrom": R.chromosome.loc[s].astype(str).to_numpy()}); P = P[P.hit >= 0]
    D = finish({"X": z["X"].astype(float), "start": z["start"], "n": z["n"], "tb": z["tb"], "sl": z["sl"], "gene": z["gene"]}, P); a = range(len(f)); D["C"] = [i for i, x in enumerate(f) if "VEP" in x]; q = [i for i, x in enumerate(f) if "QTL" in x or "eQTLgen" in x]; D["all"] = list(a); D["noC"] = [i for i in a if i not in D["C"]]; D["q"] = [i for i in a if i not in q]; D["q_noC"] = [i for i in a if i not in q + D["C"]]; T = pd.read_csv(REPO / "Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv", low_memory=False); T = T[T.type == "protein_coding"].fillna(0).sort_values(["filename", "ensg"]).reset_index(drop=True); col = {x: x.replace("CLPP_GTEX_tissue_weighted_eQTL_sum", "CLPP_GTEX_eQTL_sum") for x in f}; D["pub"] = table(T[[col[x] for x in f]].to_numpy(float), T.TP.to_numpy(float), T.filename, T.ensg, T.chr.astype(int).astype(str), D["gmap"], (T.groupby("filename").VEP_max.transform("max") >= .3).to_numpy(float)); D["feats"] = f; return D


# ---------------------------------------------------------------------------------------------------------------- models
def logit(X, y, w, ridge=False):
    """Maximum likelihood, as R's glm; ridge: penalty 1 on standardised features."""
    A = np.column_stack([np.ones(len(X)), X]); b = np.zeros(A.shape[1]); L = np.diag(np.r_[0.0, np.average((X - np.average(X, 0, w)) ** 2, 0, w)]) if ridge else np.zeros((A.shape[1],) * 2)
    for _ in range(60):
        e = np.clip(A @ b, -30, 30); p = 1 / (1 + np.exp(-e)); v = np.maximum(p * (1 - p), 1e-9) * w; s = np.linalg.solve(A.T @ (A * v[:, None]) + L + 1e-9 * np.eye(len(b)), A.T @ (w * (y - p)) - L @ b); b = b + np.clip(s, -5, 5)
        if np.abs(s).max() < 1e-8:
            break
    return b


def fit_score(kind, D, X, y, w, Z, seed, eq):  # eq: ridge (caldera NAIVE and SAME)
    if kind == "caldera":
        b = logit(X, y, w, eq); return b[0] + Z @ b[1:1 + Z.shape[1]], b
    import xgboost as xgb
    if kind == "l2g26":
        m = xgb.XGBClassifier(**{**D["hp"], "random_state": seed}, n_jobs=1).fit(X, y.astype(int), sample_weight=w)
    else:
        m = xgb.XGBClassifier(objective="binary:logistic", n_estimators=55, learning_rate=.1, max_depth=4, min_child_weight=4, colsample_bytree=.8, random_state=seed, n_jobs=1).fit(X, y.astype(int), sample_weight=w)
    return m.predict_proba(Z)[:, 1], None


def take(D, arm, g, w, rng, size):
    """Training rows (matrix, labels, weights) of an arm, without chromosome group g. w: multiplicity per training gene {gene: copies} in a bootstrap replicate, None for the point estimate. size: (genes, loci per gene) shared by the equal-size arms."""
    a = arm.split("_")[0]; cov = a == "COV"
    if a in ("PUB", "PUBnc", "COV", "NAIVE", "SAME"):
        t = D[{"NAIVE": "naive", "SAME": "same"}.get(a, "pub")]; k = t["group"] != g; v = t["w"].copy(); k = k & (np.repeat(t["coding"], t["n"]) == 0) if a == "PUBnc" else k
        if w is not None:
            v = v * np.repeat(np.array([w(x) for x in t["lgene"]], float), t["n"]); k &= v > 0
        return t["X"][k][:, :(7 if cov else t["X"].shape[1])], t["y"][k], v[k]
    if a in ("PUBs", "NCs"):
        t = D["pub"]; ok = [[r for r in x if t["lgroup"][r] != g and (a == "PUBs" or t["coding"][r] == 0)] for x in t["bygene"]]; nr = np.array([len(x) for x in ok]); pool = np.nonzero(nr > 0)[0]; names = t["genes"]; src = (t["X"], t["start"], t["n"], t["hit"], None)
    else:
        ty = QT if a == "QTLs" else ["CODING_OWN"]; key = (a, g)
        if key not in D.setdefault("cache", {}):
            U = D["U"]; r = np.nonzero(np.isin(D["P"].type, ty) & (D["P"].group != g))[0]; x = (D["P"].type + D["P"].gene).to_numpy()[r]; gu, gi = np.unique(x, return_inverse=True); o = np.argsort(gi, kind="stable"); D["cache"][key] = (np.split(r[o], np.cumsum(np.bincount(gi))[:-1]), D["P"].gene.to_numpy()[r[o]][np.r_[0, np.cumsum(np.bincount(gi))[:-1]]])
        ok, names = D["cache"][key]; nr = np.array([len(x) for x in ok]); pool = np.arange(len(ok)); src = (D["X"], D["start"], D["n"], D["r_hit"], D["r_locus"])
    if w is not None:
        pool = np.repeat(pool, [w(names[i]) for i in pool])
    c = size; u = T3.match(rng, pool, np.minimum(nr, CAP), c); rows = np.concatenate([rng.permutation(ok[i])[:b] for i, b in zip(u, c)]).astype(int); X, st, n, hit, loc = src; l = rows if loc is None else loc[rows]; h = hit[rows]; i = np.concatenate([np.arange(st[x], st[x] + n[x]) for x in l]); y = np.zeros(len(i)); y[np.cumsum(n[l]) - n[l] + (h - st[l])] = 1; return X[i], y, np.ones(len(i))


def sizes(D, g, rng, w):
    """Numbers of loci per gene, copied by every equal-size arm: those of the smallest pool (published loci without a coding variant), at most M genes."""
    t = D["pub"]; nr = np.array([min(CAP, sum(t["lgroup"][r] != g and t["coding"][r] == 0 for r in x)) for x in t["bygene"]]); k = np.nonzero(nr > 0)[0]; k = k if w is None else np.repeat(k, [w(t["genes"][i]) for i in k]); return nr[rng.permutation(k)[:M]]


FULL = ("PUB", "PUBnc", "COV", "NAIVE", "SAME")


def job(a):
    kind, arms, seed, r = a; D = G["D"]; rng = np.random.default_rng([seed, r + 1, 48]); U = D["U"]; nu = len(U); C = np.zeros((len(arms), nu), np.float32); tie = np.zeros((len(arms), 2)); named = {}; w = None; B = {}
    if r >= 0:
        m = np.random.default_rng([48, r]); cp = {}; w = lambda g: cp.setdefault(G["win"].get(g, g), int(G["wg"][r].get(G["win"].get(g, g), 0)) if G["win"].get(g, g) in G["wg"][r] else int(m.poisson(1)))  # noqa: E731
    for g in range(NG):
        tu = np.nonzero(U.type.isin(TESTS + SEP).to_numpy() & (U.group == g).to_numpy())[0]; te = np.nonzero(np.isin(D["r_u"], tu))[0]; l = D["r_locus"][te]; zi = np.concatenate([np.arange(D["start"][x], D["start"][x] + D["n"][x]) for x in l]); size = sizes(D, g, rng, w)
        for i, arm in enumerate(arms):
            if r >= 0 and arm.split("_")[0] in FULL:  # training fixed by publication: the point value is used for every replicate
                continue
            p = arm.split("_"); key = "_".join(p[1:]) or "all"; f = D[key]; X, y, v = take(D, arm, g, w, rng, size); Zt = D["X"][zi]; f2 = f + [4, 5, 6] if p[0] == "COV" else f; s, b = fit_score(kind, D, X[:, f2], y, v, Zt[:, f], seed, p[0] in ("NAIVE", "SAME")); c, t, nm = T3.credit(D, l, D["eval_hit"][te] if "eval_hit" in D else D["r_hit"][te], s); C[i] += np.bincount(D["r_u"][te], c, nu); tie[i] += [t.sum(), len(t)]
            if b is not None:
                B.setdefault(arm, []).append(b[:5] if len(f) == 4 else b[:4])
            if G.get("keep"):
                named.setdefault(arm, {}).update(zip(te.tolist(), nm.tolist()))
    return (seed, r), C / U.n.to_numpy(np.float32), tie[:, 0] / tie[:, 1], named, {k: np.mean(v, 0).tolist() for k, v in B.items()}


# first minus second; positive = the published practice (second) does worse
CON = {"published against the same without the coding feature": ("PUB_noC", "PUB"), "published against the published table without its coding loci": ("PUBnc", "PUB"), "published against QTL-built labels, equal size": ("QTLs_q", "PUBs_q"), "published against QTL-built labels, equal size (caldera)": ("QTLs", "PUB"), "published against its loci without a coding variant, equal size": ("NCs", "PUBs"), "published against the version with gene covariates": ("COV", "PUB"), "REMEDY: naive training (coding signal itself) against the authors' design": ("SAME", "NAIVE"), "naive: part due to the coding feature": ("NAIVE_noC", "NAIVE"), "fully shared coding labels against QTL-built labels": ("QTLs_q", "CODs_q"), "fully shared: part due to the coding feature": ("CODs_q_noC", "CODs_q"), "equal size, published without the coding feature": ("PUBs_noC", "PUBs")}
SETS = {"NONCODING": (TESTS, ["NC"]), "NONCODING with burden": (TESTS + SEP, ["NC"]), "NONCODING, authors' definition (PIP up to 0.5)": (TESTS, ["NC", "SUB"]), "SUBTHRESHOLD": (TESTS, ["SUB"]), "CODING": (TESTS, ["COD"]), "burden, noncoding": (SEP, ["NC"]), "burden, subthreshold": (SEP, ["SUB"]), "burden, coding": (SEP, ["COD"]), **{f"{t}, noncoding": ([t], ["NC"]) for t in TESTS}, "ALL LOCI": (TESTS, ["NC", "SUB", "COD"])}


def summarise(U, arms, E, BB, wb, tie):
    P = E.mean(0); A = {a: i for i, a in enumerate(arms)}; n = U.n.to_numpy(float); res = {"tied_loci_pct": dict(zip(arms, (100 * tie).round(2).tolist())), "sets": {}}
    for s, (ty, st) in SETS.items():
        k = np.nonzero(U.type.isin(ty).to_numpy() & U.stratum.isin(st).to_numpy())[0]
        if len(k) < 5:
            continue
        o = res["sets"][s] = {"genes": len(k), "loci": int(n[k].sum()), "clusters": int(U.cl.iloc[k].nunique())}
        for v, wt in (("genes_once", np.ones(len(k))), ("rows_once", n[k])):
            p = 100 * (P[:, k] * wt).sum(1) / wt.sum(); z = wb[:, k] * wt; b = 100 * np.einsum("rau,ru->ra", BB[:, :, k], z) / np.maximum(z.sum(1), 1e-9)[:, None]; q = o[v] = {"accuracy": dict(zip(arms, p.tolist())), "contrasts": {}}
            for c, (x, y) in CON.items():
                if x in A and y in A:
                    d = b[:, A[x]] - b[:, A[y]]; ci = [float(t) for t in np.percentile(d, [2.5, 97.5])]; q["contrasts"][c] = {"est": float(p[A[x]] - p[A[y]]), "ci95": ci, "sd": float(d.std(ddof=1)), "word": word(*ci)}
    return res


def rnd(a):
    """Real training, scored on a random candidate of each noncoding test locus. No real test label is used."""
    kind, arms, q = a; D = G["D"]; r = np.random.default_rng(70 + q); D["eval_hit"] = D["start"][D["r_locus"]] + r.integers(0, D["n"][D["r_locus"]]); C = job((kind, arms, SEED0 + 100 + q, -1))[1]; k = D["U"].type.isin(TESTS).to_numpy() & (D["U"].stratum == "NC").to_numpy(); p = 100 * C[:, k].mean(1); return [float(p[arms.index(a)] - p[arms.index(b)]) for a, b in CON.values() if a in arms and b in arms]


def main():
    kind = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else ""; D = G["D"] = {"caldera": load_caldera, "l2g26": load_l2g26, "flames": load_flames}[kind](); U = D["U"]; arms = ARMS[kind]; R = BOOT[kind]; t = D["pub"]; print(kind, "published training loci", len(t["start"]), "genes", len(set(t["lgene"])), "loci with a coding variant", round(float((t["coding"] > 0).mean()), 3), D.get("meta", ""), flush=True)
    ns = 1 if kind == "caldera" else NSEED
    if mode == "--counts":
        G["keep"] = True; G["wg"] = None
        with mp.get_context("fork").Pool(NP) as p:
            z = p.map(job, [(kind, arms, SEED0 + s, -1) for s in range(1 if kind == "caldera" else 5)], chunksize=1)
        ru = D["r_u"]; o = {}; print(U[U.type.isin(TESTS + SEP)].groupby(["type", "stratum"]).agg(genes=("n", "size"), loci=("n", "sum")).to_string())
        for s, (ty, st) in SETS.items():
            k = U.type.isin(ty).to_numpy() & U.stratum.isin(st).to_numpy()
            if k.sum() < 5:
                continue
            x = U[k].groupby("cl").size(); eff = float(x.sum() ** 2 / (x ** 2).sum()); o[s] = {"genes": int(k.sum()), "effective": round(eff, 1)}
            for c, (a, b) in CON.items():
                if a in arms and b in arms:
                    d = np.mean([np.bincount(ru[list(v[3][a])], [v[3][a][i] != v[3][b][i] for i in v[3][a]], len(U)) / U.n for v in z], 0); q = 100 * float(d[k].mean()); o[s][c] = {"differ_pct": round(q, 1), "half_width_worst": round(196 * np.sqrt(q / 100 / eff), 1)}
        o["tied_pct"] = dict(zip(arms, (100 * np.mean([v[2] for v in z], 0)).round(2).tolist())); o["coefficients"] = z[0][4]; json.dump(o, open(OUT / f"counts_{kind}.json", "w"), indent=1); print(json.dumps(o, indent=1)); return
    if mode == "--random":
        with mp.get_context("fork").Pool(NP, maxtasksperchild=2) as p:
            o = p.map(rnd, [(kind, arms, q) for q in range(40 if kind == "caldera" else 24)], chunksize=1)
        o = np.array(o); print(kind, "random labels, mean (SE):", {c: (round(m, 2), round(s, 2)) for c, m, s in zip([c for c, (a, b) in CON.items() if a in arms and b in arms], o.mean(0), o.std(0, ddof=1) / len(o) ** .5)}); return
    rng = np.random.default_rng(20261481); names = sorted(set(U.cl)); wm = np.array([np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(R)]); gi = pd.Index(names).get_indexer(U.cl); wb = wm[:, gi]; G["wg"] = [dict(zip(names, map(int, x))) for x in wm]; tasks = [(kind, arms, SEED0 + s, -1) for s in range(ns)] + [(kind, arms, SEED0 + 50 + r % 20, r) for r in range(R)]; E = np.zeros((ns, len(arms), len(U)), np.float32); BB = np.zeros((R, len(arms), len(U)), np.float32); tie = np.zeros(len(arms)); t0 = time.time(); co = None
    with mp.get_context("fork").Pool(NP, maxtasksperchild=6) as p:
        for i, ((s, r), c, ti, _, b) in enumerate(p.imap_unordered(job, tasks, chunksize=1)):
            if r < 0:
                E[s - SEED0] = c; tie += ti / ns; co = b or co
            else:
                BB[r] = c
            if i % 50 == 49:
                print(kind, i + 1, "of", len(tasks), round(time.time() - t0), "s", flush=True)
    for i, a in enumerate(arms):  # full-size arms: training fixed by publication, so the replicate value is the point value
        if a.split("_")[0] in FULL:
            BB[:, i] = E[:, i].mean(0)
    res = summarise(U, arms, E, BB, wb, tie); json.dump({"method": kind, "seeds": ns, "boot": R, "M": M, "coefficients_mean_over_groups": co, "meta": D.get("meta"), "script_sha256": hashlib.sha256(G["src"]).hexdigest(), "results": res}, open(OUT / f"cost_{kind}.json", "w"), indent=1); np.savez_compressed(OUT / f"unit_{kind}.npz", E=E, arms=np.array(arms)); print("finished", kind)


if __name__ == "__main__":
    G["src"] = Path(__file__).read_bytes(); main()
