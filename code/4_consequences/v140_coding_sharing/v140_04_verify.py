"""v140_04 — separate recomputation of Amendment 48, written after the registration and before its outcomes were read for L2G and the FLAMES feature set. Shares with the test only the frozen label file, the authors' published tables and the gene positions; own feature assembly from the published files, own logistic solver (scipy), own xgboost interface (xgb.train), own chromosome split (7 groups, other assignment), own tie rule implementation, own draws and own bootstrap.
Usage: v140_04_verify.py <caldera|l2g26>. Writes results/v140_coding_sharing/verify_<method>.json. Run with .venv_xgb341.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v140_coding_sharing/ (F64); amendments named in its code: Amendment 48, Amendment 39, Amendment 35.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v127_selection_cost, v132_training_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_gold_standards, Data/ot_l2g_model_26_12/metrics.json.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v140_coding_sharing/v140_04_verify.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/33_v140/v140_04_verify.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v140_coding_sharing"; M, CAP, NB = 240, 5, 400
TESTS = ["CRISPRI", "METAB", "MENDEL"]; QT = ["EQTL", "SQTL", "PQTL"]


def split(ch, n=7):
    """Own grouping: chromosomes in order of number, dealt round robin (not the test's load balance)."""
    u = sorted(set(map(str, ch))); return {c: i % n for i, c in enumerate(u)}


def windows():
    sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline")); from v100_10_b1_benchmarks import genes_pc
    g = genes_pc().drop_duplicates("gene"); return dict(zip(g.gene, g.chrom.astype(str) + "_" + (g.start // 2_000_000).astype(str))), dict(zip(g.gene, zip(g.chrom.astype(str), g.start, g.end)))


def fit_logit(X, y, w):
    from scipy.optimize import minimize
    A = np.column_stack([np.ones(len(X)), X])

    def f(b):
        z = A @ b; p = -np.logaddexp(0, -z); q = -np.logaddexp(0, z); return -float(w @ (y * p + (1 - y) * q)), -A.T @ (w * (y - 1 / (1 + np.exp(-z))))
    return minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500, "ftol": 1e-14}).x


def top(score, locus, tb):
    """Named row per locus: highest score, ties by distance to the gene body then the TSS."""
    d = pd.DataFrame({"l": locus, "s": -np.asarray(score), "t": tb}).sort_values(["l", "s", "t"], kind="stable"); return d.groupby("l", sort=True).head(1).index.to_numpy(), d.l.unique()


def boot(vals, win, nb=NB, seed=99):
    """vals: dict arm -> per-gene 0/1. Resamples 2 Mb windows."""
    u, inv = np.unique(win, return_inverse=True); rng = np.random.default_rng(seed); W = np.array([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv] for _ in range(nb)]); return {k: (100 * (W @ np.asarray(v)) / W.sum(1)) for k, v in vals.items()}


def caldera():
    d = pd.read_parquet(OUT / "caldera_loci.parquet"); R = pd.read_parquet(OUT / "caldera_labels.parquet"); T = pd.read_parquet(OUT / "caldera_train.parquet"); wmap, pos = windows()
    f = lambda q: np.column_stack([q.pops, -np.log10(q.dist + 1e3), q.coding, np.where(q.n_genes < 2, np.log10(3.0), -np.log10(np.maximum(q.n_genes, 2) - 1))])  # noqa: E731
    X = f(d); tb = np.array([1e8 * (lambda t: 0 if t is None else t)(None) for _ in range(0)]) if False else d.dist.to_numpy(float)
    gm = split(d.chrom); R = R[(R.chance <= .25) & (R.type != "CRISPRI")].replace({"type": {"CRISPRI_ANY": "CRISPRI"}}); R = pd.concat([R[["locus", "type", "gene"]], pd.read_parquet(OUT / "caldera_qtl.parquet")], ignore_index=True).drop_duplicates(["type", "locus"])
    mx = d.groupby("locus").coding.max(); R["stratum"] = np.select([mx.loc[R.locus].to_numpy() == 0, mx.loc[R.locus].to_numpy() <= .5], ["NC", "SUB"], "COD"); R["chrom"] = R.locus.map(d.groupby("locus").chrom.first()); R["group"] = R.chrom.map(gm).fillna(0).astype(int); R["win"] = R.gene.map(wmap).fillna(R.gene)
    ix = pd.Series(np.arange(len(d)), index=pd.MultiIndex.from_arrays([d.locus, d.ensgid])); R["hit"] = ix.reindex(pd.MultiIndex.from_arrays([R.locus, R.gene])).fillna(-1).astype(int).to_numpy(); R = R[R.hit >= 0]
    Tl = T.trait + "|" + T.region + "|" + T.cs_id.astype(int).astype(str); tX = T[["pops_glo", "dist_gene_glo", "coding_glo", "prior_n_genes_locus"]].to_numpy(float); ty = T.causal.to_numpy(float); tg = T.chromosome.astype(int).astype(str).map(gm).to_numpy(); tgene = T.ensgid.to_numpy(str); cod = T.groupby(Tl).coding_glo.transform("max").to_numpy()
    byg = {g: np.nonzero((tgene == g) & (ty == 1))[0] for g in set(tgene[ty == 1])}; out = {}
    for s in ("NC", "SUB", "COD"):
        for ty_ in (TESTS, TESTS + ["BURDEN"]):
            q = R[R.type.isin(ty_) & (R.stratum == s)]
            if len(q) < 5:
                continue
            res = {a: np.zeros(len(q)) for a in ("PUB", "PUB_noC", "QTLs")}; qq = q.reset_index(drop=True)
            for g in sorted(set(q.group)):
                k = np.nonzero((qq.group == g).to_numpy())[0]; rows = qq.hit.to_numpy()[k]; L = d.locus.to_numpy()[rows]; cand = np.nonzero(d.locus.isin(set(L)).to_numpy())[0]; cl = d.locus.to_numpy()[cand]
                for arm, col in (("PUB", [0, 1, 2, 3]), ("PUB_noC", [0, 1, 3])):
                    t = tg != g; b = fit_logit(tX[t][:, col], ty[t], np.ones(int(t.sum()))); w, lu = top(b[0] + X[cand][:, col] @ b[1:], cl, tb[cand]); nm = dict(zip(lu, cand[w])); res[arm][k] = [nm.get(l_, -1) == r for l_, r in zip(L, rows)]
                # equal size: the published loci of other groups, against QTL-built labels of other groups, same genes and loci per gene
                rng = np.random.default_rng([7, g]); pool = [x for x in byg.items() if tg[x[1]].min() != g]; pick = rng.permutation(len(pool))[:M]; c = [min(CAP, len(pool[i][1])) for i in pick]
                Q = R[R.type.isin(QT) & (R.group != g)]; qby = {k_: v.to_numpy() for k_, v in Q.groupby("gene").groups.items()}; keys = sorted(qby); sel = rng.permutation(len(keys))[:len(pick)]
                r2 = np.concatenate([R.hit.to_numpy()[qby[keys[i]]][:min(CAP, len(qby[keys[i]]))] for i in sel]); l2 = d.locus.to_numpy()[r2]; i2 = np.nonzero(d.locus.isin(set(l2)).to_numpy())[0]; yy = np.isin(i2, r2).astype(float); b = fit_logit(X[i2], yy, np.ones(len(i2))); w, lu = top(b[0] + X[cand] @ b[1:], cl, tb[cand]); nm = dict(zip(lu, cand[w])); res["QTLs"][k] = [nm.get(l_, -1) == r for l_, r in zip(L, rows)]
            gi = qq.groupby(["type", "gene"], sort=True).ngroup().to_numpy(); res = {a: pd.Series(v).groupby(gi).mean().to_numpy() for a, v in res.items()}; wi = pd.Series(qq.win.to_numpy()).groupby(gi).first().to_numpy(); B = boot(res, wi); nm2 = "with burden" if "BURDEN" in ty_ else "tests only"
            out[f"{s} {nm2}"] = {"genes": len(res["PUB"]), "accuracy": {a: 100 * float(np.mean(v)) for a, v in res.items()}, "published against the same without the coding feature": ci(B["PUB_noC"] - B["PUB"], 100 * float(np.mean(res["PUB_noC"]) - np.mean(res["PUB"]))), "published against QTL-built labels, equal size (caldera)": ci(B["QTLs"] - B["PUB"], 100 * float(np.mean(res["QTLs"]) - np.mean(res["PUB"])))}
    return out


def ci(b, e):
    return {"est": e, "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])]}


def l2g26():
    import xgboost as xgb
    z = np.load(OUT / "l2g26.npz", allow_pickle=False); U = pd.read_parquet(OUT / "l2g26_units.parquet"); t = np.load(OUT / "l2g26_train.npz", allow_pickle=False); cod = np.load(OUT / "l2g26_train_coding.npz", allow_pickle=False); hp = json.load(open(REPO / "Data/ot_l2g_model_26_12/metrics.json"))["hyperparameters"]; wmap, _ = windows()
    gm = split(cod["chrom"]); lg = np.array([gm[str(c)] for c in cod["chrom"]]); tl = np.repeat(np.arange(len(t["start"])), t["n"]); ty = U.type.to_numpy()[z["r_u"]]; gene = U.gene.to_numpy()[z["r_u"]]; sl = z["sl"][z["r_locus"]]
    R = pd.read_parquet(REPO / "results/v132_training_cost/rows.parquet", columns=["studyLocusId", "chromosome"]).drop_duplicates("studyLocusId"); C = pd.read_parquet(REPO / "results/v127_selection_cost/rows.parquet", columns=["studyLocusId", "chromosome"]).drop_duplicates("studyLocusId"); ch = pd.concat([R, C]).drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome.astype(str)
    P = pd.DataFrame({"type": ty, "gene": gene, "locus": z["r_locus"], "hit": z["r_hit"], "stratum": np.where(z["r_coding"], "COD", "NC"), "chrom": ch.loc[sl].to_numpy()}); P["group"] = P.chrom.map(gm).fillna(0).astype(int); P["win"] = P.gene.map(wmap).fillna(P.gene); X = z["X"]; tb = z["tb"]; loc = z["r_locus"]
    byg = {g: np.nonzero((t["gene"] == g) & (t["y"] == 1))[0] for g in set(t["gene"][t["y"] == 1])}; feats = [str(x) for x in z["feats"]]; cols = {"all": list(range(len(feats))), "noC": [i for i, x in enumerate(feats) if not x.startswith("vep")]}
    par = {k: v for k, v in hp.items() if k not in ("n_estimators", "random_state")}; par["seed"] = 777; nr = int(hp["n_estimators"]); res = {a: np.zeros(len(P)) for a in ("PUBs", "NCs", "PUB", "PUB_noC")}
    for g in sorted(set(P.group)):
        k = np.nonzero((P.group == g).to_numpy())[0]; rows = P.hit.to_numpy()[k]; L = P.locus.to_numpy()[k]; cand = np.nonzero(np.isin(np.repeat(np.arange(len(z["start"])), z["n"]), np.unique(L)))[0]; cl = np.repeat(np.arange(len(z["start"])), z["n"])[cand]; rng = np.random.default_rng([8, int(g)])
        pool = {a: [x for x in byg.items() if lg[tl[x[1]]].min() != g and (a == "PUBs" or cod["coding"][tl[x[1]]].max() == 0)] for a in ("PUBs", "NCs")}; pick = rng.permutation(len(pool["NCs"]))[:M]; c0 = [min(CAP, len(pool["NCs"][i][1])) for i in pick]
        for a in ("PUBs", "NCs"):
            p = pool[a]; s = rng.permutation(len(p))[:len(c0)]; r2 = np.concatenate([p[i][1][:min(n, len(p[i][1]))] for i, n in zip(s, c0)]); i2 = np.nonzero(np.isin(tl, np.unique(tl[r2])))[0]; yy = np.isin(i2, r2).astype(float); m = xgb.train(par, xgb.DMatrix(t["X"][i2], yy, weight=t["w"][i2]), nr); w, lu = top(m.predict(xgb.DMatrix(X[cand])), cl, tb[cand]); nm = dict(zip(lu, cand[w])); res[a][k] = [nm.get(l_, -1) == r for l_, r in zip(L, rows)]
        for a, col in (("PUB", "all"), ("PUB_noC", "noC")):
            i2 = np.nonzero(lg[tl] != g)[0]; m = xgb.train(par, xgb.DMatrix(t["X"][i2][:, cols[col]], t["y"][i2].astype(float), weight=t["w"][i2]), nr); w, lu = top(m.predict(xgb.DMatrix(X[cand][:, cols[col]])), cl, tb[cand]); nm = dict(zip(lu, cand[w])); res[a][k] = [nm.get(l_, -1) == r for l_, r in zip(L, rows)]
        print("group", g, "done", flush=True)
    out = {}
    for s in ("NC", "COD"):
        for tt in (TESTS, TESTS + ["BURDEN"]):
            k = np.nonzero(P.type.isin(tt).to_numpy() & (P.stratum == s).to_numpy())[0]; g = P.groupby(["type", "gene"], sort=True).ngroup().to_numpy()[k]; v = {a: pd.Series(res[a][k]).groupby(g).mean().to_numpy() for a in res}; wi = pd.Series(P.win.to_numpy()[k]).groupby(g).first().to_numpy(); B = boot(v, wi)
            out[f"{s} {'with burden' if 'BURDEN' in tt else 'tests only'}"] = {"genes": len(v["PUB"]), "accuracy": {a: 100 * float(np.mean(x)) for a, x in v.items()}, "PRIMARY: published against its loci without a coding variant, equal size": ci(B["NCs"] - B["PUBs"], 100 * float(v["NCs"].mean() - v["PUBs"].mean())), "published against the same without the coding feature": ci(B["PUB_noC"] - B["PUB"], 100 * float(v["PUB_noC"].mean() - v["PUB"].mean()))}
    return out


# ------------------------------------------------------------------------------------------------ CALDERA remedy pair
# Added 2026-12-17 after Note 48a, POST HOC (Note 48b): the pair SAME (the authors' separate non-coding training credible set)
# against NAIVE (the coding credible set that named the gene), on the same 151 trait-gene pairs, recomputed by code that shares
# nothing with v140_02 beyond the published tables and the frozen label file. Adds both arms matched pair by pair on the number of
# candidates and the distance profile of the negatives (the larger side trimmed to the smaller, nearest log distance first), a subset where SAME's positive is also the nearest gene, the arms without
# the coding feature, three ridge strengths, five chromosome splits, and intervals that redraw training pairs and test genes together
# by 2 Mb window.
RC = {"all": [0, 1, 2, 3], "noC": [0, 1, 3]}
RARMS = {"SAME": ("same", "all", "all", 1.0), "NAIVE": ("naive", "all", "all", 1.0), "SAMEm": ("samem", "all", "all", 1.0), "NAIVEm": ("naivem", "all", "all", 1.0), "SAMEm_noC": ("samem", "all", "noC", 1.0), "NAIVEm_noC": ("naivem", "all", "noC", 1.0), "NAIVE_noC": ("naive", "all", "noC", 1.0),
         "SAMEm_P1": ("samem", "near", "all", 1.0), "NAIVEm_P1": ("naivem", "near", "all", 1.0), "SAME_l0.1": ("same", "all", "all", 0.1), "NAIVE_l0.1": ("naive", "all", "all", 0.1), "SAME_l10": ("same", "all", "all", 10.0), "NAIVE_l10": ("naive", "all", "all", 10.0)}
# positive = training at the coding signal itself (second) does worse
RCON = {"pair as run (all candidates)": ("SAME", "NAIVE"), "MATCHED: candidates and negative distances matched": ("SAMEm", "NAIVEm"), "authors' design against the matched naive arm": ("SAME", "NAIVEm"), "matched, both without the coding feature": ("SAMEm_noC", "NAIVEm_noC"), "naive: part due to the coding feature": ("NAIVE_noC", "NAIVE"),
        "matched, pairs whose authors' positive is also the nearest gene": ("SAMEm_P1", "NAIVEm_P1"), "ridge 0.1": ("SAME_l0.1", "NAIVE_l0.1"), "ridge 10": ("SAME_l10", "NAIVE_l10")}
RSETS = {"NONCODING": (TESTS, ["NC"]), "NONCODING with burden": (TESTS + ["BURDEN"], ["NC"]), "NONCODING, authors' definition (PIP up to 0.5)": (TESTS, ["NC", "SUB"]), "SUBTHRESHOLD": (TESTS, ["SUB"]), "CODING": (TESTS, ["COD"]), **{f"{t}, noncoding": ([t], ["NC"]) for t in TESTS + ["BURDEN"]}, **{f"{t}, all loci": ([t], ["NC", "SUB", "COD"]) for t in TESTS + ["BURDEN"]}}


def rword(lo, hi):
    return ("sharing at the training locus costs accuracy" + (", below the margin" if hi < 2 else "")) if lo > 0 else "sharing helps" if hi < 0 else "no material cost" if hi < 2 else "undecided"


def fit_ridge(X, y, w, lam):
    """Own ridge logistic regression: features standardised by the weighted training mean and sd, penalty lam/2 on the standardised slopes (not the intercept), scipy L-BFGS. Returns slopes on the raw scale (the intercept does not change a ranking)."""
    from scipy.optimize import minimize
    from scipy.special import expit
    mu = np.average(X, 0, w); sd = np.sqrt(np.average((X - mu) ** 2, 0, w)); sd[sd == 0] = 1.0; A = np.column_stack([np.ones(len(X)), (X - mu) / sd])

    def f(b):
        z = A @ b; g = -A.T @ (w * (y - expit(z))); g[1:] += lam * b[1:]; return float(w @ (y * np.logaddexp(0, -z) + (1 - y) * np.logaddexp(0, z)) + lam / 2 * b[1:] @ b[1:]), g
    r = minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-15, "gtol": 1e-9}); return r.x[1:] / sd


def match_neg(dn, ds):
    """Indices of the negatives of one arm (log distances dn) matched one to one, nearest first, to the negatives of the other arm at the same pair (ds); all of them if there are no more."""
    if len(dn) <= len(ds):
        return np.arange(len(dn))
    free = np.ones(len(dn), bool); out = []
    for v in np.sort(ds):
        j = int(np.argmin(np.where(free, np.abs(dn - v), np.inf))); free[j] = False; out.append(j)
    return np.sort(np.array(out, int))


def remedy_data():
    d = pd.read_parquet(OUT / "caldera_loci.parquet").reset_index(drop=True); T = pd.read_parquet(OUT / "caldera_train.parquet").reset_index(drop=True); wmap, _ = windows()
    X = np.column_stack([d.pops, -np.log10(d.dist + 1e3), d.coding, np.where(d.n_genes < 2, np.log10(3.0), -np.log10(np.maximum(d.n_genes, 2) - 1))]); tX = T[["pops_glo", "dist_gene_glo", "coding_glo", "prior_n_genes_locus"]].to_numpy(float)
    Tl = (T.trait + "|" + T.region + "|" + T.cs_id.astype(int).astype(str)).to_numpy(); pos = T[T.causal == 1].assign(l=Tl[(T.causal == 1).to_numpy()])[["trait", "ensgid", "l"]]
    s1 = d[(d.coding > .5) & (d.cs <= 5)][["trait", "ensgid", "locus", "cs", "chrom"]]; Pp = pos.merge(s1, on=["trait", "ensgid"]).sort_values(["trait", "ensgid", "cs", "locus"]).groupby(["trait", "ensgid"]).head(1).reset_index(drop=True)
    dl = d.groupby("locus").indices; tl = pd.Series(np.arange(len(T))).groupby(Tl).indices; arm = {"same": [], "naive": [], "samem": [], "naivem": []}; near = np.zeros(len(Pp), bool); prof = []
    for i, r in Pp.iterrows():
        a = tl[r.l]; ya = (T.causal.to_numpy()[a] == 1).astype(float); b = dl[r.locus]; yb = (d.ensgid.to_numpy()[b] == r.ensgid).astype(float); assert ya.sum() == 1 and yb.sum() == 1
        da = T.distance_genebody.to_numpy(float)[a]; db = d.dist.to_numpy(float)[b]; near[i] = da[ya == 1][0] <= da.min(); ln, ls = np.log10(db[yb == 0] + 1e3), np.log10(da[ya == 0] + 1e3); m = match_neg(ln, ls); ms = match_neg(ls, ln); bm = np.r_[b[yb == 1], b[yb == 0][m]]; am = np.r_[a[ya == 1], a[ya == 0][ms]]; assert len(bm) == len(am)
        arm["same"].append((tX[a], ya)); arm["naive"].append((X[b], yb)); arm["naivem"].append((X[bm], np.r_[1.0, np.zeros(len(m))])); arm["samem"].append((tX[am], np.r_[1.0, np.zeros(len(ms))]))
        prof.append({"pair": i, "n_same": len(a), "n_naive": len(b), "n_naivem": len(bm), "n_samem": len(am)})
    out = {}
    for k, v in arm.items():
        out[k] = (np.concatenate([x for x, _ in v]), np.concatenate([y for _, y in v]), np.concatenate([np.full(len(y), i) for i, (_, y) in enumerate(v)]))
    return d, X, Pp, out, near, wmap, pd.DataFrame(prof)


def remedy_profile():
    """Training profiles of the arms; reads no test label."""
    d, X, Pp, A, near, wmap, prof = remedy_data(); o = {"pairs": len(Pp), "pairs whose authors' positive is the nearest gene": int(near.sum()), "chromosome of S1 locus equals the authors' locus": None}; T = pd.read_parquet(OUT / "caldera_train.parquet")
    for k, (x, y, pid) in A.items():
        for sub, ok in (("all", np.ones(len(Pp), bool)), ("near", near)):
            s = ok[pid]; xx, yy, pp = x[s], y[s], pid[s]; dist = 10 ** (-xx[:, 1]) - 1e3; n = np.bincount(pp, minlength=len(Pp))[ok]; df = pd.DataFrame({"p": pp, "d": dist, "y": yy}); nr = df.groupby("p").d.rank(method="min").to_numpy()
            o[f"{k} {sub}"] = {"loci": int(ok.sum()), "rows": int(len(yy)), "candidates per locus mean": float(n.mean()), "median": float(np.median(n)), "positive is the nearest gene": float(np.mean(nr[yy == 1] == 1)), "positive at distance 0 (within 1 bp)": float(np.mean(dist[yy == 1] < 1)), "negative at distance 0": float(np.mean(dist[yy == 0] < 1)), "negative log10(distance+1e3) mean": float(np.mean(xx[yy == 0, 1] * -1)), "positive coding > 0": float(np.mean(xx[yy == 1, 2] > 0)), "negative coding > 0": float(np.mean(xx[yy == 0, 2] > 0)), "positive PoPS mean": float(xx[yy == 1, 0].mean()), "negative PoPS mean": float(xx[yy == 0, 0].mean()), "prior feature mean": float(xx[:, 3].mean())}
    o["slopes on all 151 pairs, ridge 1 (PoPS, distance feature, coding, number of genes)"] = {k: [round(float(v), 4) for v in fit_ridge(x, y, np.ones(len(y)), 1.0)] for k, (x, y, _) in A.items()}
    ch = T.groupby(T.ensgid).chromosome.first().astype(int).astype(str); o["chromosome of S1 locus equals the authors' locus"] = float(np.mean(Pp.chrom.astype(str).to_numpy() == ch.loc[Pp.ensgid].to_numpy())); return o


def rsplit(chroms, k):
    u = sorted(set(map(str, chroms)), key=lambda c: (len(c), c)); u = u if k == 0 else list(np.random.default_rng(1000 + k).permutation(u)); return {c: i % 7 for i, c in enumerate(u)}


def remedy_run(k, nb=1000):
    """One chromosome split k: point estimate (replicate 0) and nb joint window bootstraps. Saves per-arm hits (replicate x test row) and window weights."""
    d, X, Pp, A, near, wmap, _ = remedy_data(); R = pd.read_parquet(OUT / "caldera_labels.parquet"); R = R[(R.chance <= .25) & (R.type != "CRISPRI")].replace({"type": {"CRISPRI_ANY": "CRISPRI"}}); R = R[R.type.isin(TESTS + ["BURDEN"])].drop_duplicates(["type", "locus"]).reset_index(drop=True)
    mx = d.groupby("locus").coding.max(); R["stratum"] = np.select([mx.loc[R.locus].to_numpy() == 0, mx.loc[R.locus].to_numpy() <= .5], ["NC", "SUB"], "COD"); gm = rsplit(d.chrom, k); R["group"] = R.locus.map(d.groupby("locus").chrom.first()).astype(str).map(gm).astype(int)
    ix = pd.Series(np.arange(len(d)), index=pd.MultiIndex.from_arrays([d.locus, d.ensgid])); R["hit"] = ix.reindex(pd.MultiIndex.from_arrays([R.locus, R.gene])).fillna(-1).astype(int).to_numpy(); R = R[R.hit >= 0].reset_index(drop=True); R["win"] = R.gene.map(wmap).fillna(R.gene)
    pg = Pp.chrom.astype(str).map(gm).to_numpy(); pw = Pp.ensgid.map(wmap).fillna(Pp.ensgid).to_numpy(); wins = np.unique(np.r_[pw, R.win.to_numpy()]); wi = {w: i for i, w in enumerate(wins)}; pwi = np.array([wi[w] for w in pw]); rwi = np.array([wi[w] for w in R.win])
    rng = np.random.default_rng(4800); W = np.vstack([np.ones(len(wins))] + [rng.multinomial(len(wins), np.full(len(wins), 1 / len(wins))) for _ in range(nb)]).astype(float)
    dl = d.groupby("locus").indices; tb = d.dist.to_numpy(float); hits = {a: np.zeros((nb + 1, len(R)), np.int8) for a in RARMS}; test = {}
    for g in range(7):
        k_ = np.nonzero((R.group == g).to_numpy())[0]
        if len(k_):
            L = R.locus.to_numpy()[k_]; cand = np.concatenate([dl[l] for l in np.unique(L)]); test[g] = (k_, L, cand)
    for r in range(nb + 1):
        wp = W[r][pwi]
        for a, (src, sub, col, lam) in RARMS.items():
            x, y, pid = A[src]; c = RC[col]
            for g, (k_, L, cand) in test.items():
                ok = (pg != g) & (wp > 0) & (near if sub == "near" else True); w = np.where(ok, wp, 0)[pid]; s = w > 0; beta = fit_ridge(x[s][:, c], y[s], w[s], lam); i, lu = top(X[cand][:, c] @ beta, d.locus.to_numpy()[cand], tb[cand]); nm = dict(zip(lu, cand[i])); hits[a][r, k_] = [nm[l] == h for l, h in zip(L, R.hit.to_numpy()[k_])]
        if r % 100 == 0:
            print("split", k, "replicate", r, flush=True)
    np.savez_compressed(OUT / f"remedy_split{k}.npz", W=W, rwi=rwi, **{f"hit_{a}": v for a, v in hits.items()})
    if k == 0:
        R.to_parquet(OUT / "remedy_tests.parquet")


def remedy_summary(ks):
    """Per set and contrast: split-averaged point estimate; intervals that redraw training pairs and test genes together (joint), and test genes only with training fixed (as v140_02)."""
    R = pd.read_parquet(OUT / "remedy_tests.parquet"); Z = {k: np.load(OUT / f"remedy_split{k}.npz") for k in ks}; out = {"splits": list(ks), "sets": {}}
    for s, (ty, st) in RSETS.items():
        m = (R.type.isin(ty) & R.stratum.isin(st)).to_numpy(); q = R[m]; gi = q.groupby(["type", "gene"], sort=True).ngroup().to_numpy(); ng = int(gi.max() + 1) if len(gi) else 0
        if ng < 5:
            out["sets"][s] = {"genes": ng}; continue
        uw = pd.Series(Z[ks[0]]["rwi"][m]).groupby(gi).first().to_numpy(); acc = {}
        for k in ks:
            z = Z[k]; Wt = z["W"][:, uw]
            for a in RARMS:
                u = pd.DataFrame(z[f"hit_{a}"][:, m].T.astype(float)).groupby(gi).mean().to_numpy().T; acc.setdefault(a, []).append((100 * (Wt * u).sum(1) / Wt.sum(1), 100 * (Wt[1:] * u[0]).sum(1) / Wt[1:].sum(1)))
        o = out["sets"][s] = {"genes": ng, "windows": int(len(np.unique(uw))), "accuracy (split mean)": {a: float(np.mean([v[0][0] for v in acc[a]])) for a in RARMS}, "contrasts": {}}
        for c, (x, y) in RCON.items():
            per = [float(acc[x][i][0][0] - acc[y][i][0][0]) for i in range(len(ks))]; jb = np.mean([acc[x][i][0][1:] - acc[y][i][0][1:] for i in range(len(ks))], 0); tbt = np.mean([acc[x][i][1] - acc[y][i][1] for i in range(len(ks))], 0); lo, hi = np.percentile(jb, [2.5, 97.5])
            o["contrasts"][c] = {"est": float(np.mean(per)), "per split": per, "ci95 joint": [float(lo), float(hi)], "ci95 tests only": [float(t) for t in np.percentile(tbt, [2.5, 97.5])], "ci95 joint, split 0 alone": [float(t) for t in np.percentile(acc[x][0][0][1:] - acc[y][0][0][1:], [2.5, 97.5])], "word (joint)": rword(lo, hi)}
    return out


if __name__ == "__main__":
    n = sys.argv[1]
    if n == "remedy_profile":
        r = remedy_profile(); json.dump(r, open(OUT / "remedy_profile.json", "w"), indent=1); print(json.dumps(r, indent=1)); sys.exit()
    if n == "remedy":
        import multiprocessing as mp
        ks = list(range(int(sys.argv[2]))); nb = int(sys.argv[3])
        with mp.get_context("fork").Pool(len(ks)) as p:
            p.starmap(remedy_run, [(k, nb) for k in ks])
        r = remedy_summary(ks); json.dump(r, open(OUT / "verify_remedy.json", "w"), indent=1); print(json.dumps(r, indent=1)[:6000]); sys.exit()
    r = {"caldera": caldera, "l2g26": l2g26}[n](); json.dump(r, open(OUT / f"verify_{n}.json", "w"), indent=1); print(json.dumps(r, indent=1))
