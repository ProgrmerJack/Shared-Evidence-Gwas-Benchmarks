"""v132_03 — what TRAINING on labels built from a method's own evidence costs (Amendment 39).
Training sets have the same number of genes (M) and of loci per gene in every arm; one positive per locus, every other candidate is a negative; the chromosomes of the test genes are held out (8 groups). Named gene = highest score; ties are broken by the distance to the gene body (then to the TSS) in every arm.
Arms. LITTLE: little-shared labels of another type than the test type. QTL: labels from eQTL, sQTL or pQTL colocalisation. MIXp: p% of the genes from QTL. PUBLISHED: the released training table cut to the same size. RANDOM: QTL loci, a random candidate as label. MATCHED: QTL with the distance and coding profile of LITTLE.
 _noQ: trained and scored without QTL features. LITTLE_noP / PQTL_noP: no pQTL features, labels from pQTL colocalisation only (related evidence, as in a pQTL-informed model with eQTL features).
 SL_LITTLE / SL_QTL: the same loci, which carry both kinds of label; each judge's label in turn. FALSEr / FALSEb: QTL loci whose whole QTL evidence, and the label with it, is moved to another gene (random / bystander, Amendment 38; one move per seed); FALSEb_noQ shows what the wrong labels alone do. LWr / LWb: LITTLE labels with the moved, false features.
Scored on: real = little-shared labels; own = held-out QTL-built labels; fr / fb = the same two with the moved features (and, for own, the moved labels).
Usage: v132_03_train.py <xgb|logit|forest|mlp|flames> [--counts|--dry|--random|--time]. Writes results/v132_training_cost/cost_<model>.json, unit_credit_<model>.npz.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v132_training_cost/ (F59, F60); amendments named in its code: Amendment 39, Amendment 38, Amendment 34, Amendment 41.
  Inputs from earlier results (paths written in this file or its imports): v131_false_evidence.
  Run: .venv/bin/python code/4_consequences/v132_training_cost/v132_03_train.py xgb  (log logs/v132_03_xgb.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v132/v132_03_train.py
End of reproduction notes.
"""
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v132_training_cost"; sys.path.insert(0, str(REPO / "code/4_consequences/v131_false_evidence"))
LITTLE = {"BURDEN": ["CRISPRI", "METAB"], "CRISPRI": ["BURDEN", "METAB"], "METAB": ["BURDEN", "CRISPRI"], "MENDEL": ["CRISPRI", "METAB"]}; QT = ["EQTL", "SQTL", "PQTL"]; PRIM = ["BURDEN", "CRISPRI", "METAB"]
M, CAP, NSEED, SEED0, MARGIN, NOWN = 240, 5, 20, 601, 2.0, 1200
SMALL = ["LITTLE", "QTL", "LITTLE_noQ", "QTL_noQ", "MATCHED", "FALSEb"]; ARMS = {"xgb": ["LITTLE", "QTL", "LITTLE_noQ", "QTL_noQ", "MATCHED", "MIX10", "MIX25", "MIX50", "MIX75", "PUBLISHED", "RANDOM", "LITTLE_noP", "PQTL_noP", "SL_LITTLE", "SL_QTL", "FALSEr", "FALSEb", "FALSEb_noQ", "LWr", "LWb"], "flames": SMALL[:5]}
BOOT = {"xgb": 400, "flames": 400, "logit": 400, "forest": 150, "mlp": 150}; NP = int(os.environ.get("V132_PROC", 12)); EV = ["real", "own", "fr", "fb", "own_fr", "own_fb"]
XGB = dict(objective="binary:logistic", max_depth=5, min_child_weight=10, subsample=.8, colsample_bytree=.8, alpha=1, eta=.05, scale_pos_weight=.8, nthread=1); XGB["lambda"] = 1
FLX = dict(objective="binary:logistic", max_depth=4, min_child_weight=4, colsample_bytree=.8, eta=.1, nthread=1); G = {}


def word(lo, hi, shown="cost shown", none="no material cost"):
    return (f"{shown}, below the margin" if hi < MARGIN else shown) if lo > 0 else "opposite" if hi < 0 else none if hi < MARGIN else "undecided"


def fit_predict(kind, X, y, Z, seed):
    """Z: list of matrices to score. Settings are fixed in the registration; none was tuned."""
    if kind in ("xgb", "flames"):
        import xgboost as xgb
        b = xgb.train({**(XGB if kind == "xgb" else FLX), "seed": seed}, xgb.DMatrix(X, y), 100 if kind == "xgb" else 55); return [b.predict(xgb.DMatrix(z)) for z in Z]
    if kind == "forest":
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(100, min_samples_leaf=5, max_features="sqrt", random_state=seed, n_jobs=1).fit(X, y); return [m.predict_proba(z)[:, 1] for z in Z]
    from sklearn.preprocessing import StandardScaler
    s = StandardScaler().fit(X)
    if kind == "logit":
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=1.0, max_iter=2000).fit(s.transform(X), y); return [m.decision_function(s.transform(z)) for z in Z]
    from sklearn.neural_network import MLPClassifier
    m = MLPClassifier((32,), alpha=1e-2, max_iter=100, random_state=seed).fit(s.transform(X), y); return [m.predict_proba(s.transform(z))[:, 1] for z in Z]


def load(name):
    d = np.load(OUT / f"data_{name}.npz", allow_pickle=False); U = pd.read_parquet(OUT / f"units_{name}.parquet"); D = {k: d[k] for k in d.files}; f = [str(x) for x in D["feats"]]; D["noQ"] = np.array([i for i, x in enumerate(f) if not ("QtlColoc" in x or "QTL" in x or "eQTLgen" in x)]); D["Q"] = np.setdiff1d(np.arange(len(f)), D["noQ"]); D["noP"] = np.array([i for i, x in enumerate(f) if not x.startswith("pQtl")]); D["all"] = np.arange(len(f)); D["U"] = U; D["ty"], D["gr"] = U.type.to_numpy(), U.group.to_numpy()
    D["st"] = (np.where(U.nearest < .5, 2, np.where(U.inside >= .5, 0, 1)) * 2 + (U.coding >= .5)).to_numpy(); o = np.argsort(D["r_u"], kind="stable"); cut = lambda o: np.split(o, np.cumsum(np.bincount(D["r_u"][o], minlength=len(U)))[:-1])  # noqa: E731
    D["rows"] = cut(o[D["r_hit"][o] >= 0]); D["nr"] = np.array([len(x) for x in D["rows"]]); D["rows2"] = cut(o[(D["r_hit"][o] >= 0) & (D["r_q"][o] >= 0).any(1)]); D["nr2"] = np.array([len(x) for x in D["rows2"]]); D["pub"] = None; D["eval_hit"] = D["r_hit"]
    if name == "l2g":
        p = np.load(OUT / "published.npz", allow_pickle=False); g, i = np.unique(p["gene"], return_inverse=True); D["pub"] = {**{k: p[k] for k in p.files}, "rows": [np.nonzero(i == j)[0] for j in range(len(g))]}; D["pub"]["nr"] = np.array([len(x) for x in D["pub"]["rows"]]); D["pub"]["gr"] = np.array([p["group"][x[0]] for x in D["pub"]["rows"]])
        from v131_lib import Mover
        D["mover"] = Mover(pd.read_parquet(OUT / "master.parquet")); D["inv"] = np.full(D["mover"].n, -1); D["inv"][D["master"]] = np.arange(len(D["master"]))
    r = np.random.default_rng(20261431); q = np.nonzero(np.isin(D["ty"], QT) & (D["nr"] > 0))[0]; D["own"] = np.sort(r.choice(q, min(NOWN, len(q)), replace=False)); D["ownrow"] = {u: D["rows"][u][:2] for u in D["own"]}; return D


def false_world(D, mode, j):
    """Features after the QTL block of every gene is given to dest(gene) at its locus, and the row that now holds each row's evidence (-1: it left the table)."""
    d = D["mover"].dest(mode, "any", j)[D["master"]]; to = D["inv"][d]; mv = d != D["master"]; X = D["X"].copy(); X[np.ix_(mv, D["Q"])] = 0; ok = mv & (to >= 0); X[np.ix_(to[ok], D["Q"])] = D["X"][np.ix_(ok, D["Q"])]; return X, np.where(mv, to, -1)


def match(rng, pool, nr, want, key=None, ref=None):
    """One gene of the pool (a list, copies allowed) for every wanted number of loci, with at least that many, without replacement; with key/ref from the same stratum where one is left."""
    left = rng.permutation(pool); used = np.zeros(len(left), bool); out = np.empty(len(want), int); nl = nr[left]
    for i in np.argsort(-want, kind="stable"):
        ok = ~used & (nl >= want[i]); k = ok & (key[left] == ref[i]) if key is not None else ok; j = np.argmax(k) if k.any() else np.argmax(ok) if ok.any() else np.argmax(np.where(used, -1, nl)); used[j] = True; out[i] = left[j]
    return out


def training(D, arm, T, g, w, rng, base):
    """Label rows of one training set, and the positive row of each. base: the LITTLE draw (genes, loci per gene), whose sizes every arm copies."""
    u0, c0 = base; src = arm.split("_")[0]; pick = lambda u, c, R="rows": np.concatenate([D[R][a][rng.permutation(len(D[R][a]))[:b]] for a, b in zip(u, c)])  # noqa: E731
    boot = lambda p: p if w is None else np.repeat(p, w[p])  # noqa: E731
    if src in ("LITTLE", "LWr", "LWb"):
        r = pick(u0, c0); return r, D["r_hit"][r]
    if src == "PUBLISHED":
        p = D["pub"]; pool = np.nonzero(p["gr"] != g)[0]; u = match(rng, pool if w is None else rng.choice(pool, len(pool)), p["nr"], c0); r = np.concatenate([p["rows"][a][rng.permutation(p["nr"][a])[:b]] for a, b in zip(u, c0)]); return r, p["hit"][r]
    if src == "SL":
        p = boot(np.nonzero(np.isin(D["ty"], LITTLE[T]) & (D["gr"] != g) & (D["nr2"] > 0))[0]); k = np.random.default_rng(int(rng.integers(1 << 30)) if arm not in G.get("sl", {}) else G["sl"][arm]); u = k.permutation(p)[:M]; r = np.concatenate([D["rows2"][a][k.permutation(D["nr2"][a])[:CAP]] for a in u]); q = D["r_q"][r]; z = np.where(q >= 0, k.random(q.shape), -1).argmax(1); return r, D["r_hit"][r] if arm == "SL_LITTLE" else q[np.arange(len(r)), z]
    pool = boot(np.nonzero(np.isin(D["ty"], ["PQTL"] if src == "PQTL" else QT) & (D["gr"] != g) & (D["nr"] > 0))[0])
    if src.startswith("MIX"):
        k = rng.permutation(len(u0)); q = round(len(u0) * int(src[3:]) / 100); r = np.concatenate([pick(match(rng, pool, D["nr"], c0[k[:q]]), c0[k[:q]]), pick(u0[k[q:]], c0[k[q:]])])
    else:
        r = pick(match(rng, pool, D["nr"], c0, D["st"], D["st"][u0]) if src == "MATCHED" else match(rng, pool, D["nr"], c0), c0)
    return r, D["r_hit"][r]


def matrix(D, arm, r, hit, rng, W):
    """Training matrix and 0/1 labels: every candidate of every chosen locus. Loci whose label cannot be moved are left out of the FALSE arms."""
    if arm == "PUBLISHED":
        p = D["pub"]; s, n, X = p["start"][r], p["n"][r], p["X"]
    else:
        l = D["r_locus"][r]; s, n, X = D["start"][l], D["n"][l], D["X"]
    if arm == "RANDOM":
        hit = s + rng.integers(0, n)
    if arm.split("_")[0] in ("LWr", "LWb", "FALSEr", "FALSEb"):
        X, to = W[arm.split("_")[0][-1]]
        if arm[0] == "F":
            hit = to[hit]; k = hit >= 0; s, n, hit = s[k], n[k], hit[k]
    i = np.concatenate([np.arange(a, a + b) for a, b in zip(s, n)]); y = np.zeros(len(i), np.float32); y[np.cumsum(n) - n + (hit - s)] = 1; return X[i], y


def credit(D, l, hit, s):
    """1 if the labelled gene is named. s: scores of the candidates of the loci l, in order. Also whether the top score was tied, and the named row."""
    n = D["n"][l]; st = np.cumsum(n) - n; i = np.concatenate([np.arange(D["start"][x], D["start"][x] + D["n"][x]) for x in l]); top = s >= np.repeat(np.maximum.reduceat(s, st), n); tied = np.add.reduceat(top.astype(int), st) > 1; d = np.where(top, D["tb"][i], np.inf); best = np.minimum.reduceat(d, st); w = np.flatnonzero(d == np.repeat(best, n)); w = w[np.r_[True, np.repeat(np.arange(len(l)), n)[w][1:] != np.repeat(np.arange(len(l)), n)[w][:-1]]]; return (i[w] == hit).astype(np.float32), tied, i[w]


def job(a):
    """One seed or one bootstrap replicate. Returns credit (arms x evaluations x test genes), NaN where not scored; share of tied loci; named genes if asked."""
    kind, arms, seed, r = a; D = G["D"]; w = None if r < 0 else G["wb"][r]; rng = np.random.default_rng([seed, r + 1, 39]); nu = len(D["U"]); tests = G.get("tests", list(LITTLE)); C = np.zeros((len(arms), len(EV), nu), np.float32); N = np.zeros((len(arms), len(EV), nu), np.float32); tie = np.zeros((len(arms), 2)); named = {}; mv = (seed - SEED0) % 20 if r < 0 else r % 20; W = {}
    if any(x in arms for x in ("FALSEr", "FALSEb", "LWr", "LWb")):
        W = {m[0]: false_world(D, m, mv) for m in (("random", "bystander") if "FALSEr" in arms else ("bystander",))}
    nt = lambda l: np.concatenate([np.arange(D["start"][x], D["start"][x] + D["n"][x]) for x in l])  # noqa: E731
    for g in range(8):
        ou = D["own"][D["gr"][D["own"]] == g]; orow = np.concatenate([D["ownrow"][u] for u in ou]) if len(ou) else np.zeros(0, int); ol = D["r_locus"][orow]; oi = nt(ol) if len(ol) else orow
        for T in tests:
            tu = np.nonzero((D["ty"] == T) & (D["gr"] == g))[0]
            if not len(tu):
                continue
            te = np.nonzero(np.isin(D["r_u"], tu))[0]; l = D["r_locus"][te]; zi = nt(l); pool = np.nonzero(np.isin(D["ty"], LITTLE[T]) & (D["gr"] != g) & (D["nr"] > 0))[0]; pool = pool if w is None else np.repeat(pool, w[pool]); u0 = rng.permutation(pool)[:M]; base = (u0, np.minimum(D["nr"][u0], CAP)); sl = int(rng.integers(1 << 30)); G["sl"] = {"SL_LITTLE": sl, "SL_QTL": sl}
            for i, arm in enumerate(arms):
                f = D[arm.split("_")[1]] if arm.split("_")[-1] in ("noQ", "noP") else D["all"]; rr, hit = training(D, arm, T, g, w, rng, base); X, y = matrix(D, arm, rr, hit, rng, W); ev = [("real", D["X"], l, zi, te, D["eval_hit"][te])] + ([("own", D["X"], ol, oi, orow, D["r_hit"][orow])] if T in PRIM and len(ol) else [])
                for k, (XF, to) in W.items():
                    ev.append((f"f{k}", XF, l, zi, te, D["eval_hit"][te]))
                    if T in PRIM and len(ol):
                        h = to[D["r_hit"][orow]]; ev.append((f"own_f{k}", XF, ol, oi, orow, np.where(h >= 0, h, -9)))
                S = fit_predict(kind, X[:, f], y, [e[1][e[3]][:, f] for e in ev], seed)
                for (nm, _, ll, _, rows, h), s in zip(ev, S):
                    c, t, p = credit(D, ll, h, s); ok = h != -9; e = EV.index(nm); C[i, e] += np.bincount(D["r_u"][rows][ok], c[ok], nu); N[i, e] += np.bincount(D["r_u"][rows][ok], minlength=nu)
                    if nm == "real":
                        tie[i] += [t.sum(), len(t)]
                        if G.get("keep"):
                            named.setdefault(arm, {}).update(zip(rows.tolist(), p.tolist()))
    with np.errstate(invalid="ignore"):
        return (seed, r), np.where(N > 0, C / N, np.nan)[:, :, G["K"]], tie[:, 0] / np.maximum(tie[:, 1], 1), named


CON = {"cost": [("LITTLE", 1), ("QTL", -1)], "cost without QTL features": [("LITTLE_noQ", 1), ("QTL_noQ", -1)], "due to shared evidence": [("LITTLE", 1), ("QTL", -1), ("LITTLE_noQ", -1), ("QTL_noQ", 1)], "cost, same loci, two judges": [("SL_LITTLE", 1), ("SL_QTL", -1)], "cost, matched": [("LITTLE", 1), ("MATCHED", -1)], **{f"cost of {m}": [("LITTLE", 1), (m, -1)] for m in ("FALSEb_noQ", "MIX10", "MIX25", "MIX50", "MIX75", "PUBLISHED", "RANDOM", "FALSEr", "FALSEb", "LWr", "LWb")}, "QTL minus FALSEb": [("QTL", 1), ("FALSEb", -1)], "PUBLISHED minus QTL": [("PUBLISHED", 1), ("QTL", -1)], "cost, pQTL labels without pQTL features": [("LITTLE_noP", 1), ("PQTL_noP", -1)], "QTL features, LITTLE": [("LITTLE", 1), ("LITTLE_noQ", -1)], "QTL features, QTL": [("QTL", 1), ("QTL_noQ", -1)]}
# what a benchmark says about the evidence: gain of the model with QTL features over the one without, on the benchmark's own held-out labels
REWARD = {"own labels, true evidence": ("own", "QTL", "QTL_noQ"), "own labels, false evidence, random": ("own_fr", "FALSEr", "FALSEb_noQ"), "own labels, false evidence, bystander": ("own_fb", "FALSEb", "FALSEb_noQ"), "little-shared labels, true evidence": ("real", "LITTLE", "LITTLE_noQ"), "little-shared labels, false evidence, random": ("fr", "LWr", "LITTLE_noQ"), "little-shared labels, false evidence, bystander": ("fb", "LWb", "LITTLE_noQ")}


def summarise(U, own, arms, E, BB, wb, tie):
    """E: seeds x arms x evaluations x genes. BB: replicates x the same."""
    n = U.n.to_numpy(float); ty = U.type.to_numpy(); P = np.nanmean(E, 0); A = {a: i for i, a in enumerate(arms)}; res = {"tied_loci_pct": {a: float(100 * tie[i]) for a, i in A.items()}}; ow = np.zeros(len(U), bool); ow[own] = True; ci = lambda d: [float(x) for x in np.nanpercentile(d, [2.5, 97.5])]  # noqa: E731

    def mean(e, i, k, wt):
        """Point value per arm index i and its replicates for evaluation e over the genes k."""
        v = P[i, e][k]; ok = np.isfinite(v); p = 100 * (v[ok] * wt[k][ok]).sum() / wt[k][ok].sum(); z = BB[:, i, e][:, k]; q = np.isfinite(z); wz = wb[:, k] * wt[k] * q; return p, 100 * (np.nan_to_num(z) * wz).sum(1) / wz.sum(1)
    for g, ts in {"PRIMARY": PRIM, **{t: [t] for t in LITTLE}}.items():
        k = np.nonzero(np.isin(ty, ts))[0]; o = res[g] = {"genes": len(k), "loci": int(n[k].sum()), "clusters": int(U.cl.iloc[k].nunique())}
        for v, wt in (("genes_once", np.ones(len(U))), ("rows_once", n)):
            m = {a: mean(0, i, k, wt) for a, i in A.items()}; o[v] = {"accuracy": {a: float(x[0]) for a, x in m.items()}, "contrasts": {}}
            for c, t in CON.items():
                if all(a in A for a, _ in t):
                    e = float(sum(s * m[a][0] for a, s in t)); d = sum(s * m[a][1] for a, s in t); z = ci(d); o[v]["contrasts"][c] = {"est": e, "ci95": z, "sd": float(np.nanstd(d, ddof=1)), "boot_mean": float(np.nanmean(d)), "word": word(*z, **({"shown": "shared evidence shown", "none": "no material part"} if c == "due to shared evidence" else {}))}
    k0 = np.nonzero(np.isin(ty, PRIM))[0]; one = np.ones(len(U)); res["own_benchmark"] = {a: {e: float(mean(EV.index(e), i, np.nonzero(ow)[0] if e.startswith("own") else k0, one)[0]) for e in EV if np.isfinite(P[i, EV.index(e)]).any()} for a, i in A.items()}; res["reward"] = {}
    for c, (e, a, b) in REWARD.items():
        if a in A and b in A and np.isfinite(P[A[a], EV.index(e)]).any():
            k = np.nonzero(ow)[0] if e.startswith("own") else k0; x, y = mean(EV.index(e), A[a], k, one), mean(EV.index(e), A[b], k, one); z = ci(x[1] - y[1]); res["reward"][c] = {"est": float(x[0] - y[0]), "ci95": z, "word": word(*z, shown="rewards the evidence", none="no material reward")}
    return res


def main():
    import multiprocessing as mp
    kind = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else ""; D = G["D"] = load("flames" if kind == "flames" else "l2g"); U = D["U"]; arms = ARMS.get(kind, SMALL); R = BOOT[kind]; rng = np.random.default_rng(20261439); cl, inv = np.unique(U.cl, return_inverse=True); out = Path(os.environ["V132_DRY_OUT"]) if mode == "--dry" else OUT
    K = G["K"] = np.union1d(np.nonzero(np.isin(D["ty"], list(LITTLE)))[0], D["own"])  # genes that are scored
    if mode == "--time":
        t = time.time(); x = job((kind, arms, SEED0, -1)); print(kind, "seconds for", len(arms), "arms, 1 seed", round(time.time() - t, 1), "| shape", x[1].shape); return
    if mode == "--dry":  # type names of all genes permuted within groups: every contrast between label types is 0 in truth (arms with moved evidence excepted)
        r = np.random.default_rng(3); k = np.nonzero(np.isin(D["ty"], [*LITTLE, *QT]))[0]; t = D["ty"].copy()
        for g in range(8):
            i = k[D["gr"][k] == g]; t[i] = t[r.permutation(i)]
        D["ty"] = t; U["type"] = t; K = G["K"] = np.union1d(np.nonzero(np.isin(t, list(LITTLE)))[0], D["own"]); R, arms = 60, [a for a in SMALL[:5]]
    if mode == "--random":  # real models, scored on a random candidate instead of the label: contrasts must be near 0. No real test label is used
        o = []; G["tests"] = PRIM
        with mp.get_context("fork").Pool(NP) as p:
            z = p.map(rnd, [(kind, SEED0 + 100 + k) for k in range(40)], chunksize=1)
        o = np.array(z); x = {"draws": len(o), **{n: {"mean": float(o[:, i].mean()), "sd": float(o[:, i].std(ddof=1)), "se": float(o[:, i].std(ddof=1) / len(o) ** .5)} for i, n in enumerate(["cost", "due to shared evidence"])}}; print(kind, json.dumps(x)); json.dump(x, open(OUT / f"random_{kind}.json", "w")); return
    if mode == "--counts":  # label-free: how often do two models name different genes at the test loci, and how often is the top score tied
        G["keep"], G["tests"] = True, PRIM; arms = [a for a in arms if a != "PUBLISHED"] + (["PUBLISHED"] if "PUBLISHED" in arms else [])
        with mp.get_context("fork").Pool(NP) as p:
            z = p.map(job, [(kind, arms, SEED0 + s, -1) for s in range(6)], chunksize=1)
        ru = D["r_u"]; o = {}; k = np.isin(D["ty"], PRIM); per = lambda v, rows: np.bincount(ru[rows], v, len(U)) / np.maximum(np.bincount(ru[rows], minlength=len(U)), 1)  # noqa: E731
        for a, b in [("LITTLE", x) for x in arms[1:]] + ([("SL_LITTLE", "SL_QTL")] if "SL_QTL" in arms else []):
            rows = np.array(sorted(z[0][3]["LITTLE"])); o[f"{a} / {b}"] = float(100 * np.mean([per(np.array([x[3][a][i] != x[3][b][i] for i in rows], float), rows)[k].mean() for x in z]))
        s = U[k].groupby("cl").size(); eff = float(s.sum() ** 2 / (s ** 2).sum()); same = float(100 * np.mean([np.mean([z[i][3]["LITTLE"][r] != z[i + 1][3]["LITTLE"][r] for r in rows]) for i in range(5)])); x = {"genes": int(k.sum()), "clusters": len(s), "effective": eff, "two LITTLE seeds differ, rows": same, "name different genes, %": o, "tied_pct": dict(zip(arms, (100 * np.mean([x[2] for x in z], 0)).round(2).tolist())), "half_width_worst": float(196 * np.sqrt(o["LITTLE / QTL"] / 100 / eff))}; print(kind, json.dumps(x, indent=1)); json.dump(x, open(OUT / f"counts_{kind}.json", "w"), indent=1); return
    wb = G["wb"] = np.array([np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl))[inv] for _ in range(R)]).astype(np.int16); tasks = [(kind, arms, SEED0 + s, -1) for s in range(NSEED)] + [(kind, arms, SEED0 + 50 + r % 20, r) for r in range(R)]; E = np.empty((NSEED, len(arms), len(EV), len(K)), np.float32); BB = np.empty((R, len(arms), len(EV), len(K)), np.float32); tie = np.zeros(len(arms)); t0 = time.time()
    with mp.get_context("fork").Pool(NP, maxtasksperchild=4) as p:
        for i, ((s, r), c, t, _) in enumerate(p.imap_unordered(job, tasks, chunksize=1)):
            if r < 0:
                E[s - SEED0] = c; tie += t / NSEED
            else:
                BB[r] = c
            if i % 40 == 39:
                print(kind, i + 1, "of", len(tasks), round(time.time() - t0), "s", flush=True)
    res = summarise(U.iloc[K].reset_index(drop=True), np.nonzero(np.isin(K, D["own"]))[0], arms, E, BB, wb[:, K], tie); json.dump({"model": kind, "dry": mode == "--dry", "M": M, "cap": CAP, "seeds": NSEED, "boot": R, "script_sha256": hashlib.sha256(G["src"]).hexdigest(), "results": res}, open(out / f"cost_{kind}.json", "w"), indent=1)
    if mode != "--dry":
        np.savez_compressed(OUT / f"unit_credit_{kind}.npz", E=E, unit=K, arms=np.array(arms), ev=np.array(EV))
    print("finished", kind, mode)


def rnd(a):
    kind, seed = a; D = G["D"]; r = np.random.default_rng([seed, 5]); l = D["r_locus"]; D["eval_hit"] = D["start"][l] + r.integers(0, D["n"][l]); _, c, _, _ = job((kind, SMALL[:4], seed, -1)); q = 100 * np.nanmean(c[:, 0][:, np.isin(D["ty"][G["K"]], PRIM)], 1); return q[0] - q[1], q[0] - q[1] - q[2] + q[3]


if __name__ == "__main__":
    G["src"] = Path(__file__).read_bytes(); main()
