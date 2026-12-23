"""v132_04 — does a benchmark built from a method's evidence notice that the evidence is false when SETTINGS ARE CHOSEN on it? (Amendment 39, second family; a lead of the review of Amendment 34.)
False evidence: the GTEx links (cs2g) or the whole QTL feature block (l2g) of every gene is moved to another gene of the locus (random, bystander; moves of Amendment 38), and a label built from that evidence moves with it. 5 moves per kind.
Design spaces as in Amendment 34: cs2g 6,002 weight vectors; l2g 228 settings (here 8 chromosome groups held out). Ties are broken by the distance to the gene body; a locus without a link stays unanswered (0).
Tuning on M genes of the other chromosome groups. LITTLE: little-shared labels of another type than the test type. SHARED: QTL-built labels of other cohorts (not used in v127 or its review), true evidence. FALSEr/FALSEb: the same loci, evidence and label moved. LWr/LWb: LITTLE labels with the moved evidence. +noQ: the best setting that ignores the shared evidence, chosen on the same genes.
Scored on: real = little-shared test labels, true evidence; own = held-out labels of the tuning benchmark, in its own world.
Usage: v132_04_choose.py <cs2g|l2g> <credit|select|counts|dry>. Writes results/v132_training_cost/{choose_credit_<f>.npz, choose_<f>.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v132_training_cost/ (F59, F60); amendments named in its code: Amendment 39, Amendment 38, Amendment 34, Amendment 41.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v122_second_method, v127_selection_cost, v128_third_method, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v132_training_cost/v132_04_choose.py cs2g select  (log logs/v132_04_cs2g.log; runtime not recorded)
  Run: .venv/bin/python code/4_consequences/v132_training_cost/v132_04_choose.py l2g select  (log logs/v132_04_l2g.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v132/v132_04_choose.py
End of reproduction notes.
"""
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v132_training_cost"; sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "code/4_consequences/v131_false_evidence"), str(REPO / "code/2_evidence_sharing/v122_second_method"), str(REPO / "code/1_core/v105_v117_frozen_label_tests"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
import v132_03_train as R3  # noqa: E402

LIT = list(R3.LITTLE); PRIM = R3.PRIM; X = {"cs2g": ["XG"], "l2g": ["XE", "XS", "XP"]}; NM, MODES = 5, ("random", "bystander"); WORLDS = ["real"] + [f"{m}{j}" for m in MODES for j in range(NM)]; K0, R, SEED = 400, 1000, 20261451; G = {}
REG = {"published": {}, "light": {"max_depth": 8, "min_child_weight": 2, "alpha": 0, "lambda": .5}, "strong": {"max_depth": 2, "min_child_weight": 50, "alpha": 5, "lambda": 10}}


def unit_mean(c, ok, ru, nu):
    n = np.bincount(ru[ok], minlength=nu); return np.where(n > 0, np.bincount(ru[ok], c[ok], nu) / np.maximum(n, 1), np.nan)


# ------------------------------------------------------------------------------------------------ cs2g credit
def cs_world(w):
    """Credit (genes x settings, float16) of every weight vector in one world."""
    L, P, A, GT, key, pip, row, Grid, mv, st = (G[k] for k in ("L", "P", "A", "GT", "key", "pip", "row", "Grid", "mv", "st")); dest = np.arange(mv.n) if w == "real" else mv.dest(w.rstrip("0123456789"), "gtex", int(w[-1])); tgt = np.where(row >= 0, row, -2 - np.arange(len(row))); tg = np.where(row >= 0, dest[np.maximum(row, 0)], tgt); g = 2; B = A.copy(); B[:, g] = 0; hb, hg = B.any(1), A[:, g] > 0; e = np.zeros((hg.sum(), 7)); e[:, g] = A[hg, g]
    k, t, v, p = np.r_[key[hb], key[hg]], np.r_[tgt[hb], tg[hg]], np.vstack([B[hb], e]), np.r_[pip[hb], pip[hg]]; N = mv.n + len(row) + 2; u = k.astype(np.int64) * (2 * N) + (t + N); q, i = np.unique(u, return_inverse=True); Vv = np.column_stack([np.bincount(i, v[:, c]) for c in range(7)]); kk = (q // (2 * N)).astype(int); tt = (q % (2 * N)) - N; pp = np.zeros(len(q)); pp[i] = p; c = tt >= 0; nk = kk.max() + 1
    r = mv.row(P.studyLocusId, P.gene); lab = np.where(np.isin(P.type, X["cs2g"]), np.where((dest[r] != r) | (w == "real"), dest[r], -1), r); loc = mv.code[r]; ok = lab >= 0; ru = P.u.to_numpy(); nu = ru.max() + 1; out = np.empty((nu, len(Grid)), np.float16); use = np.isin(mv.code, np.unique(loc)); idx = np.nonzero(use)[0]; code = mv.code[idx]; s0 = np.r_[0, np.nonzero(np.diff(code))[0] + 1]; ln = np.diff(np.r_[s0, len(idx)]); pos = pd.Series(np.arange(len(s0)), index=code[s0]).loc[loc].to_numpy(); tb = G["tb"][idx]; tied = np.empty(len(Grid))
    for j, wt in enumerate(Grid):
        s = Vv @ wt; tot = np.bincount(kk, s, nk); x = pp * np.round(s / np.maximum(tot[kk], 1.0), 3); z = np.bincount(tt[c], x[c], mv.n)[idx]; mx = np.repeat(np.maximum.reduceat(z, s0), ln); top = (z > 1e-12) & (z >= mx * (1 - 1e-12)); d = np.where(top, tb, np.inf); b = np.repeat(np.minimum.reduceat(d, s0), ln); win = top & (d == b); one = np.full(len(s0), -1); f = np.flatnonzero(win); one[np.searchsorted(s0, f, side="right") - 1] = idx[f]; out[:, j] = unit_mean((one[pos] == lab).astype(float), ok, ru, nu); tied[j] = (np.add.reduceat(top.astype(int), s0) > 1)[pos].mean()
    return w, out, tied


def cs_credit():
    from v131_lib import Mover
    from v122_lib import K
    M = pd.read_parquet(OUT / "master.parquet"); mv = Mover(M); P = pd.read_parquet(OUT / "rows.parquet"); P = P[P.type.isin(LIT + X["cs2g"])].reset_index(drop=True); L = pd.read_parquet(OUT / "links.parquet"); L = L[L.studyLocusId.isin(set(P.studyLocusId))].reset_index(drop=True); A = L[K].to_numpy(float); row = np.full(len(L), -1); ok = L.gene.notna().to_numpy(); row[ok] = mv.row(L.studyLocusId[ok], L.gene[ok]); assert K[2] == "GTeX_Finemapped"
    named = set(L.studyLocusId[(row >= 0) & (A > 0).any(1) & (L.pip > 0)]); P = P[P.studyLocusId.isin(named)].reset_index(drop=True); U, P = units(P); grid = np.load(REPO / "results/v127_selection_cost/grid_cs2g.npz", allow_pickle=False)["G"]; G.update(L=L, P=P, A=A, GT=None, key=pd.factorize(L.vid.astype(str) + "|" + L.snp)[0], pip=L.pip.to_numpy(float), row=row, Grid=grid, mv=mv, st=None, tb=(M.dbody * 1e8 + M.dtss).to_numpy(float))
    with mp.get_context("fork").Pool(5) as p:
        z = {w: (o, t) for w, o, t in p.imap_unordered(cs_world, WORLDS)}
    np.savez_compressed(OUT / "choose_credit_cs2g.npz", C=np.array([z[w][0] for w in WORLDS]), tied=np.array([z[w][1] for w in WORLDS]), noQ=grid[:, 2] == 0, weight=grid[:, 2] / np.maximum(grid.sum(1), 1e-9), raw=grid); U.to_parquet(OUT / "choose_units_cs2g.parquet", index=False); print("cs2g", U.groupby("type").size().to_dict(), np.array([z[w][0] for w in WORLDS]).shape)


def units(P):
    from v102_lib import gene_clusters
    from v132_02_data import groups
    gm = groups(); P["cl"] = gene_clusters([sorted({g, *b}) for g, b in zip(P.gene, P.body)]); P["u"] = P.groupby(["type", "gene"], sort=True).ngroup(); U = P.groupby("u").agg(type=("type", "first"), gene=("gene", "first"), n=("gene", "size"), cl=("cl", "first"), group=("chromosome", lambda x: gm[x.iloc[0]])).reset_index(drop=True); return U, P


# ------------------------------------------------------------------------------------------------ l2g credit
def l2_fit(a):
    import xgboost as xgb
    s, r, seed, g = a; D = G["D"]; p = D["pub0"]; k = p["grp"] != g; f = G["sets"][s]; b = xgb.train({**R3.XGB, **REG[r], "seed": seed}, xgb.DMatrix(p["X"][k][:, f], p["y"][k]), 100); te = G["te"][g]; return a, np.array([b.predict(xgb.DMatrix(G["XW"][w][te][:, f])) for w in range(len(WORLDS))], np.float32)


def l2_credit():
    D = G["D"] = R3.load("l2g"); U = D["U"]; keep = np.nonzero(np.isin(D["ty"], LIT + X["l2g"]))[0]; rows = np.nonzero(np.isin(D["r_u"], keep))[0]; loc = np.unique(D["r_locus"][rows]); lg = np.zeros(len(D["sl"]), int); lg[D["r_locus"][rows]] = D["gr"][D["r_u"][rows]]
    sys.path[:0] = [str(REPO / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits")]
    import v113_lib as T
    from v132_02_data import groups
    gm = groups(); feats = [str(f) for f in D["feats"]]; tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); tr["grp"] = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome).astype(str).map(gm).fillna(-1).astype(int); D["pub0"] = {"X": tr[feats].to_numpy(np.float32), "y": tr.goldStandardSet.to_numpy(), "grp": tr.grp.to_numpy()}
    W = [(D["X"], None)] + [R3.false_world(D, m, j) for m in MODES for j in range(NM)]; G["XW"] = [w[0] for w in W]; use = np.isin(np.repeat(np.arange(len(D["sl"])), D["n"]), loc); rl = np.repeat(np.arange(len(D["sl"])), D["n"]); G["te"] = {g: np.nonzero(use & (lg[rl] == g))[0] for g in range(8)}; F = T.FAMILIES; geo = F["DIST"] + F["CONTEXT"]; q = {k: F[k] for k in ("PQTL", "EQTL", "SQTL")}; Q = sum(q.values(), []); S = {"ALL": geo + F["VEP"] + Q, "POS": geo, "VEP": F["VEP"], "QTL": Q, "POS+VEP": geo + F["VEP"], "POS+QTL": geo + Q, "VEP+QTL": F["VEP"] + Q, **{f"ALL-{k}": [f for f in geo + F["VEP"] + Q if f not in v] for k, v in q.items()}}; G["sets"] = {k: [i for i, f in enumerate(feats) if f in set(v)] for k, v in S.items()}
    pr = {(s, r): np.zeros((len(WORLDS), len(rl)), np.float32) for s in S for r in REG}; jobs = [(s, r, z, g) for s in S for r in REG for z in (101, 102, 103) for g in range(8)]
    with mp.get_context("fork").Pool(6) as p:
        for n, ((s, r, z, g), y) in enumerate(p.imap_unordered(l2_fit, jobs)):
            pr[(s, r)][:, G["te"][g]] += y / 3
            if n % 120 == 119:
                print("fits", n + 1, "of", len(jobs), flush=True)
    lo = {k: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6))) for k, v in pr.items()}; del pr; cfg = [("joint", s, r, 0, 0, 0) for r in REG for s in S] + [("blend", "", r, a / 10, b / 10, (10 - a - b) / 10) for r in REG for a, b in itertools.product(range(11), repeat=2) if a + b <= 10]
    ol = D["r_locus"][rows]; ru = np.searchsorted(keep, D["r_u"][rows]); isx = np.isin(D["ty"][D["r_u"][rows]], X["l2g"]); C = np.empty((len(WORLDS), len(keep), len(cfg)), np.float16); tied = np.empty((len(WORLDS), len(cfg))); sel = np.concatenate([np.arange(D["start"][x], D["start"][x] + D["n"][x]) for x in ol])
    for w in range(len(WORLDS)):
        hit = D["r_hit"][rows].copy()
        if w:
            t = W[w][1]; m = np.where(hit >= 0, t[np.maximum(hit, 0)], -1); hit = np.where(isx, np.where(m >= 0, m, -9), hit)
        for j, (k, s, r, a, b, c) in enumerate(cfg):
            y = lo[(s, r)][w] if k == "joint" else a * lo[("POS", r)][w] + b * lo[("VEP", r)][w] + c * lo[("QTL", r)][w]; cr, ti, _ = R3.credit(D, ol, hit, y[sel]); C[w, :, j] = unit_mean(cr.astype(float), hit != -9, ru, len(keep)); tied[w, j] = ti.mean()
    g = pd.DataFrame(cfg, columns=["kind", "features", "reg", "w_position", "w_variant_effect", "w_qtl"]); no = (g.features.isin(["POS", "VEP", "POS+VEP"]) | ((g.kind == "blend") & (g.w_qtl == 0))).to_numpy(); np.savez_compressed(OUT / "choose_credit_l2g.npz", C=C, tied=tied, noQ=no, weight=np.where(g.kind == "blend", g.w_qtl, np.nan), raw=g[["w_position", "w_variant_effect", "w_qtl"]].to_numpy(float)); g.to_parquet(OUT / "choose_grid_l2g.parquet", index=False); U.iloc[keep][["type", "gene", "n", "cl", "group"]].reset_index(drop=True).to_parquet(OUT / "choose_units_l2g.parquet", index=False); print("l2g", U.iloc[keep].groupby("type").size().to_dict(), C.shape)


# ------------------------------------------------------------------------------------------------ selection
ARMS = {"LITTLE": ("L", "real"), "SHARED": ("S", "real"), "FALSEr": ("S", "random"), "FALSEb": ("S", "bystander"), "LWr": ("L", "random"), "LWb": ("L", "bystander")}


def choose(C, idx, mask):
    from scipy.sparse import csr_matrix
    n, m = idx.shape; s = np.asarray(csr_matrix((np.full(n * m, 1 / m, np.float32), idx.ravel(), np.arange(0, n * m + 1, m)), shape=(n, len(C))) @ C); s = np.where(mask, s, -1); t = (s >= s.max(1, keepdims=True) - 1e-6).astype(np.float32); return t / t.sum(1, keepdims=True)


def sel_job(a):
    """One test type and held-out group: sums of credit over test genes, for the point (row 0) and every replicate, per arm, with and without the shared evidence allowed."""
    fam, T, g = a; C, U, ok, no, wb = (G[k] for k in ("C", "U", "ok", "no", "wb")); ty, gr, cl = U.type.to_numpy(), U.group.to_numpy(), U.cl.to_numpy(); rng = np.random.default_rng([SEED, LIT.index(T), g]); te = np.nonzero((ty == T) & (gr == g))[0]; ow = np.nonzero(np.isin(ty, X[fam]) & (gr == g))[0]; nr = len(wb); pool = {"L": np.nonzero(np.isin(ty, R3.LITTLE[T]) & (gr != g))[0], "S": np.nonzero(np.isin(ty, X[fam]) & (gr != g))[0]}; res = {}; conf = {}
    for arm, (p, kind) in ARMS.items():
        num = np.zeros((2, 2, nr + 1)); den = np.zeros((2, nr + 1)); cf = np.zeros(C.shape[2])
        for j in range(1 if kind == "real" else NM):
            w = WORLDS.index(kind if kind == "real" else f"{kind}{j}"); step = 1 if kind == "real" else NM; po = pool[p][ok[w][pool[p]]]; Cw = np.nan_to_num(C[w]).astype(np.float32); mL = min(R3.M, len(pool["L"])); k0 = np.array([rng.choice(po, mL, replace=False) for _ in range(K0 // step)]); ri = np.arange(j, nr, step); kb = []
            for r in ri:
                b = np.repeat(po, wb[r][cl[po]]); kb.append(rng.choice(b, mL, replace=len(b) < mL))
            idx = np.vstack([k0, np.array(kb)]); own = ow if p == "S" else te; own = own[ok[w][own]]
            for q, mask in enumerate((np.ones(C.shape[2], bool), no)):
                t = choose(Cw, idx, mask); t0, tb = t[:len(k0)].mean(0), t[len(k0):]
                if q == 0:
                    cf += t0 / step
                for e, (ix, Ce) in enumerate(((te, G["C0"]), (own, Cw))):
                    v = Ce[ix]; num[q, e, 0] += (v @ t0).sum() / step; num[q, e, 1 + ri] += ((tb @ v.T) * wb[ri][:, cl[ix]]).sum(1)
                    if q == 0:
                        den[e, 0] += len(ix) / step; den[e, 1 + ri] += wb[ri][:, cl[ix]].sum(1)
        res[arm] = (num, den); conf[arm] = cf * len(te)
    return T, g, res, conf


def select(fam, dry):
    z = np.load(OUT / f"choose_credit_{fam}.npz", allow_pickle=False); U = pd.read_parquet(OUT / f"choose_units_{fam}.parquet"); C = z["C"]; u, i = np.unique(U.cl, return_inverse=True); U["cl"] = i
    if dry:  # type names permuted over genes within groups, true world everywhere: costs and rewards must be near those of one common label type
        r = np.random.default_rng(3); t = U.type.to_numpy().copy()
        for g in range(8):
            k = np.nonzero(U.group == g)[0]; t[k] = t[r.permutation(k)]
        U["type"] = t; C = np.repeat(C[:1], len(C), 0)
    rng = np.random.default_rng(SEED); wb = np.array([np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(200 if dry else R)]); G.update(C=C, C0=np.nan_to_num(C[0]).astype(np.float32), U=U, ok=[np.isfinite(c[:, 0]) for c in C], no=z["noQ"], wb=wb)
    with mp.get_context("fork").Pool(int(os.environ.get("V132_PROC", 6))) as p:
        Z = p.starmap(sel_wrap, [(fam, T, g) for T in LIT for g in range(8)], chunksize=1)
    con = {"cost, true evidence": ("LITTLE", "SHARED"), "cost, false evidence (random)": ("LITTLE", "FALSEr"), "cost, false evidence (bystander)": ("LITTLE", "FALSEb"), "cost, little-shared labels with false evidence (bystander)": ("LITTLE", "LWb")}; out = {}; ci = lambda d: [float(x) for x in np.percentile(d, [2.5, 97.5])]  # noqa: E731
    for gname, ts in {"PRIMARY": PRIM, **{t: [t] for t in LIT}}.items():
        S = {a: tuple(sum(x[2][a][k] for x in Z if x[0] in ts) for k in (0, 1)) for a in ARMS}; acc = {a: 100 * n / d for a, (n, d) in S.items()}; k = U.type.isin(ts); o = out[gname] = {"genes": int(k.sum()), "clusters": int(U.cl[k].nunique()), "accuracy_real": {a: float(v[0, 0, 0]) for a, v in acc.items()}, "accuracy_real_noQ": {a: float(v[1, 0, 0]) for a, v in acc.items()}, "accuracy_own": {a: float(v[0, 1, 0]) for a, v in acc.items()}, "cost": {}, "reward": {}}; pub = np.nan_to_num(C[0][k.to_numpy(), 0]).astype(float); o["accuracy_real"]["PUBLISHED"] = float(100 * pub.mean()); wp = wb[:, U.cl[k].to_numpy()]; bp = 100 * (wp @ pub) / wp.sum(1)
        for c, (a, b) in con.items():
            d = acc[a][0, 0] - acc[b][0, 0]; q = ci(d[1:]); o["cost"][c] = {"est": float(d[0]), "ci95": q, "sd": float(d[1:].std(ddof=1)), "word": R3.word(*q)}
        for a in ARMS:
            d = 100 * pub.mean() - acc[a][0, 0, 0]; q = ci(bp - acc[a][0, 0, 1:]); o["cost"][f"published minus {a}"] = {"est": float(d), "ci95": q, "word": R3.word(*q)}; d = acc[a][0, 1] - acc[a][1, 1]; q = ci(d[1:]); o["reward"][a] = {"est": float(d[0]), "ci95": q, "sd": float(d[1:].std(ddof=1)), "word": R3.word(*q, shown="rewards the evidence", none="no material reward")}
    cf = {a: sum(x[3][a] for x in Z if x[0] in PRIM) for a in ARMS}; cf = {a: v / v.sum() for a, v in cf.items()}; w = z["weight"]; raw = z["raw"]; f = np.isfinite(w); out["weight_on_shared_evidence"] = {a: float((v[f] * w[f]).sum() / v[f].sum()) for a, v in cf.items()}; out["tied_loci_pct"] = {a: float(100 * (v * z["tied"][0]).sum()) for a, v in cf.items()}
    if fam == "cs2g":
        out["geometric_mean_weights"] = {a: (10 ** (v @ np.log10(np.maximum(raw, .03)))).round(2).tolist() for a, v in cf.items()}
    p = Path(os.environ["V132_DRY_OUT"]) if dry else OUT; json.dump({"family": fam, "dry": dry, "M": R3.M, "draws": K0, "boot": len(wb), "moves": NM, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "results": out}, open(p / f"choose_{fam}.json", "w"), indent=1); print("finished", fam, "dry" if dry else "")


def sel_wrap(*a):
    return sel_job(a)


def counts(fam):
    z = np.load(OUT / f"choose_credit_{fam}.npz", allow_pickle=False); U = pd.read_parquet(OUT / f"choose_units_{fam}.parquet"); print(fam, "genes", U.groupby("type").size().to_dict(), "settings without the shared evidence", int(z["noQ"].sum()), "of", len(z["noQ"])); k = U.type.isin(PRIM); s = U[k].groupby("cl").size(); print("test genes", int(k.sum()), "clusters", len(s), "effective", round(float(s.sum() ** 2 / (s ** 2).sum())), "| genes whose QTL-built label can be moved, bystander move 0:", int(np.isfinite(z["C"][1 + NM][U.type.isin(X[fam]).to_numpy(), 0]).sum()), "of", int(U.type.isin(X[fam]).sum()))


if __name__ == "__main__":
    f, m = sys.argv[1:3]; {"credit": {"cs2g": cs_credit, "l2g": l2_credit}[f], "select": lambda: select(f, False), "dry": lambda: select(f, True), "counts": lambda: counts(f)}[m]()
