"""v143_01 — what makes CALDERA's separation work? (Amendment 51, experiments a to d). Main engine.
Training: the 151 CALDERA trait-gene pairs, MATCHED tables (v140_04 remedy_data: candidates and negative distances matched
pair by pair). SAMEm = the authors' separate non-coding credible set; NAIVEm = the coding credible set that named the gene.
Model: logistic regression with ridge penalty LAM on standardised slopes (LAM = 1, the project's convention, = sklearn C=1 of
Amendment 39's logistic model), fixed before any outcome.
Arms (each changes ONE thing against SAMEm or NAIVEm):
  a  NAIVEm_RP    NAIVEm with the labelled gene's distance swapped with the gene at the distance rank the same gene has at
                  its SAMEm locus (position randomised to the separated design's distribution, pair by pair)
     NAIVEm_RP_noC  the same without the coding feature
     SAMEm_NEAR   SAMEm with the labelled gene's distance swapped with the nearest gene's (position bias added)
  b  MIX25, MIX50, MIX75  that share of the 151 pairs at the coding signal, the rest at the authors' locus (redrawn per draw)
  c  SAMEm_noD, NAIVEm_noD, SAMEm_noP, NAIVEm_noP  without the distance feature / without PoPS (identity check at
                  noncoding loci, where only PoPS and distance vary within a locus)
  sensitivity  SAMEm_l10, NAIVEm_l10, NAIVEm_RP_l10 (LAM 10); SAMEm_cv, NAIVEm_cv, NAIVEm_RP_cv, SAMEm_NEAR_cv (LAM chosen per
                  arm by leave-one-chromosome-group-out log loss on the arm's own training pairs; no test label)
Readouts: theta = atan2(slope of distance, slope of PoPS) in degrees, fitted on all 151 pairs, intervals over 2 Mb windows of
the training genes; top-1 accuracy at test loci (frozen v129 labels, coincidence <= 0.25, each gene once per type), five
chromosome splits, joint window bootstrap of training pairs and test genes; replicates 0-19 have unit weights (MIX draws).
Usage: v143_01_caldera.py <lambda|theta|run K NB|curve|summary K> [--random]. Writes results/v143_caldera_mechanism/caldera_*.
--random: every test label replaced by a random candidate of its locus (rehearsal; no real label read).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v143_caldera_mechanism/ (F68); amendments named in its code: Amendment 51, Amendment 39.
  Run: .venv/bin/python code/6_remedies/v143_caldera_mechanism/v143_01_caldera.py run 5 1000  (log logs/v143_caldera_run.log; runtime not recorded)
  Run: .venv/bin/python code/6_remedies/v143_caldera_mechanism/v143_01_caldera.py curve  (log logs/v143_caldera_curve.log; runtime not recorded)
  Run: .venv/bin/python code/6_remedies/v143_caldera_mechanism/v143_01_caldera.py theta 1000  (log logs/v143_caldera_theta.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v143/v143_01_caldera.py
End of reproduction notes.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v143_caldera_mechanism"; RND = "--random" in sys.argv
_s = importlib.util.spec_from_file_location("v140v", REPO / "code/4_consequences/v140_coding_sharing/v140_04_verify.py"); V = importlib.util.module_from_spec(_s); _s.loader.exec_module(V)
TESTS = ["CRISPRI", "METAB", "MENDEL"]; LAM = 1.0; NPOINT = 20; GRID = (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
COLS = {"all": [0, 1, 2, 3], "noC": [0, 1, 3], "noD": [0, 2, 3], "noP": [1, 2, 3]}
ARMS = {"SAMEm": ("samem", "all", LAM), "NAIVEm": ("naivem", "all", LAM), "NAIVEm_RP": ("naivem_rp", "all", LAM), "NAIVEm_RP_noC": ("naivem_rp", "noC", LAM), "SAMEm_NEAR": ("samem_near", "all", LAM),
        "MIX25": ("mix25", "all", LAM), "MIX50": ("mix50", "all", LAM), "MIX75": ("mix75", "all", LAM),
        "SAMEm_noD": ("samem", "noD", LAM), "NAIVEm_noD": ("naivem", "noD", LAM), "SAMEm_noP": ("samem", "noP", LAM), "NAIVEm_noP": ("naivem", "noP", LAM),
        "SAMEm_l10": ("samem", "all", 10.0), "NAIVEm_l10": ("naivem", "all", 10.0), "NAIVEm_RP_l10": ("naivem_rp", "all", 10.0),
        "SAMEm_cv": ("samem", "all", "cv"), "NAIVEm_cv": ("naivem", "all", "cv"), "NAIVEm_RP_cv": ("naivem_rp", "all", "cv"), "SAMEm_NEAR_cv": ("samem_near", "all", "cv")}
# first minus second; positive = the second does worse
CON = {"cost of training at the coding signal (matched)": ("SAMEm", "NAIVEm"), "a: cost left when position is randomised at the coding signal": ("SAMEm", "NAIVEm_RP"), "a: the same without the coding feature": ("SAMEm", "NAIVEm_RP_noC"),
       "a: cost created by moving the label to the nearest gene in the authors' design": ("SAMEm", "SAMEm_NEAR"), "a: randomising position at the coding signal (gain)": ("NAIVEm_RP", "NAIVEm"),
       "b: 25% at the coding signal": ("SAMEm", "MIX25"), "b: 50%": ("SAMEm", "MIX50"), "b: 75%": ("SAMEm", "MIX75"),
       "c: without distance": ("SAMEm_noD", "NAIVEm_noD"), "c: without PoPS": ("SAMEm_noP", "NAIVEm_noP"),
       "ridge 10: cost": ("SAMEm_l10", "NAIVEm_l10"), "ridge 10: cost left after randomising position": ("SAMEm_l10", "NAIVEm_RP_l10"), "cv ridge: cost": ("SAMEm_cv", "NAIVEm_cv"), "cv ridge: cost left after randomising position": ("SAMEm_cv", "NAIVEm_RP_cv"), "cv ridge: cost created by the nearest label": ("SAMEm_cv", "SAMEm_NEAR_cv")}
SETS = {"NONCODING with burden": (TESTS + ["BURDEN"], ["NC"]), "NONCODING": (TESTS, ["NC"]), "BURDEN, noncoding": (["BURDEN"], ["NC"]), "CRISPRI, noncoding": (["CRISPRI"], ["NC"]), "MENDEL, noncoding": (["MENDEL"], ["NC"]), "METAB, noncoding": (["METAB"], ["NC"]),
        "SUBTHRESHOLD with burden": (TESTS + ["BURDEN"], ["SUB"]), "CODING with burden": (TESTS + ["BURDEN"], ["COD"])}


# ------------------------------------------------------------------------------------------------------------ tables
def swap_to_rank(x, y, pid, target):
    """Within each pair, swap the distance feature (column 1) of the positive with that of the gene at rank target[pair] (1 = nearest)."""
    x = x.copy()
    for p in np.unique(pid):
        k = np.nonzero(pid == p)[0]; D = x[k, 1]; o = k[np.argsort(-D, kind="stable")]; t = o[min(int(target[p]), len(k)) - 1]; h = k[y[k] == 1][0]; x[[h, t], 1] = x[[t, h], 1]
    return x


def tables():
    d, X, Pp, A, near, wmap, prof = V.remedy_data(); T = {"samem": A["samem"], "naivem": A["naivem"]}
    xs, ys, ps = A["samem"]; df = pd.DataFrame({"p": ps, "D": xs[:, 1], "y": ys}); rk = df.assign(r=df.groupby("p").D.rank(ascending=False, method="min")).query("y == 1").set_index("p").r.reindex(range(len(Pp))).to_numpy()
    xn, yn, pn = A["naivem"]; T["naivem_rp"] = (swap_to_rank(xn, yn, pn, rk), yn, pn); T["samem_near"] = (swap_to_rank(xs, ys, ps, np.ones(len(Pp))), ys, ps)
    return d, X, Pp, T, wmap, rk


def mixed(T, share, rng, npairs):
    """share of the pairs from the coding-signal table, the rest from the authors' table."""
    c = np.zeros(npairs, bool); c[rng.permutation(npairs)[:int(round(share * npairs))]] = True; (xa, ya, pa), (xb, yb, pb) = T["samem"], T["naivem"]; ka, kb = ~c[pa], c[pb]
    return np.vstack([xa[ka], xb[kb]]), np.r_[ya[ka], yb[kb]], np.r_[pa[ka], pb[kb]]


def table_of(T, src, rng, npairs):
    return mixed(T, int(src[3:]) / 100, rng, npairs) if src.startswith("mix") else T[src]


def cv_lambda(x, y, pid, pg, cols):
    """LAM with the smallest held-out log loss over chromosome groups of the training pairs (training labels only)."""
    best, out = None, {}
    for lam in GRID:
        ll = 0.0
        for g in np.unique(pg):
            tr, te = pg[pid] != g, pg[pid] == g; b = V.fit_ridge(x[tr][:, cols], y[tr], np.ones(int(tr.sum())), lam); xt = x[te][:, cols]; z = xt @ b
            # intercept-free ranking within loci: use the within-locus softmax log loss (the authors normalise within a locus)
            p = pid[te]; zz = pd.Series(z).groupby(p).transform(lambda v: v - np.logaddexp.reduce(v.to_numpy())).to_numpy(); ll -= float(zz[y[te] == 1].sum())
        out[lam] = ll
        if best is None or ll < out[best]:
            best = lam
    return best, out


def theta(b, cols):
    """angle of the (PoPS, distance) slope pair in degrees; NaN if either is not in the model."""
    if 0 not in cols or 1 not in cols:
        return float("nan")
    return float(np.degrees(np.arctan2(b[cols.index(1)], b[cols.index(0)])))


# ------------------------------------------------------------------------------------------------------------ theta
def run_lambda():
    """The penalty of the _cv arms, chosen on training labels only (before any outcome)."""
    d, X, Pp, T, wmap, rk = tables(); pg = Pp.chrom.astype(str).map(V.rsplit(d.chrom, 0)).to_numpy(); o = {}
    for a, (src, col, lam) in ARMS.items():
        if lam == "cv":
            x, y, p = T[src]; b, ll = cv_lambda(x, y, p, pg, COLS[col]); o[a] = {"chosen": b, "loss": {str(k): round(v, 3) for k, v in ll.items()}}
    json.dump(o, open(OUT / "caldera_lambda.json", "w"), indent=1); print(json.dumps({a: v["chosen"] for a, v in o.items()}))


def run_theta(nb=1000):
    d, X, Pp, T, wmap, rk = tables(); n = len(Pp); pw = Pp.ensgid.map(wmap).fillna(Pp.ensgid).to_numpy(); wu, wi = np.unique(pw, return_inverse=True); pg = Pp.chrom.astype(str).map(V.rsplit(d.chrom, 0)).to_numpy()
    lam_cv = {a: (v["chosen"], v["loss"]) for a, v in json.load(open(OUT / "caldera_lambda.json")).items()}
    rng = np.random.default_rng(5101); W = np.vstack([np.ones(n)] * NPOINT + [rng.multinomial(len(wu), np.full(len(wu), 1 / len(wu)))[wi] for _ in range(nb)]).astype(float); TH = {a: np.zeros(len(W)) for a in ARMS}; B = {a: [] for a in ARMS}
    for r, w in enumerate(W):
        dr = np.random.default_rng([5102, r])
        for a, (src, col, lam) in ARMS.items():
            x, y, p = table_of(T, src, dr, n); c = COLS[col]; ww = w[p]; k = ww > 0; L = lam_cv[a][0] if lam == "cv" else lam; b = V.fit_ridge(x[k][:, c], y[k], ww[k], L); TH[a][r] = theta(b, c)
            if r < NPOINT:
                B[a].append(b.tolist())
    np.savez_compressed(OUT / f"caldera_theta{'_random' if RND else ''}.npz", **{a: v for a, v in TH.items()})
    o = {"lambda_cv": {a: v[0] for a, v in lam_cv.items()}, "theta": {}, "slopes_point (PoPS, distance, coding, n genes; mean over point draws)": {a: np.mean(v, 0).round(4).tolist() for a, v in B.items()}}
    for a, v in TH.items():
        o["theta"][a] = {"point": float(np.mean(v[:NPOINT])), "ci95": [float(t) for t in np.nanpercentile(v[NPOINT:], [2.5, 97.5])]}
    t0, t1 = TH["SAMEm"], TH["NAIVEm"]
    for nm, a in (("F_necessary (share of the shift removed by randomising position)", "NAIVEm_RP"), ("F_necessary without the coding feature", "NAIVEm_RP_noC"), ("F_necessary, ridge 10", "NAIVEm_RP_l10"), ("F_necessary, cv ridge", "NAIVEm_RP_cv")):
        s0, s1 = (TH["SAMEm_l10"], TH["NAIVEm_l10"]) if "ridge 10" in nm else (TH["SAMEm_cv"], TH["NAIVEm_cv"]) if "cv" in nm else (t0, t1); f = (s1 - TH[a]) / (s1 - s0)
        o[nm] = {"point": float((np.mean(s1[:NPOINT]) - np.mean(TH[a][:NPOINT])) / (np.mean(s1[:NPOINT]) - np.mean(s0[:NPOINT]))), "ci95": [float(t) for t in np.percentile(f[NPOINT:], [2.5, 97.5])], "word": fword(*np.percentile(f[NPOINT:], [2.5, 97.5]))}
    for nm, a, s0, s1 in (("G_sufficient (share of the shift created by moving the label to the nearest gene)", "SAMEm_NEAR", "SAMEm", "NAIVEm"), ("G_sufficient, cv ridge", "SAMEm_NEAR_cv", "SAMEm_cv", "NAIVEm_cv")):
        g = (TH[a] - TH[s0]) / (TH[s1] - TH[s0]); o[nm] = {"point": float((np.mean(TH[a][:NPOINT]) - np.mean(TH[s0][:NPOINT])) / (np.mean(TH[s1][:NPOINT]) - np.mean(TH[s0][:NPOINT]))), "ci95": [float(t) for t in np.percentile(g[NPOINT:], [2.5, 97.5])], "word": fword(*np.percentile(g[NPOINT:], [2.5, 97.5]))}
    z0 = float(np.mean(T["samem"][0][T["samem"][1] == 1, 1] >= -3.0 - 1e-9)); o["b: share of labels at distance 0"] = {str(s): z0 * (1 - s) + s for s in (0, .25, .5, .75, 1)}  # D = -log10(dist + 1e3) is -3 at distance 0
    json.dump(o, open(OUT / f"caldera_theta{'_random' if RND else ''}.json", "w"), indent=1); print(json.dumps({k: v for k, v in o.items() if k != "lambda_cv"}, indent=1))


def fword(lo, hi):
    return "explains most of the shift" if lo > 0.5 else "explains little of the shift" if hi < 0.5 else "undecided"


# ------------------------------------------------------------------------------------------------------------ accuracy
def tests(d, k, rnd):
    R = pd.read_parquet(OUT.parent / "v140_coding_sharing/caldera_labels.parquet"); R = R[(R.chance <= .25) & (R.type != "CRISPRI")].replace({"type": {"CRISPRI_ANY": "CRISPRI"}}); R = R[R.type.isin(TESTS + ["BURDEN"])].drop_duplicates(["type", "locus"]).reset_index(drop=True)
    mx = d.groupby("locus").coding.max(); R["stratum"] = np.select([mx.loc[R.locus].to_numpy() == 0, mx.loc[R.locus].to_numpy() <= .5], ["NC", "SUB"], "COD"); gm = V.rsplit(d.chrom, k); R["group"] = R.locus.map(d.groupby("locus").chrom.first()).astype(str).map(gm).astype(int)
    ix = pd.Series(np.arange(len(d)), index=pd.MultiIndex.from_arrays([d.locus, d.ensgid])); R["hit"] = ix.reindex(pd.MultiIndex.from_arrays([R.locus, R.gene])).fillna(-1).astype(int).to_numpy(); R = R[R.hit >= 0].reset_index(drop=True)
    if rnd:
        dl = d.groupby("locus").indices; r = np.random.default_rng(7700); R["hit"] = [int(r.choice(dl[l])) for l in R.locus]
    return R, gm


def run(k, nb):
    d, X, Pp, T, wmap, rk = tables(); n = len(Pp); R, gm = tests(d, k, RND); R["win"] = R.gene.map(wmap).fillna(R.gene); pg = Pp.chrom.astype(str).map(gm).to_numpy(); pw = Pp.ensgid.map(wmap).fillna(Pp.ensgid).to_numpy()
    wins = np.unique(np.r_[pw, R.win.to_numpy()]); wi = {w: i for i, w in enumerate(wins)}; pwi = np.array([wi[w] for w in pw]); rwi = np.array([wi[w] for w in R.win])
    rng = np.random.default_rng(5103); W = np.vstack([np.ones(len(wins))] * NPOINT + [rng.multinomial(len(wins), np.full(len(wins), 1 / len(wins))) for _ in range(nb)]).astype(float)
    lam_cv = json.load(open(OUT / "caldera_lambda.json"))
    dl = d.groupby("locus").indices; tb = d.dist.to_numpy(float); test = {}
    for g in range(7):
        kk = np.nonzero((R.group == g).to_numpy())[0]
        if len(kk):
            L = R.locus.to_numpy()[kk]; cand = np.concatenate([dl[l] for l in np.unique(L)]); test[g] = (kk, L, cand)
    H = {a: np.zeros((len(W), len(R)), np.int8) for a in ARMS}
    for r in range(len(W)):
        wp = W[r][pwi]; dr = np.random.default_rng([5104, k, r])
        for a, (src, col, lam) in ARMS.items():
            x, y, p = table_of(T, src, dr, n); c = COLS[col]; L_ = lam_cv[a]["chosen"] if lam == "cv" else lam
            for g, (kk, L, cand) in test.items():
                w = np.where((pg != g) & (wp > 0), wp, 0)[p]; s = w > 0; b = V.fit_ridge(x[s][:, c], y[s], w[s], L_); i, lu = V.top(X[cand][:, c] @ b, d.locus.to_numpy()[cand], tb[cand]); nm = dict(zip(lu, cand[i])); H[a][r, kk] = [nm[l] == h for l, h in zip(L, R.hit.to_numpy()[kk])]
        if r % 100 == 0:
            print("split", k, "replicate", r, flush=True)
    sfx = "_random" if RND else ""; np.savez_compressed(OUT / f"caldera_split{k}{sfx}.npz", W=W, rwi=rwi, **{f"hit_{a}": v for a, v in H.items()})
    if k == 0:
        R.to_parquet(OUT / f"caldera_tests{sfx}.parquet")


def word(lo, hi):
    return ("costs accuracy" + (", below the margin" if hi < 2 else "")) if lo > 0 else "opposite" if hi < 0 else "no material cost" if hi < 2 else "undecided"


def summary(ks):
    sfx = "_random" if RND else ""; R = pd.read_parquet(OUT / f"caldera_tests{sfx}.parquet"); Z = {k: np.load(OUT / f"caldera_split{k}{sfx}.npz") for k in ks}; out = {"splits": list(ks), "sets": {}}
    for s, (ty, st) in SETS.items():
        m = (R.type.isin(ty) & R.stratum.isin(st)).to_numpy(); q = R[m]; gi = q.groupby(["type", "gene"], sort=True).ngroup().to_numpy(); ng = int(gi.max() + 1) if len(gi) else 0
        if ng < 5:
            out["sets"][s] = {"genes": ng}; continue
        uw = pd.Series(Z[ks[0]]["rwi"][m]).groupby(gi).first().to_numpy(); acc = {}
        for k in ks:
            Wt = Z[k]["W"][:, uw]
            for a in ARMS:
                u = pd.DataFrame(Z[k][f"hit_{a}"][:, m].T.astype(float)).groupby(gi).mean().to_numpy().T; acc.setdefault(a, []).append(100 * (Wt * u).sum(1) / Wt.sum(1))
        A_ = {a: np.mean(v, 0) for a, v in acc.items()}; o = out["sets"][s] = {"genes": ng, "windows": int(len(np.unique(uw))), "accuracy": {a: float(v[:NPOINT].mean()) for a, v in A_.items()}, "contrasts": {}}
        for c, (x, y) in CON.items():
            dlt = A_[x] - A_[y]; lo, hi = np.percentile(dlt[NPOINT:], [2.5, 97.5]); o["contrasts"][c] = {"est": float(dlt[:NPOINT].mean()), "ci95": [float(lo), float(hi)], "word": word(lo, hi)}
        # b: proportionality (curvature of the dose curve; 0 under proportional cost)
        cur = A_["MIX50"] - (A_["SAMEm"] + A_["NAIVEm"]) / 2; lo, hi = np.percentile(cur[NPOINT:], [2.5, 97.5]); o["b: curvature (MIX50 minus the mean of 0% and 100%)"] = {"est": float(cur[:NPOINT].mean()), "ci95": [float(lo), float(hi)], "word": "not proportional" if lo > 0 or hi < 0 else "proportional within 1 point" if -1 < lo and hi < 1 else "undecided"}
    json.dump(out, open(OUT / f"caldera_accuracy{sfx}.json", "w"), indent=1); print(json.dumps({s: {k: v for k, v in o.items() if k != "accuracy"} for s, o in out["sets"].items() if s.startswith("NONCODING")}, indent=1)[:5000])


# ------------------------------------------------------------------------------------------------------------ d: deployment
def curve_and_bins():
    """A(theta) at noncoding test loci, and SAMEm against NAIVEm by where the labelled gene sits (split 0 fits, point draws)."""
    d, X, Pp, T, wmap, rk = tables(); R = pd.read_parquet(OUT / "caldera_tests.parquet"); Z = np.load(OUT / "caldera_split0.npz"); R = R.assign(i=np.arange(len(R)))
    dl = d.groupby("locus").indices; pops, dist = d.pops.to_numpy(float), d.dist.to_numpy(float); Dt = -np.log10(dist + 1e3); out = {"curve": {}, "bins": {}}
    for s, (ty, st) in (("NONCODING with burden", (TESTS + ["BURDEN"], ["NC"])), ("NONCODING", (TESTS, ["NC"])), ("BURDEN, noncoding", (["BURDEN"], ["NC"]))):
        q = R[R.type.isin(ty) & R.stratum.isin(st)]; gi = q.groupby(["type", "gene"], sort=True).ngroup().to_numpy(); acc = []
        for th in range(0, 181, 2):
            c, s_ = np.cos(np.radians(th)), np.sin(np.radians(th)); h = []
            for l, hit in zip(q.locus, q.hit):
                k = dl[l]; sc = c * pops[k] + s_ * Dt[k]; top = np.flatnonzero(sc == sc.max()); h.append(k[top[np.argmin(dist[k][top])]] == hit)
            acc.append((th, 100 * float(pd.Series(h).groupby(gi).mean().mean())))
        out["curve"][s] = acc
    q = R[R.type.isin(TESTS + ["BURDEN"]) & (R.stratum == "NC")].copy(); hd = dist[q.hit.to_numpy()]; md = np.array([dist[dl[l]].min() for l in q.locus]); mp = np.array([pops[dl[l]].max() for l in q.locus]); hp = pops[q.hit.to_numpy()]
    q["nearest"] = hd <= md; q["top_pops"] = hp >= mp; q["dbin"] = pd.cut(hd, [-1, 0, 1e4, 5e4, 1.5e5, 1e9], labels=["0", "0-10kb", "10-50kb", "50-150kb", ">150kb"]).astype(str)
    hs, hn = Z["hit_SAMEm"][:NPOINT].mean(0), Z["hit_NAIVEm"][:NPOINT].mean(0)
    for name, grp in (("nearest x top PoPS", q.nearest.astype(str) + " / " + q.top_pops.astype(str)), ("distance of the labelled gene", q.dbin)):
        for v, sub in q.groupby(grp):
            out["bins"].setdefault(name, {})[v] = {"loci": int(len(sub)), "SAMEm": float(100 * hs[sub.i].mean()), "NAIVEm": float(100 * hn[sub.i].mean())}
    json.dump(out, open(OUT / "caldera_curve_bins.json", "w"), indent=1); print(json.dumps(out["bins"], indent=1))


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "lambda":
        run_lambda()
    elif a == "theta":
        run_theta(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1000)
    elif a == "run":
        import multiprocessing as mp
        ks = list(range(int(sys.argv[2]))); nb = int(sys.argv[3])
        with mp.get_context("fork").Pool(len(ks)) as p:
            p.starmap(run, [(k, nb) for k in ks])
        summary(ks)
    elif a == "summary":
        summary(list(range(int(sys.argv[2]))))
    elif a == "curve":
        curve_and_bins()
