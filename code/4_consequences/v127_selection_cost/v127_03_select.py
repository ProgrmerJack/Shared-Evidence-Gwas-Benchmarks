"""v127_03 — the cost of choosing a setting on a benchmark that shares evidence with the method (analysis notes, Amendment 34).
For each test type and each chromosome, a setting is chosen on m genes of a tuning set on the OTHER chromosomes (highest mean credit, each gene once; ties averaged) and scored on the test genes of that chromosome.
Arms (what the tuning genes are): SHARED = labels from evidence the method uses; LITTLE = little-shared labels of another kind than the test type; MIX10 to MIX75 = that percentage of SHARED, the rest LITTLE; MATCHED = SHARED with the distance and coding profile of LITTLE;
OTHER_DATA = eQTL labels from other cohorts only (cs2g); OTHER_STRATEGY = same-study coding labels, which share with Exon / variant effect; PLACEBO = random nameable genes; LINKED = SHARED matched to LITTLE on whether the labelled gene carries the shared evidence (mechanism, not a control);
KIN = LITTLE plus the kindred type (coding for burden, burden for coding). PUBLISHED = the published setting, not tuned.
Modes: --counts (no test accuracy is printed), --dry (type names permuted over genes within chromosomes), --selftest, default = registered run. Usage: v127_03_select.py <cs2g|l2g> [mode]

Reproduction (see reproduce/manifest.yaml):
  Result: results/v127_selection_cost/ (F49, F51); amendments named in its code: Amendment 34, Amendment 7.
  Run: .venv/bin/python code/4_consequences/v127_selection_cost/v127_03_select.py l2g  (log logs/v127_03_l2g_filtered.log; runtime not recorded)
  Run: .venv/bin/python code/4_consequences/v127_selection_cost/v127_03_select.py cs2g  (log logs/v127_03_cs2g_filtered.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v127/v127_03_select.py
End of reproduction notes.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v127_selection_cost" / os.environ.get("V127_SET", "")
ALL4 = ["BURDEN", "CRISPRI", "METAB", "CODING_IND"]; PRIMARY = ["BURDEN", "CRISPRI", "METAB"]
LITTLE = {"BURDEN": ["CRISPRI", "METAB"], "CRISPRI": ["BURDEN", "CODING_IND", "METAB"], "METAB": ["BURDEN", "CODING_IND", "CRISPRI"], "CODING_IND": ["CRISPRI", "METAB"], "PROTEIN": ALL4}
FAM = {"cs2g": {"shared": ["GTEX"], "opp": ["GTEX", "EQTL_OTHER"], "link": "link_GTeX_Finemapped"}, "l2g": {"shared": ["EQTL", "SQTL", "PQTL"], "opp": ["EQTL", "SQTL", "PQTL"], "link": "link_QTL"}}
M, K0, R, KB, SEED, MARGIN = 250, 400, 1000, 2, 20261343, 2.0


def word(lo, hi):
    if lo > 0:
        return "cost shown, below the margin" if hi < MARGIN else "cost shown"
    return "opposite" if hi < 0 else "no material cost" if hi < MARGIN else "undecided"


def strata(U):
    return (np.where(U.nearest < 0.5, 2, np.where(U.inside >= 0.5, 0, 1)) * 2 + (U.coding >= 0.5)).to_numpy()


class Draws:
    """Tuning samples: m genes without replacement from the (resampled) list of tuning genes off the test chromosome. Returns counts per unit, one row per draw."""

    def __init__(self, U, fam, rng):
        self.U, self.f, self.rng = U, FAM[fam], rng; self.ty = U.type.to_numpy(); self.ch = U.chrom.to_numpy(); self.s = strata(U); self.k = (U[self.f["link"]].to_numpy() >= 0.5).astype(int); self.ix = {}

    def pool(self, types, c):
        if (key := (tuple(types), c)) not in self.ix:
            self.ix[key] = np.nonzero(np.isin(self.ty, types) & (self.ch != c))[0]
        return self.ix[key]

    def take(self, pool, w, n):
        e = np.repeat(pool, w[pool]); return e[self.rng.choice(len(e), n, replace=False, shuffle=False)] if len(e) >= n else self.rng.choice(e, n)

    def like(self, pool, w, ref, key):
        out = []; e = np.repeat(pool, w[pool]); ke = key[e]
        for s, n in zip(*np.unique(key[ref], return_counts=True)):
            z = e[ke == s]; z = z if len(z) else e; out.append(z[self.rng.choice(len(z), n, replace=False, shuffle=False)] if len(z) >= n else self.rng.choice(z, n))
        return np.concatenate(out)

    def arms(self, test, c, w, names):
        """One draw for every arm, all with the same number of genes."""
        sh, li = self.pool(self.f["shared"], c), self.pool(LITTLE.get(test, ALL4), c); m = int(min(M, w[li].sum(), w[sh].sum())); b = self.take(li, w, m); d = {"LITTLE": b}
        for a in names:
            if a == "SHARED":
                d[a] = self.take(sh, w, m)
            elif a.startswith("MIX"):
                q = round(m * int(a[3:]) / 100); d[a] = np.concatenate([self.take(sh, w, q), self.take(li, w, m - q)])
            elif a == "MATCHED":
                d[a] = self.like(sh, w, b, self.s)
            elif a == "LINKED":
                d[a] = self.like(sh, w, b, self.k)
            elif a == "KIN":
                d[a] = self.take(self.pool(sorted(set(LITTLE.get(test, ALL4)) | (set(ALL4) - {test})), c), w, m)
            elif a != "LITTLE":
                d[a] = self.take(self.pool({"OTHER_DATA": ["EQTL_OTHER"], "OTHER_STRATEGY": ["CODING_OWN"], "PLACEBO": ["PLACEBO"]}[a], c), w, m)
        return d


def choose(C, idx):
    """idx: draws x m unit indices. Returns the choice as weights over settings (ties share)."""
    from scipy.sparse import csr_matrix
    n, m = idx.shape; s = csr_matrix((np.ones(n * m, np.float32), idx.ravel(), np.arange(0, n * m + 1, m)), shape=(n, len(C))) @ C / m; t = (s >= s.max(1, keepdims=True) - 1e-6).astype(np.float32); return t / t.sum(1, keepdims=True)


def one_test(T):
    """All arms for one test type. The resampled gene clusters (wb) are the same for every test type; the tuning draws have their own seed."""
    C, U, fam, names, extra, seed, boots, k0, wb, order = G_["a"]; D = Draws(U, fam, np.random.default_rng([seed, order.index(T)])); one, n = np.ones(len(U), np.int32), U.n.to_numpy(float); arms = [*names, "PUBLISHED"]; mats = {"credit": (C, np.ones(len(U))), "rows": (C, n), **extra}
    num = {k: np.zeros((boots, len(arms))) for k in mats}; den = {k: np.zeros(boots) for k in mats}; unit = np.full((len(arms), len(U)), np.nan); ex = {k: np.zeros((len(arms), 2)) for k in extra}; conf = np.zeros((len(arms), C.shape[1]))
    for c in np.unique(U.chrom[U.type == T]):
        te = np.nonzero(((U.type == T) & (U.chrom == c)).to_numpy())[0]; L = [D.arms(T, c, one, names) for _ in range(k0)] + [D.arms(T, c, wb[r], names) for r in range(boots) for _ in range(KB)]
        for i, a in enumerate(arms):
            if a == "PUBLISHED":
                t0 = np.zeros((1, C.shape[1]), np.float32); t0[0, 0] = 1; tb = np.repeat(t0, boots, 0)
            else:
                t0 = choose(C, np.array([x[a] for x in L[:k0]])).mean(0, keepdims=True); sz = np.array([len(x[a]) for x in L[k0:]]); tb = np.empty((boots * KB, C.shape[1]), np.float32)
                for z in np.unique(sz):
                    q = np.nonzero(sz == z)[0]; tb[q] = choose(C, np.array([L[k0 + j][a] for j in q]))
                tb = tb.reshape(boots, KB, -1).mean(1)
            conf[i] += t0[0] * len(te); unit[i, te] = C[te] @ t0[0]
            for k, (X, wu) in mats.items():
                if k in extra:
                    ex[k][i] += [(X[te] @ t0[0] * wu[te]).sum(), wu[te].sum()]
                num[k][:, i] += ((tb @ X[te].T) * (wb[:, te] * wu[te])).sum(1)
                if i == 0:
                    den[k] += (wb[:, te] * wu[te]).sum(1)
    print(fam, T, "done", flush=True); return T, unit, {k: ex[k][:, 0] / np.maximum(ex[k][:, 1], 1e-9) for k in extra}, (num, den), conf / conf.sum(1, keepdims=True)


G_ = {}


def run(C, U, fam, tests, names, extra, seed, boots=R, k0=K0):
    """extra: {name: (units x settings matrix, weight per unit)} averaged like credit. Test types run in 4 forked processes."""
    import multiprocessing as mp
    rng = np.random.default_rng(seed); cl, inv = np.unique(U.cl, return_inverse=True); wb = np.array([np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl))[inv] for _ in range(boots)]).astype(np.int32); G_["a"] = (C, U, fam, names, extra, seed, boots, k0, wb, list(tests))
    with mp.get_context("fork").Pool(4) as p:
        z = {x[0]: x[1:] for x in p.imap_unordered(one_test, tests, chunksize=1)}
    return [*names, "PUBLISHED"], *({T: z[T][i] for T in tests} for i in range(4))


def summary(U, arms, unit, pt, bt, groups, contrasts, extra):
    n = U.n.to_numpy(float); out = {}; ci = lambda x: [float(v) for v in np.percentile(x[np.isfinite(x)], [2.5, 97.5])] if np.isfinite(x).any() else [None, None]  # noqa: E731
    for g, ts in groups.items():
        o = out[g] = {"genes": int(sum((U.type == t).sum() for t in ts)), "rows": int(sum(U.n[U.type == t].sum() for t in ts)), "clusters": int(U.cl[U.type.isin(ts)].nunique())}
        for k in ("credit", "rows", "types_equal"):
            if k == "types_equal":
                p = np.mean([100 * np.nanmean(unit[t][:, (U.type == t).to_numpy()], 1) for t in ts], axis=0); b = np.mean([100 * bt[t][0]["credit"] / bt[t][1]["credit"][:, None] for t in ts], axis=0)
            else:
                w = np.ones(len(U)) if k == "credit" else n; z = [(unit[t][:, (U.type == t).to_numpy()], w[(U.type == t).to_numpy()]) for t in ts]; p = 100 * sum((a * v).sum(1) for a, v in z) / sum(v.sum() for _, v in z); b = 100 * sum(bt[t][0][k] for t in ts) / sum(bt[t][1][k] for t in ts)[:, None]
            o[k] = {"accuracy": dict(zip(arms, map(float, p))), "contrasts": {}}
            for x, y in contrasts:
                if x in arms and y in arms:
                    d = b[:, arms.index(x)] - b[:, arms.index(y)]; c = ci(d); e = float(p[arms.index(x)] - p[arms.index(y)]); o[k]["contrasts"][f"{x} - {y}"] = {"est": e, "ci95": c, "word": word(*c) if c[0] is not None else None, "boot_mean": float(np.nanmean(d))}
        for k in extra:
            if len(ts) == 1 or k.startswith("follow"):
                wu = extra[k][1]; tot = np.array([wu[(U.type == t).to_numpy()].sum() for t in ts]); p = 100 * sum(pt[t][k] * v for t, v in zip(ts, tot)) / tot.sum(); b = 100 * sum(bt[t][0][k] for t in ts) / sum(bt[t][1][k] for t in ts)[:, None]
                o[k] = {"eligible_rows": float(tot.sum()), "share": dict(zip(arms, map(float, p))), "contrasts": {f"{x} - {y}": {"est": float(p[arms.index(x)] - p[arms.index(y)]), "ci95": ci(b[:, arms.index(x)] - b[:, arms.index(y)])} for x, y in contrasts if x in arms and y in arms}}
    return out


def load(fam):
    z = np.load(OUT / f"credit_{fam}.npz", allow_pickle=False); g = np.load(OUT / f"grid_{fam}.npz", allow_pickle=False); U = pd.read_parquet(OUT / f"units_{fam}.parquet"); ex = {k: (g[k], g["elig_" + k[7:]]) for k in g.files if k.startswith("follow_")}; return z, g, U, ex


def counts(fam):
    """Label-free: how often the setting chosen on SHARED names another gene than the one chosen on LITTLE at the test loci. Reads tuning labels of other chromosomes, prints no test accuracy."""
    z, g, U, _ = load(fam); C = z["C"]; pick = z["pick"]; R_ = pd.read_parquet(OUT / f"unit_rows_{fam}.parquet"); loc = pd.Index(z["test_sl"]); rng = np.random.default_rng(7); D = Draws(U, fam, rng); one = np.ones(len(U), np.int32); out = {}
    for T in [*PRIMARY, "CODING_IND", "PROTEIN"]:
        dis = np.zeros(len(U)); arms = [a for a in ("SHARED", "MATCHED", "KIN", "OTHER_DATA", "PLACEBO") if not (a == "OTHER_DATA" and fam == "l2g")]; dd = {a: np.zeros(len(U)) for a in [*arms, "PUBLISHED"]}; ms = []
        for c in np.unique(U.chrom[U.type == T]):
            r = R_[(R_.type == T) & (R_.chromosome == c)]; li = loc.get_indexer(r.studyLocusId); L = [D.arms(T, c, one, arms) for _ in range(40)]; ms.append(len(L[0]["LITTLE"])); b = choose(C, np.array([x["LITTLE"] for x in L])).argmax(1)
            for a in dd:
                q = choose(C, np.array([x[a] for x in L])).argmax(1) if a != "PUBLISHED" else np.zeros(40, int); dd[a] += np.bincount(r.ui, (pick[li][:, b] != pick[li][:, q]).mean(1), len(U)) / U.n
        k = (U.type == T).to_numpy(); s = U[k].groupby("cl").size(); out[T] = {"genes": int(k.sum()), "rows": int(U.n[k].sum()), "clusters": len(s), "effective": float(s.sum() ** 2 / (s ** 2).sum()), "m": int(min(ms)), **{f"differs_{a}": float(100 * v[k].mean()) for a, v in dd.items()}}
    p = U.type.isin(PRIMARY).to_numpy(); s = U[p].groupby("cl").size(); eff = s.sum() ** 2 / (s ** 2).sum(); d = sum(out[t]["differs_SHARED"] * out[t]["genes"] for t in PRIMARY) / p.sum(); out["PRIMARY"] = {"genes": int(p.sum()), "clusters": len(s), "effective": float(eff), "differs_SHARED": d, "half_width_worst": float(1.96 * 100 * np.sqrt(d / 100 / eff))}
    a4 = U.type.isin(ALL4).to_numpy(); s = U[a4].groupby("cl").size(); eff = s.sum() ** 2 / (s ** 2).sum(); d = sum(out[t]["differs_SHARED"] * out[t]["genes"] for t in ALL4) / a4.sum(); out["ALL_LITTLE"] = {"genes": int(a4.sum()), "clusters": len(s), "effective": float(eff), "differs_SHARED": d, "half_width_worst": float(1.96 * 100 * np.sqrt(d / 100 / eff))}
    prof = U.assign(inside=U.inside >= .5, nearest=U.nearest >= .5, coding=U.coding >= .5).groupby("type").agg(genes=("n", "size"), rows=("n", "sum"), nearest=("nearest", "mean"), inside=("inside", "mean"), coding=("coding", "mean"), **{x: (x, "mean") for x in U.columns if x.startswith("link_")}).round(3)
    print(prof.to_string()); print(pd.DataFrame(out).round(2).to_string()); json.dump({"profile": prof.reset_index().to_dict("records"), "counts": out}, open(OUT / f"counts_{fam}.json", "w"), indent=1)


def selftest():
    for a, w in (((0.5, 3), "cost shown"), ((0.2, 1.5), "cost shown, below the margin"), ((-1, 1.9), "no material cost"), ((-1, 3), "undecided"), ((-3, -0.1), "opposite")):
        assert word(*a) == w
    r = np.random.default_rng(1); rec = [(t, f"{t}{i}", str(1 + i % 8)) for t, k in (("GTEX", 1500), ("EQTL_OTHER", 600), ("CODING_OWN", 400), ("PLACEBO", 800), ("BURDEN", 500), ("CRISPRI", 180), ("METAB", 110), ("CODING_IND", 500)) for i in range(k)]; U = pd.DataFrame(rec, columns=["type", "gene", "chrom"]); U["n"] = 1; U["nearest"] = r.random(len(U)) < .6; U["inside"] = U.nearest & (r.random(len(U)) < .7); U["coding"] = r.random(len(U)) < .2; U["cl"] = np.arange(len(U)); U["link_GTeX_Finemapped"] = (r.random(len(U)) < .4).astype(float)
    # case 1: accuracy of a setting x in 0..1 is the same for all types -> no cost. case 2: shared labels are best at x = 0.9, the others at 0.3, where the loss from 0.3 to 0.9 is 8 points. case 3: the gap exists only through the profile (non-nearest genes prefer 0.9, shared labels hold more of them) -> MATCHED removes it
    x = np.linspace(0, 1, 60); res = {}
    for case in (1, 2, 3):
        V = U.copy(); sh = V.type.isin(["GTEX"]).to_numpy()
        if case == 3:
            V["nearest"] = np.where(sh, r.random(len(V)) < .2, r.random(len(V)) < .8); V["inside"] = V.nearest
        best = np.where(sh, .9, .3) if case == 2 else np.where(V.nearest, .3, .9) if case == 3 else np.full(len(V), .5); p = .6 - .08 / .36 * (x[None] - best[:, None]) ** 2; C = (r.random((len(V), 1)) < p).astype(np.float32)
        a, u, pt, bt, _ = run(C, V, "cs2g", PRIMARY, ["SHARED", "LITTLE", "MATCHED"], {}, 5, boots=200, k0=60); s = summary(V, a, u, pt, bt, {"P": PRIMARY}, [("LITTLE", "SHARED"), ("LITTLE", "MATCHED")], {})["P"]["credit"]["contrasts"]; res[case] = s; print(case, json.dumps(s))


def main():
    fam = sys.argv[1]; mode = sys.argv[2] if len(sys.argv) > 2 else ""
    if fam == "selftest":
        return selftest()
    if mode == "--counts":
        return counts(fam)
    z, g, U, ex = load(fam); C = z["C"]; dry = mode == "--dry"; out = Path(os.environ["V127_DRY_OUT"]) if dry else OUT
    if dry:  # type names permuted over genes within each chromosome: every contrast is 0 in truth
        r = np.random.default_rng(3); t = U.type.to_numpy().copy()
        for c in U.chrom.unique():
            i = np.nonzero((U.chrom == c).to_numpy())[0]; t[i] = t[r.permutation(i)]
        U["type"] = t
    arms = ["LITTLE", "SHARED", "MATCHED", "MIX10", "MIX25", "MIX50", "MIX75", "OTHER_DATA", "OTHER_STRATEGY", "PLACEBO", "LINKED", "KIN"]; arms = [a for a in arms if not (a == "OTHER_DATA" and fam == "l2g") and not (a == "KIN" and not (U.type == "CODING_IND").any())]; opp = FAM[fam]["opp"]; tests = [x for x in (*PRIMARY, "CODING_IND", "PROTEIN", *opp) if (U.type == x).any()]
    a, unit, pt, bt, conf = run(C, U, fam, tests, arms, ex, SEED, boots=200 if dry else R, k0=100 if dry else K0); con = [("LITTLE", x) for x in (*arms[1:], "PUBLISHED")] + [("SHARED", "PUBLISHED"), ("OTHER_DATA", "SHARED"), ("MATCHED", "SHARED"), ("MIX50", "SHARED"), ("KIN", "SHARED"), ("PUBLISHED", "SHARED")]
    S = summary(U, a, unit, pt, bt, {"PRIMARY": PRIMARY, "ALL_LITTLE": ALL4, **{t: [t] for t in tests}, "REGULATORY_AND_METAB": ["CRISPRI", "METAB"], "OPPOSITE": opp} if "CODING_IND" in tests else {"PRIMARY": PRIMARY, **{t: [t] for t in tests}, "OPPOSITE": opp}, con, ex)
    if fam == "cs2g":
        G = g["G"]; lw = np.log10(np.maximum(G, 0.03)); w = {T: {x: dict(zip(g["names"].tolist(), map(float, 10 ** (conf[T][i] @ lw)))) for i, x in enumerate(a)} for T in tests}
    else:
        G = pd.read_parquet(OUT / "grid_l2g.parquet"); bl = (G.kind == "blend").to_numpy(); w = {T: {x: {"joint": {f"{n}/{r}": float(v) for n, r, v in zip(G.features, G.reg, conf[T][i]) if v > 0.02 and n != "blend"}, "share_blend": float(conf[T][i][bl].sum()), **{k: float((conf[T][i][bl] * G[k][bl]).sum() / max(conf[T][i][bl].sum(), 1e-9)) for k in ("w_position", "w_variant_effect", "w_qtl")}} for i, x in enumerate(a)} for T in tests}
    json.dump({"family": fam, "dry": dry, "m": M, "draws": K0, "boot": R, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "credit_sha256": hashlib.sha256((OUT / f"credit_{fam}.npz").read_bytes()).hexdigest(), "groups": S, "chosen": w}, open(out / f"cost_{fam}.json", "w"), indent=1)
    if not dry:
        np.savez_compressed(OUT / f"unit_credit_{fam}.npz", arms=np.array(a), tests=np.array(tests), **{T: unit[T].astype(np.float32) for T in tests})
    print("finished", "dry" if dry else json.dumps(S["PRIMARY"]["credit"]["contrasts"]["LITTLE - SHARED"]))


if __name__ == "__main__":
    main()
