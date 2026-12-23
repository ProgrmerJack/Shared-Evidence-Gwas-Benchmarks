"""v146_01 — Amendment 54. Gains of 12 feature families on four benchmarks and the agreement of their verdicts; calibration of settings.
Families: L2G (BASE minus noE, noS, noES, noPOS, noVEP; mean of 3 seeds) and cS2G (published weights minus the same with one strategy set to 0; silent loci answered by the nearest gene).
Sets: A1 known truth (UKB-PPP), A2 known truth (ARIC/MESA/EPIC), B QTL-built labels at GWAS loci (eQTL, sQTL, pQTL types pooled; unit = type and gene), C little-shared labels. Each label gene counts once per set (B: per type).
PRIMARY: D = Spearman(gain A1, gain C) - Spearman(gain B, gain C) over the 12 families; 2,000 joint draws of blocks within each set.
CALIBRATION: cS2G grid (QTL strategies x m_q, enhancer strategies x m_e, m in 0, .25, .5, 1, 2, 4) and L2G blends of the POS, VEP and QTL models (weights in steps of .1); the setting chosen on A1, A2, B; accuracy of each choice on C. Primary of part 2: accuracy on C, choice on A1 minus choice on B.
Modes: --counts (coverage and units, no credit), --selftest, default. Run with python -P. Writes results/v146_known_truth_benchmark/analysis.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v146_known_truth_benchmark/ (F70); amendments named in its code: Amendment 54.
  Inputs from earlier results (paths written in this file or its imports): v122_second_method.
  Run: .venv/bin/python code/6_remedies/v146_known_truth_benchmark/v146_01_analysis.py  (logged runtime 11 s, logs/v146/v146_01b.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/35_v146/v146_01_analysis.py
End of reproduction notes.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v146_known_truth_benchmark"; sys.path[:0] = [str(R / "code/2_evidence_sharing/v122_second_method")]
NB, SEED = 2000, 20261220; LF = {"L2G eQTL": "noE", "L2G sQTL": "noS", "L2G eQTL+sQTL": "noES", "L2G position": "noPOS", "L2G variant effect": "noVEP"}; GRID = (0, .25, .5, 1, 2, 4); SETS = ("A1", "A2", "B", "C")


def word(c, a="the known-truth benchmark agrees better with little-shared labels", b="the QTL-built benchmark agrees better"):
    return a if c[0] > 0 else b if c[1] < 0 else "undecided"


class Data:
    def __init__(self):
        X = pd.read_parquet(O / "cand.parquet"); X["S"] = np.where(X.set.str.startswith("B_"), "B", X.set); X["unit"] = np.where(X.S == "B", X.set + "|" + X.label, X.label); self.X = X; k = X.key.to_numpy(str); self.st = np.r_[0, np.nonzero(k[1:] != k[:-1])[0] + 1]; self.code = np.repeat(np.arange(len(self.st)), np.diff(np.r_[self.st, len(k)]))
        L = X.iloc[self.st].reset_index(drop=True); self.L = L; self.rank = X["rank"].to_numpy(); self.y = (X.gene == X.label).to_numpy(); self.near = np.full(len(L), -1); r0 = np.nonzero(self.rank == 0)[0]; self.near[self.code[r0]] = r0
        nb = X.groupby("key", sort=True).size().to_numpy(); L["ncand"] = nb; L["dnear"] = X.dbody.to_numpy()[self.near]
        o = L.assign(i=range(len(L))).sort_values(["S", "chrom", "pos"]); new = (o.S != o.S.shift()) | (o.chrom != o.chrom.shift()) | (o.pos - o.pos.shift() >= 1_000_000); L.loc[o.i.to_numpy(), "block"] = new.cumsum().to_numpy(); self.w = 1 / L.groupby(["S", "unit"]).unit.transform("size").to_numpy(float)

    def top(self, s, mask=None):
        """Best row per locus; ties (1e-9) to the lowest rank; -1 if no finite score."""
        s = np.where(np.isfinite(s) if mask is None else (np.isfinite(s) & mask), s, -np.inf); mx = np.full(len(self.st), -np.inf); np.maximum.at(mx, self.code, s); h = np.nonzero(np.isfinite(s) & (s >= mx[self.code] - 1e-9))[0]; h = h[np.lexsort((self.rank[h], self.code[h]))]; c = self.code[h]; f = np.r_[True, c[1:] != c[:-1]]; o = np.full(len(self.st), -1); o[c[f]] = h[f]; return o

    def credit(self, p):
        return np.where(p >= 0, self.y[np.maximum(p, 0)], False).astype(float)


def cs2g_scorer(D):
    from v122_lib import K, W
    Lk = pd.read_parquet(O / "links.parquet"); Lk = Lk[Lk.gene.notna()]; U = D.X[["studyLocusId", "gene"]].drop_duplicates().reset_index(drop=True); ui = pd.Series(np.arange(len(U)), index=pd.MultiIndex.from_frame(U)); r = ui.reindex(pd.MultiIndex.from_arrays([Lk.studyLocusId, Lk.gene])).to_numpy(); keep = ~np.isnan(r)
    key = pd.factorize(Lk.vid.astype(str) + "|" + Lk.snp)[0]; V = Lk[list(K)].to_numpy(float); pip = Lk.pip.to_numpy(); xi = ui.reindex(pd.MultiIndex.from_arrays([D.X.studyLocusId, D.X.gene])).to_numpy().astype(int); r = r[keep].astype(int); W0 = np.array(W, float)
    def picks(mult):  # noqa: E306
        v = V @ (W0 * mult); t = np.bincount(key, v); sc = pip * np.round(v / np.maximum(t[key], 1), 3); z = np.bincount(r, sc[keep], len(U))[xi]; p = D.top(np.where(z > 1e-12, z, -np.inf)); return np.where(p >= 0, p, D.near)
    return picks, list(K)


def gains(D):
    z = np.load(O / "l2g.npz"); S, arms, has = z["scores"], list(z["arms"]), z["has"]; P = {a: [D.top(S[i, j], has) for j in range(S.shape[1])] for i, a in enumerate(arms)}; ok = np.all([P["BASE"][j] >= 0 for j in range(S.shape[1])], axis=0); G = {}
    cr = lambda a: np.mean([D.credit(p) for p in P[a]], axis=0)  # noqa: E731
    for f, a in LF.items():
        G[f] = np.where(ok, cr("BASE") - cr(a), np.nan)
    picks, K = cs2g_scorer(D); full = D.credit(picks(np.ones(len(K))))
    for i, k in enumerate(K):
        m = np.ones(len(K)); m[i] = 0; G[f"cS2G {k}"] = full - D.credit(picks(m))
    return G, P, picks, K, ok


def boot_sets(D, nb, seed):
    rng = np.random.default_rng(seed); out = {}
    for s in SETS:
        k = np.nonzero(D.L.S.to_numpy() == s)[0]; u, b = np.unique(D.L.block.to_numpy()[k], return_inverse=True); out[s] = (k, b, rng.multinomial(len(u), np.ones(len(u)) / len(u), nb).astype(np.float32))
    return out


def means(G, D, s, w=None, B=None):
    k = np.nonzero(D.L.S.to_numpy() == s)[0]; wt = D.w[k] * (1 if w is None else w[k]); r = {}
    for f, g in G.items():
        x = g[k]; m = ~np.isnan(x)
        if B is None:
            r[f] = 100 * float((x[m] * wt[m]).sum() / wt[m].sum())
        else:
            _, b, W = B[s]; r[f] = 100 * (W @ np.bincount(b, np.where(m, x, 0) * wt, W.shape[1])) / (W @ np.bincount(b, m * wt, W.shape[1]))
    return r


def gwas_weights(D):
    """Registered sensitivity: weight A1 and A2 loci to the joint profile of C in distance to the nearest gene and number of candidates."""
    L = D.L; cell = pd.cut(L.dnear, [-1, 0, 1e4, 5e4, 2e5, 1e9], labels=False).astype(str) + "|" + pd.cut(L.ncand, [0, 5, 10, 20, 1e4], labels=False).astype(str); w = np.ones(len(L)); pC = cell[L.S == "C"].value_counts(normalize=True)
    for s in ("A1", "A2"):
        k = L.S == s; pA = cell[k].value_counts(normalize=True); w[k.to_numpy()] = (cell[k].map(pC).fillna(0) / cell[k].map(pA)).to_numpy()
    return w


def main():
    D = Data(); L = D.L
    if "--selftest" in sys.argv:
        assert word((0.1, .5)).startswith("the known") and word((-.5, -.1)).startswith("the QTL") and word((-.1, .1)) == "undecided"; print("selftest passed"); return
    if "--counts" in sys.argv:
        z = np.load(O / "l2g.npz"); ok = D.top(z["scores"][0, 0], z["has"]) >= 0; n = {s: {"loci": int((L.S == s).sum()), "label units": int(L[L.S == s].unit.nunique()), "blocks": int(L[L.S == s].block.nunique()), "loci with L2G features": int(ok[(L.S == s).to_numpy()].sum()), "median candidates": float(L[L.S == s].ncand.median()), "nearest gene distance 0": round(float((L[L.S == s].dnear == 0).mean()), 3)} for s in SETS}
        json.dump(n, open(O / "counts.json", "w"), indent=1); print(json.dumps(n, indent=1)); return
    G, P, picks, K, ok = gains(D); A = {"script": Path(__file__).name, "families": list(G)}; w = gwas_weights(D); B = boot_sets(D, NB, SEED)
    est = {s: means(G, D, s) for s in SETS}; A["gains"] = est; A["gains, A reweighted to GWAS profile"] = {s: means(G, D, s, w) for s in ("A1", "A2")}
    dr = {s: means(G, D, s, None, B) for s in SETS}; fam = list(G); M = {s: np.column_stack([dr[s][f] for f in fam]) for s in SETS}; A["gain intervals"] = {s: {f: [float(np.nanpercentile(dr[s][f], 2.5)), float(np.nanpercentile(dr[s][f], 97.5))] for f in fam} for s in SETS}
    rho = lambda a, b: float(spearmanr(a, b).statistic)  # noqa: E731
    e = {s: np.array([est[s][f] for f in fam]) for s in SETS}; pr = {f"{a} vs C": rho(e[a], e["C"]) for a in ("A1", "A2", "B")}; bd = {f"{a} vs C": np.array([rho(M[a][i], M["C"][i]) for i in range(NB)]) for a in ("A1", "A2", "B")}
    A["rank correlation"] = {k: {"est": v, "ci": [float(np.percentile(bd[k], 2.5)), float(np.percentile(bd[k], 97.5))]} for k, v in pr.items()}
    d = bd["A1 vs C"] - bd["B vs C"]; A["PRIMARY D = rho(A1,C) - rho(B,C)"] = {"est": pr["A1 vs C"] - pr["B vs C"], "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}; A["PRIMARY word"] = word(A["PRIMARY D = rho(A1,C) - rho(B,C)"]["ci"])
    d2 = bd["A2 vs C"] - bd["B vs C"]; A["replication D with A2"] = {"est": pr["A2 vs C"] - pr["B vs C"], "ci": [float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))], "word": word([float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))])}
    ew = {s: np.array([A["gains, A reweighted to GWAS profile"][s][f] for f in fam]) for s in ("A1", "A2")}; A["sensitivity, reweighted: rho"] = {s: rho(ew[s], e["C"]) for s in ew}
    A["sign agreement with C"] = {a: int(np.sum(np.sign(e[a]) == np.sign(e["C"]))) for a in ("A1", "A2", "B")}
    # calibration
    K_ = np.array(K); qi, ei = np.isin(K_, ["GTeX_Finemapped", "eQTLGen_Finemapped"]), np.isin(K_, ["EpiMap", "ABC", "Cicero"]); grid = list(itertools.product(GRID, GRID)); Cc = []
    for mq, me in grid:
        m = np.ones(len(K)); m[qi], m[ei] = mq, me; Cc.append(D.credit(picks(m)))
    z = np.load(O / "l2g.npz"); S, arms = z["scores"], list(z["arms"]); lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))  # noqa: E731
    bl = [(a / 10, b / 10, (10 - a - b) / 10) for a in range(11) for b in range(11) if a + b <= 10]; Cl = []
    for wp, wv, wq in bl:
        Cl.append(np.mean([D.credit(D.top(wp * lg(S[arms.index("POS"), j]) + wv * lg(S[arms.index("VEP"), j]) + wq * lg(S[arms.index("QTL"), j]) + 1e-4 * lg(S[arms.index("POS"), j]), z["has"])) for j in range(S.shape[1])], axis=0))
    cal = {}
    for nm, Cs, names in (("cS2G", np.array(Cc), [f"m_q={a}, m_e={b}" for a, b in grid]), ("L2G blend", np.array(Cl), [f"position {a}, variant {b}, QTL {c}" for a, b, c in bl])):
        cov = ok if nm == "L2G blend" else np.ones(len(L), bool)  # loci where the method can answer (A2: L2G features at 21% of loci)
        acc = lambda s, Wd=None: 100 * (Cs[:, (L.S == s).to_numpy() & cov] * D.w[(L.S == s).to_numpy() & cov]).sum(1) / D.w[(L.S == s).to_numpy() & cov].sum()  # noqa: E731
        a_ = {s: acc(s) for s in SETS}; ch = {s: int(np.argmax(a_[s])) for s in ("A1", "A2", "B", "C")}; c_ = {s: {"setting": names[ch[s]], "accuracy on C": float(a_["C"][ch[s]]), "accuracy on A1": float(a_["A1"][ch[s]]), "accuracy on A2": float(a_["A2"][ch[s]])} for s in ch}
        k, b, W = B["C"]; kC = (L.S == "C").to_numpy(); Wc = W; den = Wc @ np.bincount(b, D.w[kC], Wc.shape[1]); accC = 100 * np.stack([Wc @ np.bincount(b, Cs[i, kC] * D.w[kC], Wc.shape[1]) for i in range(len(Cs))]) / den
        chb = {}
        for s in ("A1", "B"):
            k2, b2, W2 = B[s]; ks = (L.S == s).to_numpy(); num = np.stack([W2 @ np.bincount(b2, Cs[i, ks] * D.w[ks], W2.shape[1]) for i in range(len(Cs))]); chb[s] = np.argmax(num, 0)
        diff = accC[chb["A1"], np.arange(NB)] - accC[chb["B"], np.arange(NB)]; c_["accuracy on C: choice on A1 minus choice on B"] = {"est": c_["A1"]["accuracy on C"] - c_["B"]["accuracy on C"], "ci": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]}
        c_["word"] = word(c_["accuracy on C: choice on A1 minus choice on B"]["ci"], "known-truth calibration better", "QTL-built calibration better"); c_["best possible on C"] = float(a_["C"].max()); c_["published setting on C"] = float(a_["C"][names.index("m_q=1, m_e=1")]) if nm == "cS2G" else None; cal[nm] = c_
    A["calibration"] = cal; A["nearest gene accuracy"] = {s: 100 * float((D.credit(D.near)[(L.S == s).to_numpy()] * D.w[(L.S == s).to_numpy()]).sum() / D.w[(L.S == s).to_numpy()].sum()) for s in SETS}
    json.dump(A, open(O / "analysis.json", "w"), indent=1, default=float); print(json.dumps({k: A[k] for k in ("PRIMARY D = rho(A1,C) - rho(B,C)", "PRIMARY word", "rank correlation", "replication D with A2")}, indent=1))


if __name__ == "__main__":
    main()
