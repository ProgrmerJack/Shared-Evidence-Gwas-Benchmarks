"""v148_03 — Note 56a (second check of Amendment 54), registered before any outcome of Amendment 56 was opened.
REVISED PRIMARY: D_rev = Spearman(A1', C_nc) - Spearman(B, C_nc) over the 28 families.
 A1' = UKB-PPP signals without a protein-altering variant in the encoding gene (cod_true <= 0.01) and 1 Mb or more from every panel locus.
 C_nc = little-shared loci whose credible set holds no coding variant.
 Interval resamples families (with replacement) AND blocks of loci jointly, 2,000 draws.
Also: A2' replication; C coding loci; the original definition with families resampled; calibration on C_nc against the uncalibrated refit and the published weights.
Run with python -P. Writes results/v148_benchmark_extended/review_note56a.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v148_benchmark_extended/ (F72); amendments named in its code: Amendment 56, Amendment 54.
  Inputs from earlier results (paths written in this file or its imports): v122_second_method, v136_real_errors, v138_replication, v139_gwas_same_loci, v146_known_truth_benchmark.
  Raw inputs named in this file or its imports: Data/gnomad_v2_1_1_constraint/gnomad_constraint.tsv.gz, Data/gtex_v8_median_tpm/gene_median_tpm.gct.gz, Data/ot_25_12/target.
  Run: .venv/bin/python code/6_remedies/v148_benchmark_extended/v148_03_review.py  (logged runtime 3 min, logs/v148/v148_03.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/36_v148/v148_03_review.py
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
R = Path(__file__).resolve().parents[3]; O = R / "results/v148_benchmark_extended"; sys.path[:0] = [str(R / "code/6_remedies/v148_benchmark_extended"), str(R / "code/6_remedies/v146_known_truth_benchmark"), str(R / "code/2_evidence_sharing/v122_second_method"), str(R / "code/1_core/v100_v104_corrected_pipeline")]
import v146_01_analysis as M  # noqa: E402
M.O = O
import v148_01_analysis as N  # noqa: E402
NB, SEED = 2000, 20261222
word = N.word


def main():
    D = M.Data(); L = D.L; z = np.load(O / "l2g.npz"); S, arms, has = z["scores"], list(z["arms"]), z["has"]; P = {a: [D.top(S[i, j], has) for j in range(S.shape[1])] for i, a in enumerate(arms)}; ok = np.all([p >= 0 for p in P["BASE"]], axis=0); cr = lambda a: np.mean([D.credit(p) for p in P[a]], axis=0)  # noqa: E731
    G = {f"L2G {n}": np.where(ok, cr("BASE") - cr(a), np.nan) for a, n in N.LN.items()}; picks, K = M.cs2g_scorer(D); full = D.credit(picks(np.ones(len(K))))
    for n, ks in N.CS.items():
        m = np.ones(len(K)); m[np.isin(K, ks)] = 0; G[f"cS2G {n}"] = full - D.credit(picks(m))
    fam = list(G); Gm = np.column_stack([G[f] for f in fam])
    cod = pd.concat([pd.read_parquet(R / "results/v136_real_errors/loci.parquet")[["studyLocusId", "cod_true"]], pd.read_parquet(R / "results/v138_replication/loci.parquet")[["studyLocusId", "cod_true"]]]).groupby("studyLocusId").cod_true.max()
    cc = pd.read_parquet(R / "results/v139_gwas_same_loci/loci.parquet").set_index("id").coding; Cl = L[L.S == "C"]; cpos = {c: np.sort(g.pos.to_numpy()) for c, g in Cl.groupby("chrom")}
    far = np.array([(lambda a: a is None or np.abs(a - p).min() >= 1_000_000)(cpos.get(c)) for c, p in zip(L.chrom, L.pos)]); epi = L.studyLocusId.map(cod).fillna(0).to_numpy() > 0.01; nc = ~L.studyLocusId.map(cc).fillna(True).astype(bool).to_numpy()
    sets = {"A1'": (L.S == "A1").to_numpy() & ~epi & far, "A2'": (L.S == "A2").to_numpy() & ~epi & far, "A1": (L.S == "A1").to_numpy(), "B": (L.S == "B").to_numpy(), "C_nc": (L.S == "C").to_numpy() & nc, "C_coding": (L.S == "C").to_numpy() & ~nc, "C": (L.S == "C").to_numpy()}
    rng = np.random.default_rng(SEED); BB = {}
    for s, m in sets.items():
        k = np.nonzero(m)[0]; u, b = np.unique(L.block.to_numpy()[k], return_inverse=True); BB[s] = (k, b, rng.multinomial(len(u), np.ones(len(u)) / len(u), NB).astype(np.float32))
    def gains(s, boot):  # noqa: E306
        k, b, W = BB[s]; wt = D.w[k]; x = Gm[k]; m = ~np.isnan(x)
        if not boot:
            return 100 * np.nansum(x * wt[:, None], 0) / np.maximum((m * wt[:, None]).sum(0), 1e-12)
        num = np.stack([np.bincount(b, np.where(m[:, i], x[:, i], 0) * wt, W.shape[1]) for i in range(len(fam))], 1); den = np.stack([np.bincount(b, m[:, i] * wt, W.shape[1]) for i in range(len(fam))], 1); return 100 * (W @ num) / np.maximum(W @ den, 1e-12)
    e = {s: gains(s, False) for s in sets}; d = {s: gains(s, True) for s in sets}; F = rng.integers(len(fam), size=(NB, len(fam)))
    rho = lambda a, b: float(spearmanr(a, b, nan_policy="omit").statistic)  # noqa: E731
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    def D_(a, c, b="B"):  # noqa: E306
        est = rho(e[a], e[c]) - rho(e[b], e[c]); bt = np.array([rho(d[a][j, F[j]], d[c][j, F[j]]) - rho(d[b][j, F[j]], d[c][j, F[j]]) for j in range(NB)]); bf = np.array([rho(d[a][j], d[c][j]) - rho(d[b][j], d[c][j]) for j in range(NB)]); return {"est": est, "ci families and loci": ci(bt), "ci loci only": ci(bf), "word": word(ci(bt)), "rho known truth": rho(e[a], e[c]), "rho QTL-built": rho(e[b], e[c])}
    A = {"sizes": {s: {"loci": int(m.sum()), "units": int(L.unit[m].nunique())} for s, m in sets.items()}, "REVISED PRIMARY D(A1', C_nc)": D_("A1'", "C_nc"), "replication D(A2', C_nc)": D_("A2'", "C_nc"), "D(A1', C_coding)": D_("A1'", "C_coding"), "original definition D(A1, C), families resampled": D_("A1", "C"), "gains": {s: dict(zip(fam, map(float, e[s]))) for s in sets}}
    # calibration on C_nc: L2G blends (v146 arms mapped to these rows) and cS2G grid; comparators: uncalibrated refit (BASE) and published cS2G weights
    v = pd.read_parquet(R / "results/v146_known_truth_benchmark/cand.parquet")[["key", "gene"]]; z6 = np.load(R / "results/v146_known_truth_benchmark/l2g.npz"); a6 = list(z6["arms"]); ix = pd.Series(np.arange(len(v)), index=pd.MultiIndex.from_frame(v)).reindex(pd.MultiIndex.from_arrays([D.X.key, D.X.gene])).to_numpy()
    lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))  # noqa: E731
    def sc6(a, j):  # noqa: E306
        out = np.full(len(D.X), np.nan); k = ~np.isnan(ix); out[k] = z6["scores"][a6.index(a), j][ix[k].astype(int)]; return out
    hs = ~np.isnan(ix) & has; bl = [(a / 10, b / 10, (10 - a - b) / 10) for a in range(11) for b in range(11) if a + b <= 10]
    Cl_ = np.array([np.mean([D.credit(D.top(wp * lg(sc6("POS", j)) + wv * lg(sc6("VEP", j)) + wq * lg(sc6("QTL", j)) + 1e-4 * lg(sc6("POS", j)), hs)) for j in range(3)], axis=0) for wp, wv, wq in bl])
    base = cr("BASE"); K_ = np.array(K); grid = list(itertools.product(M.GRID, M.GRID)); Cc = []
    for mq, me in grid:
        m = np.ones(len(K)); m[np.isin(K_, ["GTeX_Finemapped", "eQTLGen_Finemapped"])], m[np.isin(K_, ["EpiMap", "ABC", "Cicero"])] = mq, me; Cc.append(D.credit(picks(m)))
    Cc = np.array(Cc); cal = {}
    for nm, Cs, ref, refname in (("L2G blend", Cl_, base, "uncalibrated refit (all features except pQTL)"), ("cS2G", Cc, Cc[grid.index((1, 1))], "published weights")):
        def acc(s, x, W=None):  # noqa: E306
            k, b, Wb = BB[s]; wt = D.w[k]
            if W is None:
                return 100 * (x[..., k] * wt).sum(-1) / wt.sum()
            return 100 * np.stack([Wb @ np.bincount(b, xi[k] * wt, Wb.shape[1]) for xi in np.atleast_2d(x)]) / (Wb @ np.bincount(b, wt, Wb.shape[1]))
        ch = {s: int(np.argmax(acc(s, Cs))) for s in ("A1'", "B", "C_nc")}; cA = np.argmax(acc("A1'", Cs, True), 0); cB = np.argmax(acc("B", Cs, True), 0); aC = acc("C_nc", Cs, True); rC = acc("C_nc", ref, True)[0]
        cal[nm] = {"choice on A1'": ch["A1'"], "choice on B": ch["B"], "accuracy on C_nc: choice A1'": float(acc("C_nc", Cs)[ch["A1'"]]), "choice B": float(acc("C_nc", Cs)[ch["B"]]), refname: float(acc("C_nc", ref)), "best possible": float(acc("C_nc", Cs).max()),
                   "A1' minus comparator": {"est": float(acc("C_nc", Cs)[ch["A1'"]] - acc("C_nc", ref)), "ci": ci(aC[cA, np.arange(NB)] - rC)}, "A1' minus choice on B": {"est": float(acc("C_nc", Cs)[ch["A1'"]] - acc("C_nc", Cs)[ch["B"]]), "ci": ci(aC[cA, np.arange(NB)] - aC[cB, np.arange(NB)])}}
        cal[nm]["word against comparator"] = word(cal[nm]["A1' minus comparator"]["ci"], "known-truth calibration better", "comparator better")
    A["calibration on C_nc"] = cal; json.dump(A, open(O / "review_note56a.json", "w"), indent=1, default=float); print("written")


if __name__ == "__main__":
    main()
