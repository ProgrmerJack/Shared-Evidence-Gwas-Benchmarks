"""v135_09 — separate recomputation of Amendment 43. Imports nothing of v135_*; shared: stored picks (checked from scratch for one seed and move in v135_06) and the move maps. (1) World 2 and world 1 by DRAWING the loci with the shared error at random (5 draws per move) instead of weighting the two ends: own label rows, choice and accuracy.
(2) Intervals with an own bootstrap for world 2 at 25 and 50% (weighted ends). (3) Verdict gains and the real-data share. Agreement: points within 0.4 (Monte Carlo), intervals within 0.5, exact for the shares 0 and 1. Writes results/v135_remedy/shared_error_verify.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v135_remedy/ (F55, F56); amendments named in its code: Amendment 42, Amendment 43.
  Inputs from earlier results (paths written in this file or its imports): v131_false_evidence, v132_training_cost.
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_09_verify_shared.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/28_v135/v135_09_verify_shared.py
End of reproduction notes.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

warnings.filterwarnings("ignore"); R = Path(__file__).resolve().parents[3]; O = R / "results/v135_remedy"; sys.path[:0] = [str(R / "code" / p) for p in ("4_consequences/v131_false_evidence", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v100_v104_corrected_pipeline")]
from v131_lib import Mover  # noqa: E402
J = json.load(open(O / "shared_error.json")); rg = np.random.default_rng(424242); LIT = ["BURDEN", "CRISPRI", "METAB", "MENDEL"]; out, dif = {}, []
lab = pd.read_parquet(R / "results/v131_false_evidence/labels.parquet"); lit = pd.read_parquet(R / "results/v132_training_cost/rows.parquet").query("type in @LIT")[["studyLocusId", "chromosome", "gene", "type", "body"]]; g8 = pd.read_parquet(R / "results/v132_training_cost/units_l2g.parquet").groupby("chrom").group.first()


def two(a, b):
    u = lab[lab.u == "UKB"]; x, y = (u[u.label == l].groupby("studyLocusId").first() for l in (a, b)); k = x.index.intersection(y.index); return pd.DataFrame({"sl": k, "a": x.called[k].values, "b": y.called[k].values, "g8": x.chrom[k].astype(str).map(g8).fillna(0).astype(int).values})


V, Z = {}, {}
for m in ("cs2g", "l2g"):
    loc = pd.read_parquet(O / f"loci_{m}.parquet").studyLocusId; V[m] = Mover(pd.concat([pd.read_parquet(R / f"results/{d}/master.parquet", filters=[("studyLocusId", "in", list(loc))]) for d in ("v131_false_evidence", "v132_training_cost")]).drop_duplicates(["studyLocusId", "gene"]).sort_values(["studyLocusId", "gene"]).reset_index(drop=True)); Z[m] = np.load(O / f"picks_{m}.npz")
once = lambda g: 1 / pd.Series(g).map(pd.Series(g).value_counts()).to_numpy()  # noqa: E731
for nm, m, a, b, kind, grid, pub, key in (("cS2G, weight of GTEx (published 7.5)", "cs2g", "gtex", "eother", "gtex", (0.0, 1.0, 2.5, 5.0, 7.5, 15.0, 30.0, 60.0, 120.0, 1000.0), 7.5, lambda g, f: f"g{g}|A" if f and g else f"g{g}|real"), ("L2G, weight of UKB-PPP pQTL features", "l2g", "pqtl", "sun", "pqtl", (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0), 1.0, lambda g, f: f"pA{g}|{'A' if f else 'real'}"), ("L2G, weight of GTEx eQTL features", "l2g", "gtex", "eother", "gtex", (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0), 1.0, lambda g, f: f"eA{g}|{'A' if f else 'real'}")):
    v, z = V[m], Z[m]; D = [v.dest("bystander", kind, j) for j in range(20)]; t = two(a, b); ra, rb = v.row(t.sl, t.a), v.row(t.sl, t.b); ok = (ra >= 0) & (rb >= 0) & np.all([(d[ra] != ra) & (d[rb] != rb) for d in D], 0); loci = set(t.sl); t, ra, rb = t[ok].reset_index(drop=True), ra[ok], rb[ok]; q = lit[~lit.studyLocusId.isin(loci)].copy(); q["r"] = v.row(q.studyLocusId, q.gene); q = q[q.r >= 0]; car = np.bincount(v.code[v.elig[kind]], minlength=len(v.sl)); q = q[car[v.code[q.r]] >= 2].reset_index(drop=True); qg = q.chromosome.astype(str).map(g8).fillna(0).astype(int).to_numpy(); wq, wt = once(q.gene), once(t.a); lq, lt = v.code[q.r], v.code[ra]
    P = lambda f: np.stack([np.stack([z[k if (k := f"{key(g, f)}|{j}") in z.files else key(g, f)] for j in range(20)]) for g in grid])  # weights x moves x loci  # noqa: E731
    T, F = P(False), P(True); dst = np.stack([d[rb] for d in D]); Ct, Cs, Cf = T[:, :, lt] == rb, F[:, :, lt] == dst[None], F[:, :, lt] == rb; Lt, Lf = T[:, :, lq] == q.r.to_numpy(), F[:, :, lq] == q.r.to_numpy(); ip = grid.index(pub); r = J[nm]; assert (len(t), len(q)) == (r["tuning loci"], r["test rows"])

    def drawn(world, s, k, n=5):
        """Mean over moves and draws of accuracy with no weight minus accuracy with the weight chosen by source B."""
        h = []
        for j in range(20):
            for _ in range(1 if s in (0, 1) else n):
                e, x = rg.random(len(t)) < s, (rg.random(len(q)) < s) if world == 2 else np.ones(len(q), bool); C = np.where(e, Cs[:, j], Ct[:, j] if world == 2 else Cf[:, j]); L = np.where(x, Lf[:, j], Lt[:, j]); c = 0
                for g in range(8):
                    sc = (C[:k] * (wt * (t.g8.to_numpy() != g))).sum(1); w = int(np.nonzero(sc >= sc.max() - 1e-9)[0][0]); y = qg == g; c += ((L[0, y] * 1.0 - L[w, y]) * wq[y]).sum()
                h.append(100 * c / wq.sum())
        return float(np.mean(h))
    for k, n in ((ip + 1, "weights up to the published"), (len(grid), "full range")):
        for world, kk in ((2, "same error in both (world 2)"), (1, "A wrong everywhere (world 1)")):
            for s in ("0.0", "0.1", "0.25", "0.5", "0.75", "1.0"):
                x, y = drawn(world, float(s), k), r[n][kk][s]["no weight - cross"]["est"]; dif.append((nm, n, world, s, x, y, abs(x - y)))
    # own bootstrap
    al = {g: i for i, g in enumerate(sorted({x for b_ in q.body for x in b_} | set(q.gene)))}; e = [(i, len(q) + al[x]) for i, (g, b_) in enumerate(zip(q.gene, q.body)) for x in {g, *b_}]; i_, k_ = zip(*e); cl = pd.factorize(connected_components(coo_matrix((np.ones(len(i_)), (i_, k_)), shape=(len(q) + len(al),) * 2), directed=False)[1][:len(q)])[0]; gid, gn = pd.factorize(t.a); gen = t.groupby(gid).g8.first().to_numpy()
    for s in (.25, .5):
        C = ((1 - s) * Ct + s * Cs)[:ip + 1]; L = ((1 - s) * Lt + s * Lf)[:ip + 1]; A = np.zeros((len(gn), ip + 1, 20)); np.add.at(A, gid, np.moveaxis(C, 2, 0) * wt[:, None, None]); H = np.zeros((cl.max() + 1, 8, ip + 1, 20)); np.add.at(H, (cl, qg), np.moveaxis(L, 2, 0) * wq[:, None, None]); n0 = np.bincount(cl, wq); bs = []
        for _ in range(1500):
            u, w, mv = np.bincount(rg.integers(0, len(gn), len(gn)), minlength=len(gn)), np.bincount(rg.integers(0, len(n0), len(n0)), minlength=len(n0)), rg.integers(0, 20, 20); c = 0
            for g in range(8):
                sc = np.tensordot(u * (gen != g), A, 1); best = (sc >= sc.max(0) - 1e-9).argmax(0); hh = np.tensordot(w, H[:, g], 1); c += (hh[0] - hh[best, np.arange(20)])[mv].mean()
            bs.append(100 * c / (w @ n0))
        ci = np.quantile(bs, [.025, .975]); ref = r["weights up to the published"]["same error in both (world 2)"][str(s)]["no weight - cross"]["ci95"]; out[f"{nm} interval at {s}"] = [ci.tolist(), ref, float(np.abs(ci - ref).max())]
    for s in ("0.0", "0.25", "1.0"):
        x = float(s); c = 100 * np.average(((1 - x) * (Ct[ip] * 1.0 - Ct[0]) + x * (Cs[ip] * 1.0 - Cs[0])).mean(0), weights=wt); l = 100 * np.average(((1 - x) * (Lt[ip] * 1.0 - Lt[0]) + x * (Lf[ip] * 1.0 - Lf[0])).mean(0), weights=wq); y = r["verdict at the published weight"][s]; dif += [(nm, "verdict cross", 0, s, c, y["cross-source labels"]["est"], abs(c - y["cross-source labels"]["est"])), (nm, "verdict little", 0, s, l, y["little-shared labels"]["est"], abs(l - y["little-shared labels"]["est"]))]
    print(nm, "done", flush=True)
x, y = (lab[lab.label == l].groupby("studyLocusId").called.first() for l in ("gtex", "eother")); w = lit[lit.studyLocusId.isin(x.index) & lit.studyLocusId.isin(y.index)]; w = w[w.studyLocusId.map(x) == w.studyLocusId.map(y)]; sh = 100 * np.average(w.studyLocusId.map(x) != w.gene, weights=once(w.gene)); ref = J["real data, upper bound of the shared error"]["GTEx and other eQTL cohorts"]; dif.append(("real data", "", 0, "", sh, ref["label is another gene"]["est"], abs(sh - ref["label is another gene"]["est"])))
d = pd.DataFrame(dif, columns=["what", "range", "world", "share", "own", "first code", "diff"]); ends = d[(d.share.isin(["0.0", "1.0"])) | (d.world == 0)]; res = {"compared": len(d), "largest difference, drawn shares": float(d["diff"].max()), "where": d.loc[d["diff"].idxmax()].astype(str).to_dict(), "largest difference, ends and verdicts": float(ends["diff"].max()), "intervals": out, "all_match": bool(d["diff"].max() <= .4 and ends["diff"].max() < 1e-4 and all(v[2] <= .5 for v in out.values()))}; json.dump(res, open(O / "shared_error_verify.json", "w"), indent=1); print(json.dumps(res, indent=1)); print(d.sort_values("diff").tail(6).round(2).to_string()); raise SystemExit(0 if res["all_match"] else 1)
