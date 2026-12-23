"""v169_02 — results of the design fixed in v169_01. Writes results/v169_several_calls/analysis.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v169_several_calls/analysis.json.
  Inputs: results/v169_several_calls/{loci,features26}.parquet, scores25.npz, scores26.npz; results/v129_true_value/scores.npz; results/v139_gwas_same_loci; results/v164_new_loci; results/v168_why_differ.
  Run: code/4_consequences/v169_several_calls/run_build.sh analysis
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v169_several_calls"; R_ = REPO / "results"; sys.path[:0] = [str(REPO / "code" / d) for d in ("4_consequences/v163_gwas_rank", "4_consequences/v139_gwas_same_loci", "1_core/v100_v104_corrected_pipeline")]
import v139_02_analysis as M  # noqa: E402
from v102_lib import gene_clusters  # noqa: E402

MEAS = {"top-1 accuracy": 0.05, "reciprocal rank x 100": 0.005}


def recip(s, code, dist):
    q = np.array([float(f"{v:.12g}") if np.isfinite(v) else -np.inf for v in s.astype(float)]); o = np.lexsort((dist, -q, code)); c = code[o]; st = np.r_[True, c[1:] != c[:-1]]; p = np.arange(len(o)); r = np.empty(len(o)); r[o] = p - np.maximum.accumulate(np.where(st, p, 0)) + 1; return 1 / r


class Fits:
    """Reciprocal ranks of every candidate, 20 fits, with and without the QTL features."""
    def __init__(self, K, sc):
        self.ix = pd.Series(np.arange(len(K)), index=pd.MultiIndex.from_frame(K[["id", "gene"]])); code = pd.factorize(K.id)[0]; self.rr = {a: np.stack([recip(s, code, K["rank"].to_numpy()) for s in v]) for a, v in sc.items()}

    def gain(self, ids, genes, ms):
        i = self.ix.reindex(pd.MultiIndex.from_arrays([ids, genes])).fillna(-1).astype(int).to_numpy(); f = lambda a: np.where(i >= 0, (self.rr[a][:, i] == 1).astype(float) if ms == "top-1 accuracy" else self.rr[a][:, i], 0)  # noqa: E731
        return f("FULL") - f("no_Q")


def native(ids):
    """Stored L2G 25.12 fits on 25.12 features (v129) for loci of the earlier panel."""
    K = pd.read_parquet(R_ / "v139_gwas_same_loci/cand.parquet")[["id", "gene", "rank"]]; K = K[K.id.isin(ids)].reset_index(drop=True); z = np.load(R_ / "v129_true_value/scores.npz"); r = pd.MultiIndex.from_arrays([z["sl"][z["code"]], z["gene"]]).get_indexer(pd.MultiIndex.from_frame(K[["id", "gene"]])); arms = [str(a) for a in z["arms"]]; assert list(z["seeds"]) == list(M.SEEDS)
    return Fits(K, {a: np.where(r >= 0, z["scores"][arms.index(a)][:, np.maximum(r, 0)], -np.inf) for a in ("FULL", "no_Q")})


def stored(folder):
    K = pd.read_parquet(folder / "features26.parquet", columns=["id", "gene", "rank"]); return {v: Fits(K, dict(np.load(folder / f"scores{v}.npz"))) for v in ("25", "26")}


def gains(L, how, ms, col="callA"):
    """A and B (fits x loci); how maps the set of a locus to the fits used."""
    A, B = np.zeros((20, len(L))), np.zeros((20, len(L)))
    for s, F in how.items():
        k = (L.set == s).to_numpy(); q = L[k]; B[:, k] = F.gain(q.id, q.gene, ms)
        if col == "called":
            e = q[["id", "called"]].explode("called"); g = F.gain(e.id, e.called, ms); c = pd.factorize(e.id)[0]; A[:, k] = np.stack([np.bincount(c, x) / np.bincount(c) for x in g])
        else:
            A[:, k] = F.gain(q.id, q[col], ms)
    return A, B


def est(V, L, k, nb=10000):
    o, _, n = M.interval(V, k, L.gene.to_numpy(), L.block.to_numpy(), nb); return {v: [round(o[v]["est"], 3), *[round(x, 3) for x in o[v]["ci"]]] for v in V} | {"loci": n["loci"], "genes": n["genes"], "blocks": n["blocks"]}


def main():
    L = pd.read_parquet(OUT / "loci.parquet"); S = stored(OUT); N = native(set(L.id[L.set == "E"])); all_ = np.ones(len(L), bool); R = {"measures": {}}
    for ms, eps in MEAS.items():
        X = {}; P = gains(L, {"E": N, "N": S["25"]}, ms); a25, a26 = (gains(L, {"E": S[v], "N": S[v]}, ms) for v in ("25", "26")); V = lambda p: {"A": p[0], "B": p[1], "O": p[0] - p[1]}  # noqa: E731
        f = lambda p, k, nb=4000: est(V(p), L, k, nb)  # noqa: E731,B023
        X["PRIMARY: L2G 25.12"] = f(P, all_, 10000); X["PRIMARY: L2G 25.12"]["word"] = "confirmed" if X["PRIMARY: L2G 25.12"]["O"][1] > 0 else "not confirmed"
        X["L2G 26.12"] = f(a26, all_, 10000); X["L2G 25.12 on the same 26.12 features"] = f(a25, all_, 10000); X["25.12 minus 26.12 on the same loci and features"] = est({"O": a25[0] - a25[1] - a26[0] + a26[1], "A": a25[0] - a26[0], "B": a25[1] - a26[1]}, L, all_)
        O = (P[0] - P[1]).mean(0); t = pd.Series(O).groupby(L.gene.to_numpy()).mean().sort_values(); X["genes that raise / lower / neither"] = [int((t > eps).sum()), int((t < -eps).sum()), int((t.abs() <= eps).sum())]; X["label differs from the strongest call, % of loci"] = round(100 * float((L.callA != L.gene).mean()), 1)
        for n in (5, 10, 20):
            X[f"without the {n} genes that favour it most"] = f(P, ~L.gene.isin(t.index[::-1][:n]).to_numpy())
        c = {"genes in no single-call test": L.new_gene, "without a pQTL call": L.n_pqtl == 0, "E: loci of the earlier panel": L.set == "E", "N: loci of new studies": L.set == "N", "without CRISPRi labels": L.type != "crispri", "burden labels": L.type == "burden", "CRISPRi labels": L.type == "crispri", "metabolite and Mendelian labels": L.type.isin(["metabolite", "mendelian"]),
             "nearest gene right": L.nearest == L.gene, "nearest gene wrong": L.nearest != L.gene, "fine-mapped": L.susie.astype(bool)}
        for n, k in c.items():
            X[n] = f(P, k.to_numpy())
        for n in ("genes in no single-call test", "without a pQTL call", "N: loci of new studies"):
            X[f"L2G 26.12 | {n}"] = f(a26, c[n].to_numpy()); X[f"25.12 minus 26.12 | {n}"] = est({"O": a25[0] - a25[1] - a26[0] + a26[1]}, L, c[n].to_numpy(), 4000)
        X["SENSITIVITY: every called gene credited equally"] = f(gains(L, {"E": N, "N": S["25"]}, ms, "called"), all_)
        # coincidental labels, correction of v139_02
        rng = np.random.default_rng(M.SEED + 1); cand = pd.concat([pd.read_parquet(R_ / "v139_gwas_same_loci/cand.parquet")[["id", "gene"]], pd.read_parquet(R_ / "v164_new_loci/cand.parquet")[["id", "gene"]]]).drop_duplicates(); cand = cand[cand.id.isin(L.id)].groupby("id").gene.agg(list); W = np.zeros_like(P[0])
        for _ in range(20):
            y = [(lambda o: o[rng.integers(len(o))] if o else g)([x for x in cand[i] if x != g]) for i, g in zip(L.id, L.gene)]; W += (gains(L.assign(gene=y), {"E": N, "N": S["25"]}, ms)[1]) / 20
        o, dr, _ = M.interval({"O": P[0] - P[1], "W": P[0] - W}, all_, L.gene.to_numpy(), L.block.to_numpy(), 10000); X["by coincidental share"] = {str(s): [round((o["O"]["est"] - s * o["W"]["est"]) / (1 - s), 3), *[round(float(q), 3) for q in np.percentile((dr["O"] - s * dr["W"]) / (1 - s), [2.5, 97.5])]] for s in (0.06, 0.13, 0.25, 0.35)}
        # every locus with a call, descriptive
        o1 = pd.read_parquet(R_ / "v168_why_differ/old_loci.parquet").assign(set="O1"); n1 = pd.read_parquet(R_ / "v164_new_loci/calls.parquet"); n1 = n1[n1.call_any.notna()].assign(set="N1"); col = ["id", "set", "chromosome", "pos", "gene", "callA"]; T = pd.concat([L[col], o1.assign(callA=o1.call_any)[col], n1.assign(callA=n1.call_any)[col]], ignore_index=True); s = T.assign(i=range(len(T)), p=T.pos.astype(int)).sort_values(["chromosome", "p"]); b = (s.chromosome != s.chromosome.shift()) | (s.p - s.p.shift() >= 1_000_000)
        T.loc[s.i.to_numpy(), "bp"] = b.cumsum().to_numpy(); T["block"] = gene_clusters([[f"b{int(x)}", y, z] for x, y, z in zip(T.bp, T.gene, T.callA)]); S8 = stored(R_ / "v168_why_differ"); p = gains(T, {"E": N, "N": S["25"], "O1": native(set(o1.id)), "N1": S8["25"]}, ms); X["DESCRIPTIVE: every locus with a call, L2G 25.12"] = est({"A": p[0], "B": p[1], "O": p[0] - p[1]}, T, np.ones(len(T), bool), 4000)
        q = gains(T[T.set != "O1"].reset_index(drop=True), {"E": S["26"], "N": S["26"], "N1": S8["26"]}, ms); u = gains(T[T.set != "O1"].reset_index(drop=True), {"E": S["25"], "N": S["25"], "N1": S8["25"]}, ms)
        To = T[T.set == "O1"].reset_index(drop=True); k = To.id.isin(S8["25"].ix.index.get_level_values(0)); To = To[k].reset_index(drop=True); q2, u2 = (gains(To, {"O1": S8[v]}, ms) for v in ("26", "25")); T2 = pd.concat([T[T.set != "O1"], To], ignore_index=True); dd = lambda i: np.concatenate([u[i] - q[i], u2[i] - q2[i]], 1)  # noqa: E731,B023
        X["DESCRIPTIVE: 25.12 minus 26.12 over every locus with a call"] = est({"O": dd(0) - dd(1)}, T2, np.ones(len(T2), bool), 4000); R["measures"][ms] = X; print("done", ms, flush=True)
    json.dump(R, open(OUT / "analysis.json", "w"), indent=1); h = lambda v: f"{v[0]:+.2f} [{v[1]:.2f}, {v[2]:.2f}]"  # noqa: E731
    for ms, X in R["measures"].items():
        print("\n==", ms)
        for n, v in X.items():
            print(f"  {n:62s}", " ".join(f"{a} {h(v[a])}" for a in "ABO" if a in v) + f" | {v['loci']}/{v['genes']} {v.get('word', '')}" if isinstance(v, dict) and "O" in v else {a: h(b) for a, b in v.items()} if isinstance(v, dict) else v)


if __name__ == "__main__":
    main()
