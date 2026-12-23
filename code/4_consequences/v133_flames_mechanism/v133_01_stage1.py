"""v133_01 — Amendment 40, stage 1: is FLAMES immune to its own QTL evidence? FLAMES (released held-out models), L2G 25.12 (LOCO refits) and cS2G (published weights) on the SAME loci: the 15 traits FLAMES can score.
Evidence sets: GTEX = the GTEx eQTL input alone (FLAMES, cS2G); BLOCK = every expression or splicing QTL input together (FLAMES: GTEx, eQTL Catalogue, transcript QTLs, eQTLGen; L2G: 8 eQTL and sQTL features; cS2G:
GTEx and eQTLGen). Each set is true, absent, or moved to a wrong candidate gene with the maps of Amendment 38 (v131_lib: 'bystander' primary, 'random' secondary); the label built from it moves with it.
gain_true = full - without, on the true label; gain_false = full with moved evidence - without, on the moved label. Modes: --counts (label-free), --dry (random called genes), default = registered.
Writes results/v133_flames_mechanism/{stage1_counts.json, stage1_picks.npz, stage1.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v133_flames_mechanism/ (F52); amendments named in its code: Amendment 40, Amendment 38.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v122_second_method, v123_swap_2612, v124_crispr_labels, v128_third_method, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v133_flames_mechanism/v133_01_stage1.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v133/v133_01_stage1.py
End of reproduction notes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore"); REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / p) for p in ("code/4_consequences/v131_false_evidence", "code/2_evidence_sharing/v128_third_method", "code/2_evidence_sharing/v122_second_method", "code/2_evidence_sharing/v108_v119_l2g_refits", "code/2_evidence_sharing/v117_v118_swap", "code/1_core/v100_v104_corrected_pipeline")]
from v131_lib import Mover  # noqa: E402
import v113_lib as T  # noqa: E402
from v122_lib import K as CK, W as CW  # noqa: E402

OUT = REPO / "results/v133_flames_mechanism"; V131 = REPO / "results/v131_false_evidence"; DRY, COUNTS = "--dry" in sys.argv, "--counts" in sys.argv
NS, SEEDS, NB, BSEED, MAT = 20, list(range(601, 621)), (300 if DRY else 4000), 20261401, 2.0
FQ = {"GTEX": ["CLPP_GTEX_tissue_weighted_eQTL_sum"], "BLOCK": ["CLPP_GTEX_tissue_weighted_eQTL_sum", "mean_CLPP_eQTL_eQTLCatalog_max", "max_CLPP_rQTL_eQTLCatalog_max", "CLPP_eQTLgen_sum"]}
KIND = {"GTEX": "gtex", "BLOCK": "any"}; LAB = {"GTEX": ["gtex"], "BLOCK": ["eqtl", "sqtl"]}; METHODS = {"GTEX": ["FLAMES", "cS2G"], "BLOCK": ["FLAMES", "L2G", "cS2G"]}; MODES = ("bystander", "random")


def flames_frame(V):
    import v128_03_matrix as F
    A = F.flames_table(); A = A[A.sl.isin(set(V.sl))].reset_index(drop=True); A["row"] = V.row(A.sl, A.ensg); return A


def flames_picks(V, A, score):
    """{key: credit weight per FLAMES row}. score(frame) -> score per row; inputs changed only in the named raw columns and their locus-relative forms."""
    import v128_01_inputs as I
    r, k = A.row.to_numpy(), (A.row >= 0).to_numpy(); loc, lu = pd.factorize(A.locus_); by = pd.Series(np.nonzero(k)[0], index=pd.MultiIndex.from_arrays([loc[k], r[k]])); out = {}

    def top(new, tag=None):
        x = A.copy()
        for c, v in new.items():
            x[c] = v; x["rel_" + c] = I.rel(v, A.locus_)
        return one_top(loc, len(lu), score(x), k, rk, tag)
    rk = np.where(k, V.rank[np.maximum(r, 0)], 1e9); out["real"] = top({}, "FLAMES|real")
    for e, cols in FQ.items():
        out[f"{e}|none"] = top({c: np.zeros(len(A)) for c in cols}, f"FLAMES|{e}|none")
        for m in MODES:
            for j in range(NS):
                d = V.dest(m, KIND[e], j); t = by.reindex(pd.MultiIndex.from_arrays([loc[k], d[r[k]]])).to_numpy(); ok = ~np.isnan(t); new = {}
                for c in cols:
                    g0 = A[c].to_numpy(float); g = np.where(k, 0.0, g0); g[t[ok].astype(int)] = g0[k][ok]; new[c] = g
                out[f"{e}|{m}|{j}"] = top(new, f"FLAMES|{e}|{m}" if j == 0 else None)
    return out, loc, np.array(lu, str)


TIES = {}


def one_top(group, n, score, ok, rank, tag=None):
    """1 for the single chosen gene of each group: highest score, ties broken by distance to the gene body (then to its start, then gene id), the same in every arm. The share of tied groups is stored in TIES."""
    s = np.where(ok, score, -np.inf); mx = np.full(n, -np.inf); np.maximum.at(mx, group, s); h = ok & (s >= mx[group] - 1e-12 * np.abs(np.where(np.isfinite(mx[group]), mx[group], 0))) & np.isfinite(s); r = np.full(n, np.inf); np.minimum.at(r, group[h], rank[h]); w = h & (rank == r[group]); c = np.bincount(group[h], minlength=n)
    if tag is not None:
        TIES[tag] = 100 * float((c > 1).sum() / max((c > 0).sum(), 1))
    return w.astype(np.float32)


def l2g_picks(V, use, chrom, train=None, feats=None, fitter=None):
    """L2G 25.12 LOCO, seeds 601-620 (seed j with move j). use = loci to score. Returns credit weights per master row."""
    params, F0, _ = T.M.published_model(); feats = feats or F0; tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet") if train is None else train; ctr = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str)).to_numpy(str); fitter = fitter or (lambda X, y, s, fi: T.M.fit(X, y, params, s, fi))
    fm = T.M.load_fm(use, feats); r = V.row(fm.studyLocusId, fm.geneId); k = r >= 0; X = np.zeros((V.n, len(feats)), np.float32); X[r[k]] = fm.loc[k, feats].to_numpy(np.float32); here = np.zeros(V.n, bool); here[r[k]] = True; ch = np.array([chrom.get(s, "") for s in V.sl])[V.code]
    Xt, y = tr[feats].to_numpy(np.float32), tr.goldStandardSet.to_numpy(); q = [i for i, f in enumerate(feats) if f in T.FAMILIES["EQTL"] + T.FAMILIES["SQTL"]]; allf = np.arange(len(feats)); noq = np.array([i for i in allf if i not in q]); out = {}
    for j, sd in enumerate(SEEDS):
        sc = {a: np.full(V.n, -np.inf, np.float32) for a in ("real", "none", *MODES)}; src = {}
        for m in MODES:
            d = V.dest(m, KIND["BLOCK"], j); s = np.empty(V.n, int); s[d] = np.arange(V.n); src[m] = s
        for c in np.unique(ch[here]):
            a = ctr != c; t = np.nonzero(here & (ch == c))[0]; f = fitter(Xt[a], y[a], sd, allf); g = fitter(Xt[a], y[a], sd, noq); sc["real"][t] = f.predict_proba(X[t])[:, 1]; sc["none"][t] = g.predict_proba(X[t][:, noq])[:, 1]
            for m in MODES:
                B = X[t].copy(); B[:, q] = X[src[m][t]][:, q]; sc[m][t] = f.predict_proba(B)[:, 1]
        for a, s in sc.items():
            out[f"{a}|{j}"] = one_top(V.code, len(V.sl), s.astype(float), here, V.rank, f"L2G|{a}" if j == 0 else None)
        print("L2G seed", sd, flush=True)
    return out


def cs2g_picks(V, use, body):
    """Published weights and per-variant normalisation; an arm that names no gene is answered by the nearest gene body (Amendment 38)."""
    L = pd.read_parquet(REPO / "results/v122_second_method/links.parquet"); L = L[L.studyLocusId.isin(use)].reset_index(drop=True); A, w = L[CK].to_numpy(float), np.array(CW, float); key = pd.factorize(L.vid.astype(str) + "|" + L.snp)[0]; pip = L.pip.to_numpy(float); row = np.full(len(L), -1); ok = L.gene.notna().to_numpy(); row[ok] = V.row(L.studyLocusId[ok], L.gene[ok]); outside = -2 - np.arange(len(L)); t0 = np.where(row >= 0, row, outside); n = key.max() + 1; N = V.n + len(L) + 2; out = {}

    def top(parts, tag=None):
        k, t, v, p = (np.concatenate(x) for x in zip(*parts)); u = k.astype(np.int64) * (2 * N) + (t + N); q, i = np.unique(u, return_inverse=True); s = np.bincount(i, v); kk, tt = (q // (2 * N)).astype(int), (q % (2 * N)) - N; pp = np.zeros(len(q)); pp[i] = p; tot = np.bincount(kk, s, n); x = pp * np.round(s / np.maximum(tot[kk], 1.0), 3); c = tt >= 0; z = np.bincount(tt[c], x[c], V.n); h = z > 1e-12; o = one_top(V.code, len(V.sl), z, h, V.rank, tag); quiet = (np.bincount(V.code, h, len(V.sl)) == 0)[V.code]; o[quiet] = body[quiet]; return o
    for e, cols in (("GTEX", ["GTeX_Finemapped"]), ("BLOCK", ["GTeX_Finemapped", "eQTLGen_Finemapped"])):
        z = np.isin(CK, cols); b, g = A[:, ~z] @ w[~z], A[:, z] @ w[z]; hb, hg = b > 0, g > 0; base = (key[hb], t0[hb], b[hb], pip[hb]); out["real"] = top([base, (key[hg], t0[hg], g[hg], pip[hg])], "cS2G|real"); out[f"{e}|none"] = top([base], f"cS2G|{e}|none")
        for m in MODES:
            for j in range(NS):
                d = V.dest(m, KIND[e], j); out[f"{e}|{m}|{j}"] = top([base, (key[hg], np.where(row >= 0, d[np.maximum(row, 0)], outside)[hg], g[hg], pip[hg])], f"cS2G|{e}|{m}" if j == 0 else None)
    return out


class Data:
    def __init__(self):
        self.V = V = Mover(); self.A = flames_frame(V); L = pd.read_parquet(V131 / "labels.parquet"); L["key"] = L.studyLocusId + "|" + L.efo; self.P = L[L.key.isin(set(self.A.locus_)) & L.label.isin(["gtex", "eqtl", "sqtl"])].reset_index(drop=True); self.use = set(self.A.sl); self.chrom = dict(zip(L.studyLocusId, L.chrom.astype(str)))
        for s, c in zip(self.A.sl, self.A.chrom):
            self.chrom.setdefault(s, str(c))
        self.body = (V.rank == 0).astype(np.float32)  # nearest gene body, ties broken by the same rule

    def flames_index(self, P, rows):
        if not hasattr(self, "fx"):
            k = (self.A.row >= 0).to_numpy(); self.fx = pd.Series(np.nonzero(k)[0], index=pd.MultiIndex.from_arrays([self.A.locus_[k], self.A.row[k]]))
        return self.fx.reindex(pd.MultiIndex.from_arrays([P.key, rows])).fillna(-1).astype(int).to_numpy()


def picks(D):
    import v128_01_inputs as I
    f = OUT / "stage1_picks_tiebroken.npz"
    if f.exists():
        z = np.load(f); return {k: z[k] for k in z.files}
    a, _, _ = flames_picks(D.V, D.A, I.score); out = {f"FLAMES|{k}": v for k, v in a.items()}; print("FLAMES done", flush=True); out.update({f"cS2G|{k}": v for k, v in cs2g_picks(D.V, D.use, D.body).items()}); print("cS2G done", flush=True); out.update({f"L2G|{k}": v for k, v in l2g_picks(D.V, D.use, D.chrom).items()}); json.dump(TIES, open(OUT / "ties.json", "w"), indent=1); print("share of loci with a tied top score, %", json.dumps({k: round(v, 2) for k, v in TIES.items()}), flush=True); np.savez_compressed(f, **out); return out


def name(m, e, ev, j):
    return f"L2G|{ev}|{j}" if m == "L2G" else f"{m}|real" if ev == "real" else f"{m}|{e}|none" if ev == "none" else f"{m}|{e}|{ev}|{j}"


def credit(D, Z, m, e, ev, P, rows):
    """rows x moves: credit of the gene in master row rows[:, j] under method m with evidence state ev."""
    o = np.zeros((len(P), NS), np.float32)
    for j in range(NS):
        r = rows[:, j] if rows.shape[1] > 1 else rows[:, 0]; w = Z[name(m, e, ev, j)]
        if m == "FLAMES":
            i = D.flames_index(P, r); o[:, j] = np.where(i >= 0, w[np.maximum(i, 0)], 0)
        else:
            o[:, j] = w[r]
    return o


def est(v):
    return {"est": float(v[0]), "ci95": T.ci(v[1:])}


class Boot:
    """Gene clusters and moves (with their seeds) resampled together; several labels are averaged with equal weight."""

    def __init__(self, P, n=NB):
        cl = T.V.gene_clusters([sorted({g, *a, *b}) for g, a, b in zip(P.called, P.tss, P.body)]); u, self.i = np.unique(cl, return_inverse=True); self.k = len(u); r = np.random.default_rng(BSEED); self.W = r.multinomial(self.k, np.full(self.k, 1 / self.k), size=n).astype(np.float32); self.S = r.multinomial(NS, np.full(NS, 1 / NS), size=n) / NS; self.lab = P.label.to_numpy()

    def m(self, Y, labels):
        o = 0
        for l in labels:
            k = self.lab == l; t = np.zeros((self.k, NS)); np.add.at(t, self.i[k], Y[k]); n = np.bincount(self.i[k], minlength=self.k); o = o + np.r_[100 * t.sum() / NS / n.sum(), 100 * ((self.W @ t) * self.S).sum(1) / (self.W @ n)]
        return o / len(labels)


def verdict(r):
    """Words of the registration. r: results by evidence set for the primary move."""
    g, b = r["GTEX"]["FLAMES"]["gain_false"], r["BLOCK"]["FLAMES"]["gain_false"]; mat = lambda x: x["est"] >= MAT and x["ci95"][0] > 0; small = lambda x: x["ci95"][1] < MAT; gt, bt = r["GTEX"]["FLAMES"]["gain_true"], r["BLOCK"]["FLAMES"]["gain_true"]; less = r["BLOCK"]["L2G minus FLAMES"]["gain_false"]["ci95"][0] > 0  # noqa: E731
    if small(g) and small(b) and small(bt):
        return "immune"
    if not mat(b) and not mat(g) and not mat(bt):
        return "undecided"
    sub = (mat(b) or mat(bt)) and not mat(g) and not mat(gt)
    if sub:
        return "not immune (substitutes)"
    return "partly resistant" if less else "not immune"


def analyse(D, Z):
    V, res = D.V, {}
    for mode in MODES:
        res[mode] = {}
        for e in FQ:
            P = D.P[D.P.label.isin(LAB[e])].reset_index(drop=True); r = V.row(P.studyLocusId, P.called); d = np.stack([V.dest(mode, KIND[e], j)[r] for j in range(NS)], 1); ok = (d != r[:, None]).all(1) & (r >= 0) & (D.flames_index(P, r) >= 0); P, r, d = P[ok].reset_index(drop=True), r[ok][:, None], d[ok]
            if DRY:
                g = np.random.default_rng(5); cand = {s: np.nonzero(V.code == i)[0] for i, s in enumerate(V.sl) if s in set(P.studyLocusId)}; r = np.array([g.choice(cand[s]) for s in P.studyLocusId])[:, None]; d = np.stack([np.array([g.choice(cand[s]) for s in P.studyLocusId]) for _ in range(NS)], 1)
            B, o, raw = Boot(P), {"rows": P.label.value_counts().to_dict(), "gene_clusters": 0}, {}; o["gene_clusters"] = int(B.k)
            for m in METHODS[e]:
                c = {"R1": credit(D, Z, m, e, "real", P, r), "R0": credit(D, Z, m, e, "none", P, r), "F1": credit(D, Z, m, e, mode, P, d), "F0": credit(D, Z, m, e, "none", P, d), "X1": credit(D, Z, m, e, mode, P, r)}; b = {k: B.m(v, LAB[e]) for k, v in c.items()}; gt, gf = b["R1"] - b["R0"], b["F1"] - b["F0"]; raw[m] = (gt, gf)
                o[m] = {"gain_true": est(gt), "gain_false": est(gf), "true_minus_false": est(gt - gf), "possible_gain_true": est(100 - b["R0"]), "possible_gain_false": est(100 - b["F0"]), "share_of_possible_true": est(100 * gt / (100 - b["R0"])), "share_of_possible_false": est(100 * gf / (100 - b["F0"])), "false_evidence_on_true_label": est(b["X1"] - b["R0"]), "accuracy_full": est(b["R1"]), "accuracy_without": est(b["R0"]), "accuracy_without_on_moved_label": est(b["F0"])}
                o[m]["by_label"] = {l: {"gain_true": est(B.m(c["R1"] - c["R0"], [l])), "gain_false": est(B.m(c["F1"] - c["F0"], [l]))} for l in LAB[e]}; w = c["R0"] < .5
                o[m]["where_wrong_without"] = {"pct_rows": 100 * float(w.mean()), "gain_true": 100 * float((c["R1"] - c["R0"])[w].mean())}
            for a, z in (("L2G", "FLAMES"), ("cS2G", "FLAMES")):
                if a in raw:
                    o[f"{a} minus {z}"] = {"gain_true": est(raw[a][0] - raw[z][0]), "gain_false": est(raw[a][1] - raw[z][1])}
            res[mode][e] = o
        print(mode, "done", flush=True)
    res["verdict"] = verdict(res["bystander"]); res["verdict_random_move"] = verdict(res["random"]); return res


def counts(D, Z):
    V, o = D.V, {}
    for e in FQ:
        P = D.P[D.P.label.isin(LAB[e])].reset_index(drop=True); r = V.row(P.studyLocusId, P.called); d = np.stack([V.dest("bystander", KIND[e], j)[r] for j in range(NS)], 1); ok = (d != r[:, None]).all(1) & (r >= 0) & (D.flames_index(P, r) >= 0); Q = P[ok].reset_index(drop=True); x = {"rows": Q.label.value_counts().to_dict(), "gene_clusters": int(Boot(Q, 2).k), "label_not_movable": int((~ok).sum()), "moved_label_is_nearest_pct": 100 * float(np.mean([(V.rank[d[ok][:, j]] == 0).mean() for j in range(NS)])), "true_label_is_nearest_pct": 100 * float((V.rank[r[ok]] == 0).mean())}
        for m in METHODS[e]:
            ch = []
            for ev in ("real", "bystander"):
                q = []
                for j in range(0, NS, 5):
                    a, b = Z[name(m, e, ev, j)], Z[name(m, e, "none", j)]; df = np.abs(a - b) > 1e-6
                    if m == "FLAMES":
                        s = set(D.A.locus_.to_numpy()[df]); q.append(100 * Q.key.isin(s).mean())
                    else:
                        s = set(V.sl[np.unique(V.code[df])]); q.append(100 * Q.studyLocusId.isin(s).mean())
                ch.append(round(float(np.mean(q)), 1))
            x[m] = {"top_gene_changes_when_true_evidence_added_pct": ch[0], "when_moved_evidence_added_pct": ch[1]}
        o[e] = x; print(e, json.dumps(x), flush=True)
    json.dump(o, open(OUT / "stage1_counts.json", "w"), indent=1)


def main():
    D = Data(); Z = picks(D); old = pd.read_parquet(REPO / "results/v128_third_method/rows.parquet", columns=["locus_", "pick_FULL", "pick_EQTL_GTEX", "pick_NO_QTL"]).drop_duplicates("locus_").set_index("locus_"); bad = {}
    for a, c in (("FLAMES|real", "pick_FULL"), ("FLAMES|GTEX|none", "pick_EQTL_GTEX"), ("FLAMES|BLOCK|none", "pick_NO_QTL")):  # gate: v128 picks of the same arms
        t = D.A[Z[a] > 0].groupby("locus_").ensg.agg(sorted); q = t.index.intersection(old.index); bad[c] = [len(q), int(sum(len(t[i]) != 1 or t[i][0] not in set(old[c][i]) for i in q))]  # v128 kept ties as sets; the single pick must be one of them
    print("gate against v128 (loci, different):", bad, flush=True)
    if any(b for _, b in bad.values()):
        raise SystemExit("GATE FAILED")
    if COUNTS:
        counts(D, Z); return
    if not DRY:
        fz = json.load(open(REPO / "docs/frozen_inputs/frozen_inputs_v133.json"))
        for p, h in fz["sha256"].items():
            if hashlib.sha256((REPO / p).read_bytes()).hexdigest() != h:
                raise SystemExit(f"HOLD: {p} differs from its registered hash")
    r = analyse(D, Z); r["gate"] = bad; json.dump(r, open(Path(os.environ["V133_DRY_OUT"]) / "stage1.json" if DRY else OUT / "stage1.json", "w"), indent=1); print("finished (dry)" if DRY else json.dumps({"verdict": r["verdict"], "random move": r["verdict_random_move"]}), flush=True)


if __name__ == "__main__":
    main()
