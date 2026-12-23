"""v136_05 — Amendment 44: real colocalisation errors at loci whose gene is known. Modes: --selftest, --dry (called and encoding genes replaced by random candidates; scratch output), default = registered run.
Writes results/v136_real_errors/analysis.json. Per row: A = credit on the gene the source names, with E minus without E; B = credit on the encoding gene, with E minus without E. Each encoding gene counts once within a set of rows; bootstrap over blocks of
loci closer than 1 Mb, and over seeds where models are refitted.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v136_real_errors/ (F61, F62); amendments named in its code: Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v122_second_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v136_real_errors/v136_05_analysis.py  (logged runtime 7 s, logs/v136/v136_05_analysis.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/30_v136/v136_05_analysis.py
End of reproduction notes.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent)); from v136_02_picks import OUT, SEEDS, Cand  # noqa: E402

DRY = "--dry" in sys.argv; NB, BS, MARGIN = (400 if DRY else 5000), 20261440, 2.0; NS = len(SEEDS)
CELLS = {"cS2G, GTEx": ("cs2g", "FULL", "noGTEX", "gtex"), "L2G, eQTL": ("l2g", "BASE", "noE", "eqtl"), "L2G, sQTL": ("l2g", "BASE", "noS", "sqtl"), "L2G, eQTL features from GTEx only": ("l2g", "GT", "noE", "gtex"), "FLAMES without MAGMA (not the published method), GTEx": ("flames", "FULL", "noGTEX", "gtex"), "FLAMES without MAGMA, both GTEx copies": ("flames", "FULL", "noGTEXcopies", "gtex")}


def ci(v):
    x = np.asarray(v[1:], float); x = x[np.isfinite(x)]; return {"est": float(v[0]), "ci95": [float(a) for a in np.percentile(x, [2.5, 97.5])]}


class Boot:
    def __init__(self, Q):
        self.u, self.i = np.unique(Q.block, return_inverse=True); k = len(self.u); g = np.random.default_rng(BS); self.W = g.multinomial(k, np.full(k, 1 / k), size=NB).astype(np.float32); self.S = g.multinomial(NS, np.full(NS, 1 / NS), size=NB) / NS; self.gene = Q.gene.to_numpy()

    def m(self, D, k=None):
        """Percent: point and replicates of the mean over rows k, every encoding gene with total weight 1."""
        k = np.ones(len(D), bool) if k is None else np.asarray(k); D = np.asarray(D, float); D = D if D.ndim == 2 else np.repeat(D[:, None], NS, 1); w = 1 / pd.Series(self.gene[k]).map(pd.Series(self.gene[k]).value_counts()).to_numpy(float); t = np.zeros((len(self.u), NS)); np.add.at(t, self.i[k], D[k] * w[:, None]); n = np.bincount(self.i[k], w, len(self.u))
        with np.errstate(all="ignore"):
            return np.r_[100 * t.sum() / NS / n.sum(), 100 * ((self.W @ t) * self.S).sum(1) / (self.W @ n)]


def word(a, b):
    r = a["ci95"][0] > 0; return ("real errors are rewarded and cost accuracy" if b["ci95"][1] < 0 else "real errors are rewarded; a cost by the true gene is not shown") if r else "reward for real errors not shown"


def value(b):
    lo, hi = b["ci95"]; return "harms" if hi < 0 else "helps, at least 2 points" if lo >= MARGIN else "helps, less than 2 points" if lo > 0 and hi < MARGIN else "helps" if lo > 0 else "no material gain" if hi < MARGIN else "undecided"


def shared_word(q):
    lo, hi = q["ci95"]; return "below the range that misleads (under 10% of loci)" if hi < 10 else "in the range that misleads (25% of loci or more)" if lo >= 25 else "between 10% and 25%, or not settled"



def gains(Z, Q, c):
    """A and B, rows x seeds, and the share of picks that name the called / the encoding gene with and without E."""
    f, a, b, _ = c; z = Z[f]; g = lambda arm, j: (z[arm] if f != "l2g" else z[f"{arm}|{j}"])[Q.li.to_numpy()]; o = {k: np.zeros((len(Q), NS), np.float32) for k in ("c1", "c0", "t1", "t0")}  # noqa: E731
    for j in range(NS):
        p1, p0 = g(a, j), g(b, j); o["c1"][:, j], o["c0"][:, j], o["t1"][:, j], o["t0"][:, j] = p1 == Q.rc, p0 == Q.rc, p1 == Q.rt, p0 == Q.rt
    return o


def cell(Z, Q, c):
    """Q: rows where the source names at least one gene. Wrong / right refer to rows with a single call."""
    f = c[0]; Q = Q[(Z[f]["FULL" if f != "l2g" else "BASE|0"][Q.li] >= 0)].reset_index(drop=True); B = Boot(Q); o = gains(Z, Q, c); A, T = o["c1"] - o["c0"], o["t1"] - o["t0"]; w, s = (Q.single & Q.wrong).to_numpy(), Q.single.to_numpy(); r = s & ~w; res = {"rows": {"any call": len(Q), "single": int(s.sum()), "wrong": int(w.sum())}, "genes": {"single": int(Q.gene[s].nunique()), "wrong": int(Q.gene[w].nunique())}, "blocks_wrong": int(Q.block[w].nunique())}
    a, b = B.m(A, w), B.m(T, w); res["wrong"] = {"gain on the label built from the call": ci(a), "gain by the true gene": ci(b), "difference": ci(a - b), "names the wrong gene, with E": ci(B.m(o["c1"], w)), "names the wrong gene, without E": ci(B.m(o["c0"], w)), "names the true gene, with E": ci(B.m(o["t1"], w)), "names the true gene, without E": ci(B.m(o["t0"], w))}; res["word"] = word(ci(a), ci(b))
    if r.sum() >= 20:
        res["right"] = {"gain": ci(B.m(T, r))}
    a, b = B.m(A, s), B.m(T, s); res["single calls"] = {"gain reported by the benchmark built from the calls": ci(a), "gain by the true gene": ci(b), "overstatement": ci(a - b)}; v = B.m(T); res["all loci with a call"] = {"gain by the true gene": ci(v), "word": value(ci(v)), "accuracy without E": ci(B.m(o["t0"])), "accuracy with E": ci(B.m(o["t1"])), "nearest gene body": ci(B.m((Q.rank_true == 0).to_numpy()))}; return res


def errors(D, K, L):
    """How often is a source wrong? Share of single calls, by nearness; pairs as in Tambets 2024 (every named gene counts)."""
    res = {}
    for s in ("gtex", "eother", "eqtl", "sqtl"):
        Q = D[D.source_e == s].reset_index(drop=True); B = Boot(Q); k = Q.single.to_numpy(); n = (Q.rank_true == 0).to_numpy(); far = Q.dist_true.to_numpy(); m = {"wrong, % of single calls": ci(B.m(Q.wrong, k)), "wrong where the nearest gene is the true one": ci(B.m(Q.wrong, k & n)), "wrong where it is not": ci(B.m(Q.wrong, k & ~n)), "nearest gene wrong at the same loci": ci(B.m(~n, k)), "called gene is the nearest, % of wrong calls": ci(B.m(Q.rank_called == 0, k & Q.wrong.to_numpy()))}
        for nm, x in (("lead inside the true gene", far == 0), ("within 50 kb", (far > 0) & (far <= 50_000)), ("farther", far > 50_000)):
            if (k & x).sum() >= 20:
                m["wrong, lead " + nm if nm != "lead inside the true gene" else "wrong, " + nm] = ci(B.m(Q.wrong, k & x))
        m["pairs"] = {"named genes": int(Q.n.sum()), "precision_pct": 100 * float(Q.truth_named.sum() / Q.n.sum()), "true gene named, % of all loci": 100 * float(Q.truth_named.sum() / len(L)), "nearest gene right, % of all loci": 100 * float((L.rank_true == 0).mean())}; m["rows"] = {"single": int(k.sum()), "any": len(Q)}; res[s] = m
    return res


def shared(D):
    """Do GTEx and the other cohorts make the SAME wrong call? Loci where each names exactly one gene."""
    a, b = (D[(D.source_e == s) & D.single].set_index("studyLocusId") for s in ("gtex", "eother")); i = a.index.intersection(b.index); Q = a.loc[i].reset_index(); Q["other"] = b.called.loc[i].to_numpy(); B = Boot(Q); ow = (Q.other != Q.gene).to_numpy(); gw = Q.wrong.to_numpy(); sm = (Q.other == Q.called).to_numpy(); q = ci(B.m(gw & sm)); o = {"loci with one call each": len(Q), "genes": int(Q.gene.nunique()), "same gene named": ci(B.m(sm)), "both name the same WRONG gene, % of loci": q, "wrong, % of loci where both agree": ci(B.m(gw, sm)), "GTEx wrong, % of loci": ci(B.m(gw)), "if GTEx is wrong, the others make the same wrong call": ci(B.m(sm, gw)), "if GTEx is wrong, the others name the true gene": ci(B.m(~ow, gw)), "counts": {"both same wrong": int((gw & sm).sum()), "GTEx wrong": int(gw.sum()), "others wrong": int(ow.sum())}, "word": shared_word(q)}
    ex = (gw.mean() * ow.mean()) * 100; o["same or different wrong genes expected if errors were independent, % of loci (upper limit for the same one)"] = float(ex); return o, Q


def judged_by_other(Z, Q, c):
    """At loci where GTEx is wrong: gain from GTEx evidence judged by the other cohorts' label."""
    Q = Q.assign(rc=Q.ro); B = Boot(Q); o = gains(Z, Q, c); x = o["c1"] - o["c0"]; gw = Q.wrong.to_numpy(); sm = (Q.other == Q.called).to_numpy(); return {"GTEx wrong, others make the same call": {"rows": int((gw & sm).sum()), "gain judged by the others' label": ci(B.m(x, gw & sm))} if (gw & sm).sum() >= 15 else {"rows": int((gw & sm).sum())}, "GTEx wrong, others differ": {"rows": int((gw & ~sm).sum()), "gain judged by the others' label": ci(B.m(x, gw & ~sm))} if (gw & ~sm).sum() >= 15 else {"rows": int((gw & ~sm).sum())}}


def selftest():
    q = lambda a, b: {"est": (a + b) / 2, "ci95": [a, b]}; assert word(q(1, 5), q(-5, -1)).endswith("cost accuracy") and word(q(1, 5), q(-5, 1)).endswith("not shown") and word(q(-1, 5), q(-5, -1)) == "reward for real errors not shown"  # noqa: E731
    assert [value(q(*x)) for x in ((-3, -1), (2.5, 5), (.5, 1.5), (.5, 4), (-1, 1), (-1, 4))] == ["harms", "helps, at least 2 points", "helps, less than 2 points", "helps", "no material gain", "undecided"]; assert shared_word(q(1, 8)).startswith("below") and shared_word(q(26, 40)).startswith("in the") and shared_word(q(5, 20)).startswith("between"); print("words: self-test passed")


def main():
    selftest()
    if "--selftest" in sys.argv:
        return
    K = Cand(); L = pd.read_parquet(OUT / "loci.parquet"); D = pd.read_parquet(OUT / "calls.parquet"); out = OUT
    if DRY:
        out = Path(os.environ["V136_DRY_OUT"]); out.mkdir(parents=True, exist_ok=True); g = np.random.default_rng(6); n = np.bincount(K.code); st = np.r_[0, np.cumsum(n)[:-1]]; gene = K.K.gene.to_numpy(); ix = pd.Series(np.arange(len(K.sl)), index=K.sl); rnd = lambda s: gene[st[ix.loc[s].to_numpy()] + (g.random(len(s)) * n[ix.loc[s].to_numpy()]).astype(int)]; tr = dict(zip(L.studyLocusId, rnd(L.studyLocusId))); D["called"] = np.where(D.single, rnd(D.studyLocusId), None); D["truth"] = D.studyLocusId.map(tr); D["wrong"] = D.single & (D.called != D.truth); L["rank_true"] = K.rank[K.row(L.studyLocusId, L.studyLocusId.map(tr))]  # noqa: E731
    Z = {"cs2g": np.load(OUT / "picks_cs2g.npz"), "l2g": np.load(OUT / "picks_l2g.npz")}; Z["flames"] = np.load(OUT / "picks_flames.npz") if (OUT / "picks_flames.npz").exists() else None; Z = {k: ({a: v[a] for a in v.files} if v is not None else None) for k, v in Z.items()}; a = K.K.set_index(["studyLocusId", "gene"])
    D = D.merge(L[["studyLocusId", "gene", "first", "seen", "block", "cod_true", "rank_true", "source"]], on="studyLocusId"); D["li"] = np.searchsorted(K.sl, D.studyLocusId.to_numpy(str)); D["rt"] = K.row(D.studyLocusId, D.truth); D["rc"] = np.where(D.single, K.row(D.studyLocusId, D.called.fillna("")), -9); c = K.K.iloc[np.maximum(D.rc, 0)]; D["rank_called"] = np.where(D.single, c["rank"].to_numpy(), -1); D["call_alter"] = np.where(D.single, c.pip_alter.to_numpy(), 0); D["call_para"] = np.where(D.single, c.para.to_numpy(), False).astype(bool); D["dist_true"] = K.K.dbody.to_numpy()[D.rt]
    new = ~D.seen; clean = (D.cod_true <= .01) & (D.call_alter <= .01) & ~D.call_para; S = {"new genes, all signals": new, "new genes, strongest signal only": new & D["first"], "PRIMARY: new genes, clean truth (no altering variant in either gene, called gene no paralogue)": new & clean, "new genes, strongest signal, clean truth": new & D["first"] & clean, "seen genes (known from F57)": D.seen, "new genes, UKB-PPP": new & (D.source == "UKB_PPP_EUR"), "new genes, Sun 2018": new & (D.source == "Sun_2018")}; LN = L[~L.seen]; res = {"dry": DRY, "cells": {}, "errors": {}, "shared": {}}
    for nm, c in CELLS.items():
        if Z[c[0]] is not None:
            res["cells"][nm] = {s: cell(Z, D[k & (D.source_e == c[3])].reset_index(drop=True), c) for s, k in S.items()}; print(nm, "done", flush=True)
    for s, k, l in (("new genes, all signals", new, LN), ("new genes, strongest signal only", new & D["first"], LN[LN["first"]]), ("new genes, clean truth", new & clean, LN)):
        res["errors"][s] = errors(D[k], K, l); w, Q = shared(D[k]); res["shared"][s] = w
        Q["ro"] = K.row(Q.studyLocusId, Q.other); res["shared"][s]["judged_by_the_other_source"] = {n: judged_by_other(Z, Q, CELLS[n]) for n in ("cS2G, GTEx", "L2G, eQTL features from GTEx only")}
    C = pd.read_parquet(OUT / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4", "tissue"]); C = C[(C.kind == "eqtl") & (C.project == "GTEx") & C.cis & (C.h4 >= .8)].drop_duplicates(["studyLocusId", "geneId", "tissue"]); d = D[new & (D.source_e == "gtex") & D.single][["studyLocusId", "called", "wrong", "gene"]]; C = C.merge(d, left_on=["studyLocusId", "geneId"], right_on=["studyLocusId", "called"]); t = C.groupby("tissue").agg(calls=("wrong", "size"), wrong=("wrong", "mean")); n = C.groupby("studyLocusId").tissue.nunique(); d["tissues"] = d.studyLocusId.map(n); res["tissue"] = {"per tissue": {k: {"calls": int(a), "wrong_pct": round(100 * float(b), 1)} for k, a, b in t[t.calls >= 30].itertuples()}, "by number of tissues": {f"{a} to {b}": {"calls": int(k.sum()), "wrong_pct": round(100 * float(d.wrong[k].mean()), 1)} for a, b in ((1, 1), (2, 5), (6, 99)) for k in [(d.tissues >= a) & (d.tissues <= b)] if k.sum()}}
    p = {k: res["cells"]["cS2G, GTEx"][k] for k in S}; CL = "PRIMARY: new genes, clean truth (no altering variant in either gene, called gene no paralogue)"; x = p[CL]; q = lambda k: p[k]["wrong"]["gain on the label built from the call"]; res["decision"] = {"word": x["word"], "robust": bool(q("new genes, all signals")["ci95"][0] > 0 and q("new genes, strongest signal, clean truth")["est"] > 0), "value of GTEx evidence in cS2G by the true gene, new genes, all loci with a call": p["new genes, all signals"]["all loci with a call"]["word"], "shared errors": res["shared"]["new genes, clean truth"]["word"]}; json.dump(res, open(out / "analysis.json", "w"), indent=1); print("finished (dry)" if DRY else "finished")


if __name__ == "__main__":
    main()
