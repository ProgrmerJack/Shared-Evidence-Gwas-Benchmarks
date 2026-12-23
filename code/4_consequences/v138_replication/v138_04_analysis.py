"""v138_04 — Amendment 46: does the overstatement of F61 replicate in independent studies with in-sample fine-mapping? Modes: --selftest, --dry (random genes as calls and truth; scratch output), default = registered run.
Overstatement = gain from GTEx evidence on the labels built from its single calls minus the gain by the encoding gene, SAME signals. Each encoding gene counts once over all studies; bootstrap over blocks of loci closer than 1 Mb. Functions of v136_05.
Writes results/v138_replication/analysis.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v138_replication/ (F65); amendments named in its code: Amendment 46, Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v122_second_method, v136_real_errors.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v138_replication/v138_04_analysis.py  (logged runtime 5 s, logs/v138/v138_04_analysis.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v138/v138_04_analysis.py
End of reproduction notes.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v138_replication"; OLD = REPO / "results/v136_real_errors"; DRY, SELF = "--dry" in sys.argv, "--selftest" in sys.argv; sys.argv = sys.argv[:1]; sys.path.insert(0, str(REPO / "code/4_consequences/v136_real_errors"))
import v136_02_picks as P  # noqa: E402
import v136_05_analysis as A  # noqa: E402

ALL4 = ("EPIC", "MESA_ALL", "ARIC_EA", "ARIC_AA"); EUR = ("EPIC", "MESA_EUR", "ARIC_EA"); HALF = 1.6; ci, Boot = A.ci, A.Boot


def word(o):
    lo, hi = o["ci95"]; return ("replicates" if o["est"] >= HALF else "replicates in sign, at less than half the size") if lo > 0 else "does not replicate" if hi < HALF else "undecided"


def selftest():
    q = lambda a, e, b: {"est": e, "ci95": [a, b]}; assert [word(q(*x)) for x in ((.5, 3, 5), (.2, 1, 1.9), (-1, .2, 1.4), (-1, 1, 3), (-3, -2, -1))] == ["replicates", "replicates in sign, at less than half the size", "does not replicate", "undecided", "does not replicate"]; print("words: self-test passed")  # noqa: E731


def credit(Z, f, arm, Q, fill, rows):
    """rows x 20; fill False: a silent cS2G earns nothing."""
    o = np.zeros((len(Q), A.NS), np.float32); li = Q.li.to_numpy()
    for j in range(A.NS):
        p = Z[f][arm][li] if f == "cs2g" else Z[f][f"{arm}|{j}"][li]; o[:, j] = p == rows
    return o if fill or f != "cs2g" else o * Z[f][arm + "_answers"][li][:, None]


def cell(Z, Q, f, a, b, fill=True):
    """Q: signals with a single call. Reported, true, overstatement; reward and cost at wrong calls; at right calls."""
    B = Boot(Q); c, t = Q.rc.to_numpy(), Q.rt.to_numpy(); D1, D2 = credit(Z, f, a, Q, fill, c) - credit(Z, f, b, Q, fill, c), credit(Z, f, a, Q, fill, t) - credit(Z, f, b, Q, fill, t); w = Q.wrong.to_numpy(); r, v = B.m(D1), B.m(D2); o = {"single calls": len(Q), "genes": int(Q.gene.nunique()), "wrong": int(w.sum()), "wrong, genes": int(Q.gene[w].nunique()), "reported": ci(r), "true": ci(v), "overstatement": ci(r - v)}; o["word"] = word(o["overstatement"])
    if w.sum() >= 20:
        o["wrong calls: gain on the label built from the call"], o["wrong calls: gain by the true gene"] = ci(B.m(D1, w)), ci(B.m(D2, w))
    if (~w).sum() >= 20:
        o["right calls: gain"] = ci(B.m(D2, ~w))
    return o


def mislabelled(Z, Q):
    """Share m of the wrong calls was in fact right (then both judges agree and the row adds nothing); drawn at random, or three times as often where cS2G follows the call. Mean over 40 draws."""
    c, t = Q.rc.to_numpy(), Q.rt.to_numpy(); D = (credit(Z, "cs2g", "FULL", Q, True, c) - credit(Z, "cs2g", "noGTEX", Q, True, c)) - (credit(Z, "cs2g", "FULL", Q, True, t) - credit(Z, "cs2g", "noGTEX", Q, True, t)); w = np.nonzero(Q.wrong.to_numpy())[0]; fo = (Z["cs2g"]["FULL"][Q.li.to_numpy()] == c)[w]; B = Boot(Q); g = np.random.default_rng(46); o = {}
    for en in (1, 3):
        p = np.where(fo, en, 1.0); p /= p.sum()
        for m in (0, .05, .1, .15, .2):
            s = 0
            for _ in range(40 if m else 1):
                x = D.copy(); x[g.choice(w, round(m * len(w)), replace=False, p=p)] = 0; s = s + B.m(x) / (40 if m else 1)
            o[f"{100 * m:.0f}% of wrong calls were right" + (", three times as often where followed" if en == 3 else "")] = ci(s)
    return o


def rates(D, L):
    """Error rates and repeat rates with every denominator of F62."""
    g, e = (D[D.source_e == s].set_index("studyLocusId") for s in ("gtex", "eother")); Q = g[g.single].reset_index(); oth = e.genes.to_dict(); one = e.single.to_dict(); B = Boot(Q); w = Q.wrong.to_numpy(); G = [list(oth.get(s, [])) for s in Q.studyLocusId]; has = np.array([c in x for c, x in zip(Q.called, G)]); only = np.array([bool(one.get(s, False)) for s in Q.studyLocusId]); same = has & only; sil = np.array([len(x) == 0 for x in G]); other = only & ~has; o = {"single GTEx calls": len(Q), "wrong, %": ci(B.m(w)), "nearest gene wrong at the same signals, %": ci(B.m((Q.rank_true != 0).to_numpy())), "loci where both name one gene": int(only.sum())}
    for nm, v, k in (("GTEx wrong, both name one gene: the others name the same wrong gene, %", has, w & only), ("GTEx right, both name one gene: the others name the same gene, %", has, ~w & only), ("all wrong GTEx calls: the others name the same gene (alone or among several), %", has, w), ("all wrong GTEx calls: the same gene as their only one, %", same, w), ("wrong if the others agree, %", w, same), ("wrong if the others are silent, %", w, sil), ("wrong if the others name one other gene, %", w, other)):
        o[nm] = {"n": int(k.sum()), **(ci(B.m(v, k)) if k.sum() >= 15 else {})}
    return o


def main():
    selftest()
    if SELF:
        return
    P.OUT = OUT; K = P.Cand(); L = pd.read_parquet(OUT / "loci.parquet"); D = pd.read_parquet(OUT / "calls.parquet"); Z = {"cs2g": np.load(OUT / "picks_cs2g.npz"), "l2g": np.load(OUT / "picks_l2g.npz")}; Z = {k: {a: v[a] for a in v.files} for k, v in Z.items()}; out = OUT
    if DRY:
        out = Path(os.environ["V138_DRY_OUT"]); out.mkdir(parents=True, exist_ok=True); g = np.random.default_rng(8); n = np.bincount(K.code); st = np.r_[0, np.cumsum(n)[:-1]]; ge = K.K.gene.to_numpy(); ix = pd.Series(np.arange(len(K.sl)), index=K.sl); rnd = lambda s: ge[st[ix.loc[s].to_numpy()] + (g.random(len(s)) * n[ix.loc[s].to_numpy()]).astype(int)]; D["called"] = np.where(D.single, rnd(D.studyLocusId), None); tr = dict(zip(L.studyLocusId, rnd(L.studyLocusId))); D["truth"] = D.studyLocusId.map(tr); D["wrong"] = D.single & (D.called != D.truth)  # noqa: E731
    a = K.K.set_index(["studyLocusId", "gene"]); alt = K.K[K.K.pip_alter >= .5]; enc = dict(zip(L.studyLocusId, L.gene)); tr_alt = set(K.K.studyLocusId[K.K.truth & (K.K.pip_alter > .01)]); pairs = {(enc[s], g) for s, g in zip(alt.studyLocusId, alt.gene) if g != enc[s] and s not in tr_alt}; o = pd.read_parquet(OLD / "cand.parquet", columns=["studyLocusId", "gene", "pip_alter", "truth"]); oe = dict(zip(o.studyLocusId[o.truth], o.gene[o.truth])); ot = set(o.studyLocusId[o.truth & (o.pip_alter > .01)]); x = o[(o.pip_alter >= .5) & ~o.truth]; pairs |= {(oe[s], g) for s, g in zip(x.studyLocusId, x.gene) if s not in ot}
    D = D.merge(L[["studyLocusId", "study", "gene", "block", "cod_true", "rank_true", "pip_top", "gene_in_UKB", "gene_in_A44"]], on="studyLocusId"); D["li"] = np.searchsorted(K.sl, D.studyLocusId.to_numpy(str)); D["rt"] = K.row(D.studyLocusId, D.truth); D["rc"] = np.where(D.single, K.row(D.studyLocusId, D.called.fillna("")), -9); c = K.K.iloc[np.maximum(D.rc, 0)]; D["named"] = D.single & np.array([(t, g) in pairs for t, g in zip(D.gene, D.called)]); D["strict"] = (D.cod_true <= .01) & (np.where(D.single, c.pip_alter.to_numpy(), 0) <= .01) & ~(np.where(D.single, c.para.to_numpy(), False)).astype(bool)
    Q = D[(D.source_e == "gtex") & D.single]; q4 = Q[Q.study.isin(ALL4)]; R = lambda q: q.reset_index(drop=True); pr = q4[~q4.named]; res = {"dry": DRY, "named pairs known": len(pairs), "rows left out as named cases": int(q4.named.sum()), "cS2G": {}}  # noqa: E731
    for nm, q in (("PRIMARY: all four studies, named cases left out", pr), ("nothing left out", q4), ("strict truth (no altering variant in either gene, no paralogue)", q4[q4.strict]), ("European ancestry only (EPIC, MESA European, ARIC European)", Q[Q.study.isin(EUR) & ~Q.named]), ("genes never measured in UKB-PPP", pr[~pr.gene_in_UKB]), ("genes measured in UKB-PPP", pr[pr.gene_in_UKB]), ("full credible sets only (without ARIC)", pr[~pr.study.str.startswith("ARIC")]), ("best variant above 0.5", pr[pr.pip_top > .5]), ("nearest gene is the true one", pr[pr.rank_true == 0]), ("nearest gene is not the true one", pr[pr.rank_true != 0]), *[(f"study {s}", Q[(Q.study == s) & ~Q.named]) for s in (*ALL4, "MESA_EUR", "MESA_AFR", "MESA_HIS", "MESA_CHN", "UKB_INSAMPLE")], *[(f"without {s}", pr[pr.study != s]) for s in ALL4]):
        res["cS2G"][nm] = {"silence filled by the nearest gene (fixed in advance)": cell(Z, R(q), "cs2g", "FULL", "noGTEX"), "silence earns nothing": cell(Z, R(q), "cs2g", "FULL", "noGTEX", False)}; print(nm, "done", flush=True)
    res["mislabelled truth"] = mislabelled(Z, R(pr)); res["rates"] = {nm: rates(D[D.study.isin(s)], L) for nm, s in (("all four studies", ALL4), *[(s, (s,)) for s in (*ALL4, "UKB_INSAMPLE")])}; res["L2G"] = {}; lok = set(Z["l2g"]["sl"]); ix = pd.Series(np.arange(len(Z["l2g"]["sl"])), index=Z["l2g"]["sl"]); Kl = pd.read_parquet(OUT / "in_l2g/cand.parquet"); rl = pd.Series(np.arange(len(Kl)), index=pd.MultiIndex.from_arrays([Kl.studyLocusId, Kl.gene]))
    for nm, s, b in (("eQTL evidence, all eQTL calls", "eqtl", "noE"), ("sQTL evidence, sQTL calls", "sqtl", "noS")):
        q = R(D[(D.source_e == s) & D.single & ~D.named & D.studyLocusId.isin(lok)]); q["li"] = ix.loc[q.studyLocusId].to_numpy(); q["rt"] = rl.reindex(pd.MultiIndex.from_arrays([q.studyLocusId, q.truth])).fillna(-1).astype(int).to_numpy(); q["rc"] = rl.reindex(pd.MultiIndex.from_arrays([q.studyLocusId, q.called])).fillna(-1).astype(int).to_numpy(); res["L2G"][nm] = cell(Z, q, "l2g", "BASE", b)
    p = res["cS2G"]["PRIMARY: all four studies, named cases left out"]; k1, k2 = p.keys(); lo = {s: res["cS2G"][f"without {s}"][k1]["overstatement"]["ci95"][0] > 0 for s in ALL4}; res["decision"] = {"word": p[k1]["word"], "word, silence earns nothing": p[k2]["word"], "holds without each single study": all(lo.values()), "interval above 0 without": lo}; json.dump(res, open(out / "analysis.json", "w"), indent=1); print("finished (dry)" if DRY else "finished")


if __name__ == "__main__":
    main()
