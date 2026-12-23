"""v143_02 — does CALDERA's separation help other models and other labelling evidence? (Amendment 51e). Main engine.
L2G 25.12 features (27, as Amendment 39), fixed settings of Amendment 39: xgboost (primary) and logistic regression (C = 1 on
standardised features). Test labels: burden, CRISPRi, metabolite (v129 panel, coincidence <= 0.25; Amendment 39's test set),
each gene once per type; 8 chromosome groups of Amendment 39 held out; ties broken by distance to the gene body, then TSS.
Arms (equal size: every arm copies the LITTLE draw's number of genes and loci per gene, M = 240, at most 5 loci per gene):
  LITTLE   little-shared labels of the other two test types (Amendment 39's reference)
  QTLown   labels built from eQTL/sQTL/pQTL colocalisation, trained at the credible set whose colocalisation named the gene
  QTLsep   the SAME genes and pairs, trained at a separated credible set of the same study (v143_00: lead within 300 kb of the
           gene body, no candidate with QTL colocalisation h4 >= 0.8)
  CODown / CODsep  the same for genes named by a coding variant of the set itself (separated set: no candidate with vepMaximum >= 0.66)
Intervals: replicates redraw 2 Mb windows (training and test genes together, multinomial) with refits; replicates 0..NSEED-1
have unit weights and different seeds (point = their mean).
Usage: v143_02_sep.py <xgb|logit> [--random] [--counts]. Writes results/v143_caldera_mechanism/sep_<model>{,_random}.json and .npz.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v143_caldera_mechanism/ (F68); amendments named in its code: Amendment 51, Amendment 39.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v132_training_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: V143_NB=1000 V143_PROC=10 .venv/bin/python code/6_remedies/v143_caldera_mechanism/v143_02_sep.py xgb  (log logs/v143_sep_xgb.log; runtime not recorded)
  Run: V143_NB=1000 V143_PROC=10 .venv/bin/python code/6_remedies/v143_caldera_mechanism/v143_02_sep.py logit  (log logs/v143_sep_logit.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v143/v143_02_sep.py
End of reproduction notes.
"""
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v143_caldera_mechanism"; A39 = REPO / "results/v132_training_cost"
PRIM = ["BURDEN", "CRISPRI", "METAB"]; LITTLE = {"BURDEN": ["CRISPRI", "METAB"], "CRISPRI": ["BURDEN", "METAB"], "METAB": ["BURDEN", "CRISPRI"]}; QT = ["EQTL", "SQTL", "PQTL"]
M, CAP, NSEED, NB, NG = 240, 5, 10, int(os.environ.get("V143_NB", 200)), 8; ARMS = ["LITTLE", "QTLown", "QTLsep", "CODown", "CODsep"]; RND = "--random" in sys.argv; NP = int(os.environ.get("V143_PROC", 10))
XGB = dict(objective="binary:logistic", max_depth=5, min_child_weight=10, subsample=.8, colsample_bytree=.8, alpha=1, eta=.05, scale_pos_weight=.8, nthread=1); XGB["lambda"] = 1
G = {}


def windows(genes):
    sys.path[:0] = [str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
    from v100_10_b1_benchmarks import genes_pc
    g = genes_pc().drop_duplicates("gene"); w = dict(zip(g.gene, g.chrom.astype(str) + ":" + (g.tss // 2_000_000).astype(str))); return np.array([w.get(x, x) for x in genes])


def block(npz):
    """loci of a feature file as (matrix, start, n, index of locus id, genes)."""
    z = np.load(npz, allow_pickle=False); return {"X": z["X"].astype(np.float32), "start": z["start"], "n": z["n"], "ix": {s: i for i, s in enumerate(z["sl"])}, "gene": z["gene"]}


def load():
    z = np.load(A39 / "data_l2g.npz", allow_pickle=False); U = pd.read_parquet(A39 / "units_l2g.parquet"); D = {"X": z["X"].astype(np.float32), "start": z["start"], "n": z["n"], "tb": z["tb"], "sl": z["sl"], "gene": z["gene"]}
    gmap = U.drop_duplicates("chrom").set_index("chrom").group.to_dict(); ty = U.type.to_numpy()[z["r_u"]]; ok = z["r_hit"] >= 0
    P = pd.DataFrame({"u": z["r_u"], "type": ty, "locus": z["r_locus"], "hit": z["r_hit"]})[ok].reset_index(drop=True); P["gene"] = U.gene.to_numpy()[P.u]; P["group"] = U.group.to_numpy()[P.u]; P["coding"] = U.coding.to_numpy()[P.u]
    if RND:
        r = np.random.default_rng(14301); P["hit"] = [int(D["start"][l] + r.integers(0, D["n"][l])) for l in P.locus]
    S = pd.read_parquet(OUT / "sep_loci.parquet"); S["group"] = S.chromosome.astype(str).map(gmap); S = S[S.group.notna()].reset_index(drop=True); S["group"] = S.group.astype(int)
    S["kind"] = np.where(S.type == "CODING_OWN", "COD", "QTL"); S["unit"] = S.type + "|" + S.gene
    own, sep = block(OUT / "own_features.npz"), block(OUT / "sep_features.npz")
    allg = np.r_[P.gene.to_numpy(), S.gene.to_numpy()]; w = windows(np.unique(allg)); wm = dict(zip(np.unique(allg), w)); P["win"] = P.gene.map(wm); S["win"] = S.gene.map(wm)
    wins = np.unique(np.r_[P.win, S.win]); wi = {x: i for i, x in enumerate(wins)}; P["wi"] = P.win.map(wi); S["wi"] = S.win.map(wi)
    G.update(D=D, P=P, S=S, own=own, sep=sep, nwin=len(wins))


def rows_of(blk, sl, gene):
    """feature rows and labels of one training locus; None if missing."""
    i = blk["ix"].get(sl)
    if i is None:
        return None
    a = blk["start"][i]; b = a + blk["n"][i]; y = (blk["gene"][a:b] == gene).astype(np.float32)
    return (blk["X"][a:b], y) if y.sum() == 1 else None


def little_pool(P, types, g):
    q = P[P.type.isin(types) & (P.group != g)]; return {u: d.index.to_numpy() for u, d in q.groupby("u")}


def fit_score(kind, X, y, w, Z, seed):
    if kind == "xgb":
        import xgboost as xgb
        b = xgb.train({**XGB, "seed": seed}, xgb.DMatrix(X, y, weight=w), 100); return b.predict(xgb.DMatrix(Z))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    s = StandardScaler().fit(X, sample_weight=w); m = LogisticRegression(C=1.0, max_iter=3000).fit(s.transform(X), y, sample_weight=w); return m.decision_function(s.transform(Z))


def top1(D, loci, hits, s):
    n = D["n"][loci]; st = np.r_[0, np.cumsum(n)[:-1]]; out = np.zeros(len(loci), bool)
    for j, (a, k) in enumerate(zip(st, n)):
        v = s[a:a + k]; t = np.flatnonzero(v == v.max()); i0 = D["start"][loci[j]]; best = t[np.argmin(D["tb"][i0 + t])]; out[j] = (i0 + best) == hits[j]
    return out


def job(args):
    kind, r = args; D, P, S = G["D"], G["P"], G["S"]; seed = 14300 + r; rng = np.random.default_rng([14300, r]); wt = np.ones(G["nwin"]) if r < NSEED else np.random.default_rng([14399, r]).multinomial(G["nwin"], np.full(G["nwin"], 1 / G["nwin"])).astype(float)
    credit = {a: np.full(len(P), np.nan, np.float32) for a in ARMS}
    for t in PRIM:
        for g in range(NG):
            te = np.nonzero(((P.type == t) & (P.group == g)).to_numpy())[0]
            if not len(te):
                continue
            pool = little_pool(P, LITTLE[t], g); units = np.array(list(pool)); units = units[wt[P.wi.to_numpy()[[pool[u][0] for u in units]]] > 0] if len(units) else units
            units = rng.permutation(units)[:M]; cnt = np.array([min(CAP, len(pool[u])) for u in units])
            sets = {"LITTLE": [(None, int(D["start"][P.locus[i]]), P.locus[i], P.hit[i], P.wi[i]) for u, c in zip(units, cnt) for i in rng.permutation(pool[u])[:c]]}
            for kd in ("QTL", "COD"):
                q = S[(S.kind == kd) & (S.group != g)]; q = q[wt[q.wi.to_numpy()] > 0]; byu = {u: d.index.to_numpy() for u, d in q.groupby("unit")}; ul = np.array(list(byu)); nr = np.array([len(byu[u]) for u in ul]); left = rng.permutation(len(ul)); used = np.zeros(len(ul), bool); chosen = []
                for c in sorted(cnt, reverse=True):
                    okk = ~used[left] & (nr[left] >= c); j = left[np.argmax(okk)] if okk.any() else left[np.argmax(np.where(used[left], -1, nr[left]))]; used[j] = True; chosen += list(rng.permutation(byu[ul[j]])[:c])
                sets[kd + "own"] = [("own", S.own_locus[i], S.gene[i], S.wi[i]) for i in chosen]; sets[kd + "sep"] = [("sep", S.sep_locus[i], S.gene[i], S.wi[i]) for i in chosen]
            tl = P.locus.to_numpy()[te]; Z = np.concatenate([D["X"][D["start"][l]:D["start"][l] + D["n"][l]] for l in tl])
            for a in ARMS:
                Xs, ys, ws = [], [], []
                for e in sets[a]:
                    if e[0] is None:
                        _, a0, l, h, wv = e; Xs.append(D["X"][a0:a0 + D["n"][l]]); yy = np.zeros(D["n"][l], np.float32); yy[h - a0] = 1; ys.append(yy); ws.append(np.full(D["n"][l], wt[wv], np.float32))
                    else:
                        rr = rows_of(G[e[0]], e[1], e[2])
                        if rr is not None:
                            Xs.append(rr[0]); ys.append(rr[1]); ws.append(np.full(len(rr[1]), wt[e[3]], np.float32))
                s = fit_score(kind, np.vstack(Xs), np.concatenate(ys), np.concatenate(ws), Z, seed); credit[a][te] = top1(D, tl, P.hit.to_numpy()[te], s)
    return r, credit


def main():
    kind = sys.argv[1]; load(); P = G["P"]
    if "--counts" in sys.argv:
        S = G["S"]; print(S.groupby("kind").agg(rows=("gene", "size"), units=("unit", "nunique"), genes=("gene", "nunique")).to_string()); print(S.groupby(["kind", "group"]).unit.nunique().unstack().to_string()); return
    with mp.get_context("fork").Pool(NP, maxtasksperchild=4) as p:
        res = dict(p.imap_unordered(job, [(kind, r) for r in range(NSEED + NB)]))
    C = {a: np.vstack([res[r][a] for r in range(NSEED + NB)]) for a in ARMS}; sfx = f"{kind}{'_random' if RND else ''}"; np.savez_compressed(OUT / f"sep_{sfx}.npz", **C)
    summarise(kind, C, sfx)


def summarise(kind, C, sfx):
    P = G["P"]; wcount = lambda r: np.ones(G["nwin"]) if r < NSEED else np.random.default_rng([14399, r]).multinomial(G["nwin"], np.full(G["nwin"], 1 / G["nwin"])).astype(float)  # noqa: E731
    out = {"model": kind, "sets": {}}
    sets = [("ALL LOCI", np.ones(len(P), bool)), ("NONCODING units (coding share < 0.5)", (P.coding < .5).to_numpy())] + [(t, (P.type == t).to_numpy()) for t in PRIM]
    for s, k in sets:
        k = k & P.type.isin(PRIM).to_numpy()
        q = P[k]; gi = q.groupby("u", sort=True).ngroup().to_numpy(); uw = pd.Series(q.wi.to_numpy()).groupby(gi).first().to_numpy(); acc = {}
        for a in ARMS:
            v = pd.DataFrame(C[a][:, k].T).groupby(gi).mean().to_numpy().T
            acc[a] = np.array([100 * np.nansum(wcount(r)[uw] * v[r]) / np.sum(wcount(r)[uw] * ~np.isnan(v[r])) for r in range(len(v))])
        o = out["sets"][s] = {"genes": int(gi.max() + 1), "accuracy": {a: float(v[:NSEED].mean()) for a, v in acc.items()}, "contrasts": {}}
        for c, (x, y), words in (("QTL: separation gain (QTLsep minus QTLown)", ("QTLsep", "QTLown"), ("separation helps", "separation hurts", "no material gain")), ("QTL: cost left after separation (LITTLE minus QTLsep)", ("LITTLE", "QTLsep"), ("cost shown", "opposite", "no material cost")), ("QTL: cost at the own locus (LITTLE minus QTLown, Amendment 39's contrast on these genes)", ("LITTLE", "QTLown"), ("cost shown", "opposite", "no material cost")),
                                  ("coding: separation gain (CODsep minus CODown)", ("CODsep", "CODown"), ("separation helps", "separation hurts", "no material gain")), ("coding: cost left after separation (LITTLE minus CODsep)", ("LITTLE", "CODsep"), ("cost shown", "opposite", "no material cost"))):
            d = acc[x] - acc[y]; lo, hi = np.percentile(d[NSEED:], [2.5, 97.5]); o["contrasts"][c] = {"est": float(d[:NSEED].mean()), "ci95": [float(lo), float(hi)], "word": words[0] if lo > 0 else words[1] if hi < 0 else words[2] if hi < 2 else "undecided"}
    json.dump(out, open(OUT / f"sep_{sfx}.json", "w"), indent=1); print(json.dumps(out, indent=1)[:4000])


if __name__ == "__main__":
    main()
