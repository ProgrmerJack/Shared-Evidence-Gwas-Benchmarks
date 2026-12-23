"""v145_01 — can QTL-built training labels be used without their cost? (Amendment 53). Main engine.
Amendment 39's settings: L2G 25.12 features (27), xgboost with Amendment 39's fixed parameters (primary) or logistic regression
(C = 1 on standardised features), M = 240 genes and at most 5 loci per gene in the LITTLE draw, every other arm copies its sizes,
8 chromosome groups held out, ties broken by distance to the gene body then TSS, test labels burden, CRISPRi, metabolite (filtered,
Amendment 39's set), each gene once.
Arms. LITTLE (little-shared labels of the other two test types); QTL (eQTL/sQTL/pQTL-built labels, same sizes);
MIXk = the LITTLE draw plus k QTL draws of the same sizes (k = 3 primary, 1 secondary), all features;
R1_k = the same rows, at every QTL-labelled locus the features of the QTL family that named the gene set to missing for every
candidate (xgboost: NaN; logistic: the mean of the unmasked training rows); R1all_k = all three QTL families missing there;
NOQ_k = the same rows, no QTL feature anywhere (training and test);
R2a = labels called by GTEx eQTL colocalisation, every QTL feature recomputed from the other sources only (training and test);
R2a_base = the same rows with the published features; R2b = labels called by other eQTL sources only, QTL features from GTEx /
UKB-PPP only; R2b_base likewise.
Two passes. MAIN: test labels as above; training per test type. TRUTH: cis-pQTL signals of v136 and v138, truth = the encoding
gene; every unit whose gene is a truth gene is left out of every training pool; the LITTLE pool is all three little-shared types;
one training set per held-out group.
Intervals: replicates 0..19 are seeds with unit weights; the others redraw 2 Mb windows (training and test genes together) with refits.
Usage: v145_01_mask.py <xgb|logit> <main|truth> [--random] [--nb N]. Writes results/v145_masking_remedy/<pass>_<model>{_random}.npz/.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v145_masking_remedy/ (F73); amendments named in its code: Amendment 39, Amendment 53.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v132_training_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: V145_PROC=10 .venv/bin/python code/6_remedies/v145_masking_remedy/v145_01_mask.py xgb main --nb 400  (log logs/v145_main_xgb.log; runtime not recorded)
  Run: V145_PROC=10 .venv/bin/python code/6_remedies/v145_masking_remedy/v145_01_mask.py xgb truth --nb 400  (log logs/v145_truth_xgb.log; runtime not recorded)
  Run: V145_PROC=10 .venv/bin/python code/6_remedies/v145_masking_remedy/v145_01_mask.py logit main --nb 200  (log logs/v145_main_logit.log; runtime not recorded)
  Run: V145_PROC=10 .venv/bin/python code/6_remedies/v145_masking_remedy/v145_01_mask.py logit truth --nb 200  (log logs/v145_truth_logit.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/35_v145/v145_01_mask.py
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
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v145_masking_remedy"; A39 = REPO / "results/v132_training_cost"
PRIM = ["BURDEN", "CRISPRI", "METAB"]; LITTLE = {"BURDEN": ["CRISPRI", "METAB"], "CRISPRI": ["BURDEN", "METAB"], "METAB": ["BURDEN", "CRISPRI"]}; QT = ["EQTL", "SQTL", "PQTL"]; FAM = {"EQTL": "eQtl", "SQTL": "sQtl", "PQTL": "pQtl"}
M, CAP, NSEED, NG = 240, 5, 20, 8; RND = "--random" in sys.argv; NB = int(sys.argv[sys.argv.index("--nb") + 1]) if "--nb" in sys.argv else 200; NP = int(os.environ.get("V145_PROC", 10))
ARMS = ["LITTLE", "QTL", "MIX1", "R1_1", "R1all_1", "NOQ_1", "MIX3", "R1_3", "R1all_3", "NOQ_3", "R2a", "R2a_base", "R2b", "R2b_base"]
XGB = dict(objective="binary:logistic", max_depth=5, min_child_weight=10, subsample=.8, colsample_bytree=.8, alpha=1, eta=.05, scale_pos_weight=.8, nthread=1); XGB["lambda"] = 1
G = {}


def windows(genes):
    sys.path[:0] = [str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
    from v100_10_b1_benchmarks import genes_pc
    g = genes_pc().drop_duplicates("gene"); w = dict(zip(g.gene, g.chrom.astype(str) + ":" + (g.tss // 2_000_000).astype(str))); return {x: w.get(x, x) for x in genes}


def load(pas):
    z = np.load(A39 / "data_l2g.npz", allow_pickle=False); U = pd.read_parquet(A39 / "units_l2g.parquet"); d = np.load(OUT / "data.npz", allow_pickle=False)
    feats = [str(x) for x in z["feats"]]; qcols = [str(x) for x in d["qcols"]]; qi = np.array([feats.index(x) for x in qcols]); fam = {k: np.array([feats.index(x) for x in qcols if x.startswith(v)]) for k, v in FAM.items()}
    D = {"X": z["X"].astype(np.float32), "XA": d["XA"], "XB": d["XB"], "start": z["start"], "n": z["n"], "tb": z["tb"]}
    gmap = U.drop_duplicates("chrom").set_index("chrom").group.to_dict(); gm = lambda c: int(gmap.get(str(c), 0))  # noqa: E731
    P = pd.DataFrame({"u": z["r_u"], "locus": z["r_locus"], "hit": z["r_hit"]}); P = P[P.hit >= 0].reset_index(drop=True); P["type"] = U.type.to_numpy()[P.u]; P["gene"] = U.gene.to_numpy()[P.u]; P["group"] = U.group.to_numpy()[P.u]; P["coding"] = U.coding.to_numpy()[P.u]; P["src"] = "D"
    r = np.load(OUT / "r2.npz", allow_pickle=False); R2 = {"X": r["X"], "XA": r["XA"], "XB": r["XB"], "start": r["start"], "n": r["n"]}
    Q = pd.DataFrame({"type": r["r_type"], "locus": r["r_locus"], "hit": r["r_hit"], "gene": r["r_gene"]}); Q["group"] = [gm(c) for c in r["r_chrom"]]; Q["type"] = Q.type.map({"GTEX": "GTEX", "EQTL_OTHER": "OTHER"}); Q["src"] = "R2"
    T = np.load(OUT / "truth.npz", allow_pickle=False); TR = {"X": T["X"], "XA": T["XA"], "XB": T["XB"], "start": T["start"], "n": T["n"], "tb": T["tb"]}
    TT = pd.DataFrame({"locus": np.arange(len(T["sl"])), "hit": T["hit"], "gene": T["tgene"], "set": [s.split("|")[0] for s in T["sl"]]}); TT["group"] = [gm(c) for c in T["chrom"]]; TT["type"] = "TRUTH"
    if pas == "truth":
        tg = set(TT.gene); P = P[~P.gene.isin(tg) | P.type.isin(PRIM) & False].reset_index(drop=True); Q = Q[~Q.gene.isin(tg)].reset_index(drop=True)
    if RND:
        rr = np.random.default_rng(14501); P.loc[P.type.isin(PRIM), "hit"] = [int(D["start"][l] + rr.integers(0, D["n"][l])) for l in P.locus[P.type.isin(PRIM)]]; TT["hit"] = [int(TR["start"][l] + rr.integers(0, TR["n"][l])) for l in TT.locus]
    wm = windows(set(P.gene) | set(Q.gene) | set(TT.gene)); wins = sorted(set(wm.values())); wi = {w: i for i, w in enumerate(wins)}
    for f in (P, Q, TT):
        f["wi"] = f.gene.map(wm).map(wi).astype(int)
    G.update(D=D, P=P, R2=R2, Q=Q, TR=TR, TT=TT, qi=qi, fam=fam, nwin=len(wins), feats=feats, pas=pas)


def pool(F, types, g, wt):
    q = F[F.type.isin(types) & (F.group != g)]; q = q[wt[q.wi.to_numpy()] > 0]; return {u: d.index.to_numpy() for u, d in q.groupby(["type", "gene"])}


def match(rng, byu, want, used):
    """one unused unit per wanted number of loci, with at least that many where possible; returns row indices."""
    ul = [u for u in byu if u not in used]; nr = np.array([len(byu[u]) for u in ul]); order = rng.permutation(len(ul)); taken = np.zeros(len(ul), bool); rows = []
    for c in sorted(want, reverse=True):
        ok = ~taken[order] & (nr[order] >= c); j = order[np.argmax(ok)] if ok.any() else order[np.argmax(np.where(taken[order], -1, nr[order]))]; taken[j] = True; used.add(ul[j]); rows += list(rng.permutation(byu[ul[j]])[:c])
    return rows


def assemble(rows, src, mode, W, wt):
    """training matrix for rows of table src ('D' or 'R2'); mode: None, 'fam' (mask the labelling family), 'all' (mask all QTL), 'A'/'B' (QTL columns from that source)."""
    S = G["D"] if src == "D" else G["R2"]; F = G["P"] if src == "D" else G["Q"]; Xs, ys, ws = [], [], []
    for i in rows:
        l, h = F.locus[i], F.hit[i]; a, n = S["start"][l], S["n"][l]; x = S["X"][a:a + n].copy()
        if mode in ("A", "B"):
            x[:, G["qi"]] = S["X" + mode][a:a + n]
        elif mode in ("fam", "all") and F.type[i] in QT:
            x[:, G["qi"] if mode == "all" else G["fam"][F.type[i]]] = np.nan
        y = np.zeros(n, np.float32); y[h - a] = 1; Xs.append(x); ys.append(y); ws.append(np.full(n, wt[F.wi[i]], np.float32))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)


def fit_score(kind, X, y, w, Z, seed, drop):
    keep = np.array([i for i in range(X.shape[1]) if i not in set(drop)]); X, Z = X[:, keep], Z[:, keep]
    if kind == "xgb":
        import xgboost as xgb
        b = xgb.train({**XGB, "seed": seed}, xgb.DMatrix(X, y, weight=w), 100); return b.predict(xgb.DMatrix(Z))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    mu = np.nanmean(X, 0); X = np.where(np.isnan(X), mu, X); s = StandardScaler().fit(X, sample_weight=w); m = LogisticRegression(C=1.0, max_iter=3000).fit(s.transform(X), y, sample_weight=w); return m.decision_function(s.transform(Z))


def top1(S, loci, hits, s):
    out = np.zeros(len(loci), bool); o = 0
    for j, l in enumerate(loci):
        a, n = S["start"][l], S["n"][l]; v = s[o:o + n]; o += n; t = np.flatnonzero(v == v.max()); out[j] = (a + t[np.argmin(S["tb"][a + t])]) == hits[j]
    return out


def test_matrix(S, loci, mode):
    Z = np.vstack([S["X"][S["start"][l]:S["start"][l] + S["n"][l]] for l in loci]).copy()
    if mode in ("A", "B"):
        Z[:, G["qi"]] = np.vstack([S["X" + mode][S["start"][l]:S["start"][l] + S["n"][l]] for l in loci])
    return Z


def arms_for(rng, g, wt, little_types):
    P, Q = G["P"], G["Q"]; lp = pool(P, little_types, g, wt); units = list(lp); units = [units[i] for i in rng.permutation(len(units))[:M]]; c0 = [min(CAP, len(lp[u])) for u in units]
    base = [i for u, c in zip(units, c0) for i in rng.permutation(lp[u])[:c]]; qp = pool(P, QT, g, wt); used = set(); q = [match(rng, qp, c0, used) for _ in range(3)]
    ga, ot = pool(Q, ["GTEX"], g, wt), pool(Q, ["OTHER"], g, wt)
    rows = {"LITTLE": ("D", base, None, []), "QTL": ("D", q[0], None, []), "MIX1": ("D", base + q[0], None, []), "R1_1": ("D", base + q[0], "fam", []), "R1all_1": ("D", base + q[0], "all", []), "NOQ_1": ("D", base + q[0], None, "Q"),
            "MIX3": ("D", base + q[0] + q[1] + q[2], None, []), "R1_3": ("D", base + q[0] + q[1] + q[2], "fam", []), "R1all_3": ("D", base + q[0] + q[1] + q[2], "all", []), "NOQ_3": ("D", base + q[0] + q[1] + q[2], None, "Q")}
    a_rows, b_rows = match(rng, ga, c0, set()), match(rng, ot, c0, set())
    rows.update({"R2a": ("R2", a_rows, "B", []), "R2a_base": ("R2", a_rows, None, []), "R2b": ("R2", b_rows, "A", []), "R2b_base": ("R2", b_rows, None, [])})
    return rows


def job(args):
    kind, r = args; P, TT = G["P"], G["TT"]; seed = 14500 + r; rng = np.random.default_rng([14500, r]); wt = np.ones(G["nwin"]) if r < NSEED else np.random.default_rng([14599, r]).multinomial(G["nwin"], np.full(G["nwin"], 1 / G["nwin"])).astype(float)
    if G["pas"] == "main":
        cred = {a: np.full(len(P), np.nan, np.float32) for a in ARMS}; plan = [(t, g, LITTLE[t], np.nonzero(((P.type == t) & (P.group == g)).to_numpy())[0]) for t in PRIM for g in range(NG)]; S, F = G["D"], P
    else:
        cred = {a: np.full(len(TT), np.nan, np.float32) for a in ARMS}; plan = [("TRUTH", g, PRIM, np.nonzero((TT.group == g).to_numpy())[0]) for g in range(NG)]; S, F = G["TR"], TT
    for t, g, lt, te in plan:
        if not len(te):
            continue
        sets = arms_for(rng, g, wt, lt); loci = F.locus.to_numpy()[te]; hits = F.hit.to_numpy()[te]
        for a in ARMS:
            src, rows, mode, drop = sets[a]; X, y, w = assemble(rows, src, mode, None, wt); Z = test_matrix(S, loci, mode if mode in ("A", "B") else None); dr = list(G["qi"]) if drop == "Q" else []
            cred[a][te] = top1(S, loci, hits, fit_score(kind, X, y, w, Z, seed, dr))
    return r, cred


def main():
    kind, pas = sys.argv[1], sys.argv[2]; load(pas); n = NSEED + NB
    with mp.get_context("fork").Pool(NP, maxtasksperchild=4) as p:
        res = dict(p.imap_unordered(job, [(kind, r) for r in range(n)]))
    C = {a: np.vstack([res[r][a] for r in range(n)]) for a in ARMS}; sfx = f"{pas}_{kind}{'_random' if RND else ''}"; np.savez_compressed(OUT / f"{sfx}.npz", **C); summarise(C, sfx, pas)


def wts(r):
    return np.ones(G["nwin"]) if r < NSEED else np.random.default_rng([14599, r]).multinomial(G["nwin"], np.full(G["nwin"], 1 / G["nwin"])).astype(float)


CONTRASTS = [("QTL cost (LITTLE minus QTL)", [("LITTLE", 1), ("QTL", -1)]),
             *[(f"k={k}: {nm}", terms) for k in (3, 1) for nm, terms in (("cost of the unmasked mixture (LITTLE minus MIX)", [("LITTLE", 1), (f"MIX{k}", -1)]), ("masking gain (R1 minus MIX)", [(f"R1_{k}", 1), (f"MIX{k}", -1)]),
                                                                       ("(i) D1 = masking gain minus half the cost", [(f"R1_{k}", 1), (f"MIX{k}", -.5), ("LITTLE", -.5)]), ("(ii) LITTLE minus R1", [("LITTLE", 1), (f"R1_{k}", -1)]), ("(iii) R1 minus NOQ", [(f"R1_{k}", 1), (f"NOQ_{k}", -1)]),
                                                                       ("all families: masking gain", [(f"R1all_{k}", 1), (f"MIX{k}", -1)]), ("all families: (i) D1", [(f"R1all_{k}", 1), (f"MIX{k}", -.5), ("LITTLE", -.5)]), ("all families: (ii) LITTLE minus R1all", [("LITTLE", 1), (f"R1all_{k}", -1)]), ("all families: (iii) R1all minus NOQ", [(f"R1all_{k}", 1), (f"NOQ_{k}", -1)]),
                                                                       ("NOQ minus MIX", [(f"NOQ_{k}", 1), (f"MIX{k}", -1)]))],
             ("R2a: cross-source gain (GTEx labels, other-source features)", [("R2a", 1), ("R2a_base", -1)]), ("R2a: LITTLE minus R2a", [("LITTLE", 1), ("R2a", -1)]), ("R2a_base: LITTLE minus R2a_base", [("LITTLE", 1), ("R2a_base", -1)]),
             ("R2b: cross-source gain (other-source labels, GTEx features)", [("R2b", 1), ("R2b_base", -1)]), ("R2b: LITTLE minus R2b", [("LITTLE", 1), ("R2b", -1)]), ("R2b_base: LITTLE minus R2b_base", [("LITTLE", 1), ("R2b_base", -1)])]


def criteria(name, lo, hi):
    if "(i)" in name:
        return "met" if lo > 0 else "not met" if hi < 0 else "undecided"
    if "(ii)" in name:
        return "met" if hi < 1 else "not met" if lo > 1 else "undecided"
    if "(iii)" in name:
        return "met" if lo > -1 else "not met" if hi < -1 else "undecided"
    return "positive" if lo > 0 else "negative" if hi < 0 else "undecided"


def summarise(C, sfx, pas):
    F = G["P"] if pas == "main" else G["TT"]; out = {"pass": pas, "sets": {}}
    sets = ([("ALL LOCI", F.type.isin(PRIM).to_numpy()), ("NONCODING units (coding share < 0.5)", (F.type.isin(PRIM) & (F.coding < .5)).to_numpy())] + [(t, (F.type == t).to_numpy()) for t in PRIM]) if pas == "main" else [("ALL TRUTH", np.ones(len(F), bool)), ("v136", (F.set == "v136").to_numpy()), ("v138", (F.set == "v138").to_numpy())]
    key = ["type", "gene"] if pas == "main" else ["gene"]
    for s, k in sets:
        q = F[k]; gi = q.groupby(key, sort=True).ngroup().to_numpy(); uw = pd.Series(q.wi.to_numpy()).groupby(gi).first().to_numpy(); acc = {}
        for a in ARMS:
            v = pd.DataFrame(C[a][:, k].T).groupby(gi).mean().to_numpy().T; acc[a] = np.array([100 * np.nansum(wts(r)[uw] * v[r]) / np.sum(wts(r)[uw] * ~np.isnan(v[r])) for r in range(len(v))])
        o = out["sets"][s] = {"genes": int(gi.max() + 1), "accuracy": {a: float(v[:NSEED].mean()) for a, v in acc.items()}, "seed_sd": {a: float(v[:NSEED].std()) for a, v in acc.items()}, "contrasts": {}}
        for nm, terms in CONTRASTS:
            d = sum(c * acc[a] for a, c in terms); lo, hi = np.percentile(d[NSEED:], [2.5, 97.5]); o["contrasts"][nm] = {"est": float(d[:NSEED].mean()), "ci95": [float(lo), float(hi)], "word": criteria(nm, lo, hi)}
        for k_ in (3, 1):
            for v_ in ("", "all families: "):
                ws = [o["contrasts"][f"k={k_}: {v_}{x}"]["word"] for x in (("(i) D1 = masking gain minus half the cost", "(ii) LITTLE minus R1", "(iii) R1 minus NOQ") if not v_ else ("(i) D1", "(ii) LITTLE minus R1all", "(iii) R1all minus NOQ"))]
                o[f"k={k_}: {v_}SUCCESS"] = "success" if all(w == "met" for w in ws) else "failure" if any(w == "not met" for w in ws) else "undecided"
    json.dump(out, open(OUT / f"{sfx}.json", "w"), indent=1); print(json.dumps({s: {"acc": {a: round(x, 1) for a, x in o["accuracy"].items()}, **{k: v for k, v in o.items() if "SUCCESS" in k}} for s, o in out["sets"].items()}, indent=1))


if __name__ == "__main__":
    main()
