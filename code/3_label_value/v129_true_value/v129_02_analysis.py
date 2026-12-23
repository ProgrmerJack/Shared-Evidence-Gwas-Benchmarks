"""v129_02 — Amendment 36: what are L2G's QTL features worth on labels that use no QTL statistics?
Gain = top-1 accuracy of L2G 25.12 with the features minus without them (paired seeds; every locus answered; tied picks share the credit), each labelled gene counting once.
ALL = the 12 QTL features; ES = eQTL + sQTL features with no pQTL features in either model. Intervals: gene clusters and seeds resampled together.
Coincidental labels: for every label row a wrong label is drawn (a candidate of the locus that belongs to another trait's gene set of the same type and not to its own); its gain is the placebo. With the
coincidental share c (from v129_00), corrected gain = (gain - c * placebo) / (1 - c). The word is given only if the plain and the corrected interval lead to the same one.
Modes: --selftest; --counts-only (reads no label against a pick: cluster counts, share of loci whose pick changes, forecast); default. Writes results/v129_true_value/{counts,analysis}.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v129_true_value/ (F45); amendments named in its code: Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): v112, v124_crispr_labels, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/ot_25_12/l2g_feature_matrix.
  Run: .venv/bin/python code/3_label_value/v129_true_value/v129_02_analysis.py  (log logs/v129/v129_02.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/24_v129/v129_02_analysis.py
End of reproduction notes.
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v129_true_value"; sys.path[:0] = [str(REPO / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "3_label_value/v125_qtl_new_labels")]
import v102_lib as V  # noqa: E402

NB, SEED, MARGIN, H4 = 4000, 20261236, 2.0, 0.8
TYPES = ["burden", "metabolite", "mendelian", "crispri"]
CON = {"ALL": ("FULL", "no_Q"), "ES": ("no_P", "no_Q"), "P": ("FULL", "no_P"), "E": ("FULL", "no_E"), "S": ("FULL", "no_S")}
TAU, PICS = 1 / 3, False   # overwritten by design.json (fixed from counts, before the outcome)
if (OUT / "design.json").exists():
    _d = json.load(open(OUT / "design.json")); TAU, PICS = _d["tau"], _d["pics"]


def word(ci):
    if ci[0] >= MARGIN:
        return "adds at least 2"
    if ci[0] > 0 and ci[1] < MARGIN:
        return "adds, less than 2"
    if ci[0] <= 0 and ci[1] < MARGIN:
        return "no material gain"
    return "undecided"


def load():
    P = pd.read_parquet(OUT / "panel.parquet"); z = np.load(OUT / "scores.npz"); sc, code = z["scores"], z["code"]; sl, gene, an = z["sl"], z["gene"], list(z["arms"])
    if not (np.diff(code) >= 0).all():
        raise RuntimeError("rows are not sorted by credible set")
    start = np.r_[np.nonzero(np.diff(code, prepend=-1))[0], len(code)]; mx = np.maximum.reduceat(sc, start[:-1], axis=2); hit = sc == np.repeat(mx, np.diff(start), axis=2)
    P["i"] = P.id.map({s: i for i, s in enumerate(sl)}); return P, hit, start, gene, an, z["h4"]


def panel(P, tau, pics, types=TYPES):
    """Rows of the design: trait-level precision filter, conflicts between types removed; one row per credible set x trait x type."""
    ok = (P.type == "crispri") | (P.trait_chance / P.trait_labels <= tau); Q = P[ok & P.type.isin(types) & (P.susie | pics)].copy(); n = Q.groupby(["id", "trait"]).gene.transform("nunique"); return Q[n == 1].reset_index(drop=True), int((n > 1).sum())


def change(Q, hit, start, an, con):
    a, b = (an.index(x) for x in CON[con]); c = {}
    for i in Q.i.unique():
        c[i] = float((hit[a, :, start[i]:start[i + 1]] != hit[b, :, start[i]:start[i + 1]]).any(1).mean())
    return Q.i.map(c).to_numpy()


def credit(i, g, hit, start, gene):
    """rows x arms x seeds"""
    Y = np.zeros((len(i), hit.shape[0], hit.shape[1]))
    for r, (k, x) in enumerate(zip(i, g)):
        j = np.nonzero(gene[start[k]:start[k + 1]] == x)[0]
        if len(j):
            h = hit[:, :, start[k]:start[k + 1]]; Y[r] = h[:, :, j[0]] / h.sum(2)
    return Y


def clusters(Q, hit, start, gene):
    """Rows linked by the labelled gene or by a gene that a model picks in most seeds."""
    m = {i: gene[start[i]:start[i + 1]][(hit[:, :, start[i]:start[i + 1]].mean(1) > 0.5).any(0)].tolist() for i in Q.i.unique()}; return np.unique(V.gene_clusters([sorted({g, *m[i]}) for i, g in zip(Q.i, Q.gene)]), return_inverse=True)[1]


def once(Q):
    """Weight of a row so that every labelled gene counts once."""
    return 1 / Q.gene.map(Q.gene.value_counts()).to_numpy()


def boot(D, cl, W, nb=NB, seed=SEED):
    """D rows x contrasts x seeds; W rows x groups (weights). Joint bootstrap of clusters and seeds. Returns estimate (groups x contrasts) and replicates, in points."""
    C, K, G = cl.max() + 1, D.shape[2], W.shape[1]; S = np.zeros((C, G, D.shape[1], K)); N = np.zeros((C, G)); np.add.at(N, cl, W)
    for g in range(G):
        np.add.at(S[:, g], cl, D * W[:, g][:, None, None])
    rng = np.random.default_rng(seed); R = np.empty((nb, G, D.shape[1])); f = lambda m, s: np.einsum("c,cgk->gk", m, S @ s) / (m @ N)[:, None]  # noqa: E731
    for b in range(nb):
        with np.errstate(invalid="ignore", divide="ignore"):
            R[b] = f(np.bincount(rng.integers(0, C, C), minlength=C).astype(float), np.bincount(rng.integers(0, K, K), minlength=K) / K)
    return 100 * f(np.ones(C), np.full(K, 1 / K)), 100 * R


def ci(r):
    return np.nanpercentile(r, [2.5, 97.5]).round(2).tolist()


def share_chance(Q, w):
    """Weighted share of coincidental labels; CRISPRi has no such estimate and counts as 0."""
    c = np.where(Q.type == "crispri", 0.0, np.minimum(Q.trait_chance / Q.trait_labels, 1)); return float((w * c).sum() / w.sum())


def hetero(e, R):
    """Wald test that the four types have one common gain; covariance from the joint bootstrap."""
    from scipy.stats import chi2
    d = e[:-1] - e[-1]; r = R[:, :-1] - R[:, -1:]; W = float(d @ np.linalg.solve(np.cov(r.T), d)); return {"chi2": round(W, 2), "df": len(d), "p": round(float(chi2.sf(W, len(d))), 4)}


def counts():
    P, hit, start, gene, an, _ = load(); out = {}; chg = {c: change(P, hit, start, an, c) for c in ("ALL", "ES")}; P["ch"], P["chES"] = chg["ALL"], chg["ES"]
    old = earlier()
    for pics in (False, True):
        for tau in (0.15, 0.25, 1 / 3, 0.5, 9.0):
            Q, conf = panel(P, tau, pics); cl = clusters(Q, hit, start, gene); w = once(Q); e = {"conflict_rows_removed": conf}
            for nm, m in [("pooled", np.ones(len(Q), bool))] + [(t, (Q.type == t).to_numpy()) for t in TYPES] + [("pooled, gene in no earlier panel", ~Q.gene.isin(old).to_numpy())]:
                q = Q[m]; v = once(q); c = share_chance(q, v); u = {}
                for con, col in (("ALL", "ch"), ("ES", "chES")):
                    t = np.bincount(cl[m], v * q[col].to_numpy()); n = v.sum(); hw = 196 * float(np.sqrt((t ** 2).sum() * .6)) / n; u[con] = {"pick_changes_pct": round(100 * float((v * q[col]).sum() / n), 1), "half_width": round(hw, 2), "half_width_corrected": round(hw / (1 - c), 2)}
                e[nm] = {"rows": int(m.sum()), "genes": int(q.gene.nunique()), "clusters": int(len(np.unique(cl[m]))), "largest_cluster_genes": int(q.groupby(cl[m]).gene.nunique().max()) if len(q) else 0, "chance_share": round(c, 3), **u}
            out[f"tau={tau:.2f}, {'with' if pics else 'without'} top hits"] = e
    json.dump(out, open(OUT / "counts.json", "w"), indent=1)
    for k, e in out.items():
        print(k, "conflicts", e["conflict_rows_removed"]); [print("   ", n, x) for n, x in e.items() if isinstance(x, dict)]
    return 0


def earlier():
    """Genes labelled in any panel on which a QTL contrast has been seen."""
    g = set(pd.read_parquet(REPO / "results/v125_qtl_new_labels/panel.parquet", columns=["gene"]).gene) | set(pd.read_parquet(REPO / "results/v124_crispr_labels/labels.parquet", columns=["gene"]).gene); K = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["call_burden", "call_crispri", "call_crispri_ho"])
    for c in K.columns:
        g |= {x[0] for x in K[c] if len(x) == 1}
    return g


def placebo(Q, P, rng):
    """One wrong label per row: a candidate of the locus in the gene set of another trait of the same type (any labelled gene of that type elsewhere), never a gene that any type names here or the trait's own gene set labels."""
    pool = P.groupby("type").gene.agg(set).to_dict(); here = P.groupby("id").gene.agg(set).to_dict(); own = P.groupby(["type", "trait"]).gene.agg(set).to_dict(); g = []
    for i, t, tr, c in zip(Q.id, Q.type, Q.trait, Q.cand):
        x = sorted((set(c) & pool[t]) - here[i] - own[(t, tr)]); g.append(x[rng.integers(len(x))] if x else None)
    return np.array(g, dtype=object)


def protein():
    """The v125 protein loci (not part of any decision): picks of the same models and seeds, and the labelled gene's eQTL/sQTL colocalisation."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import v125_02_analysis as A
    P, hit, start, gene, an, _ = A.load(); P = P[P["set"] == "protein"].reset_index(drop=True); Y = A.credit(P, hit, start, gene, an); wrong = np.array([g not in gene[start[i]:start[i + 1]][np.atleast_1d(modal(hit[an.index("no_Q"), :, start[i]:start[i + 1]]))].tolist() for i, g in zip(P.i, P.gene)]); f = []
    fm = sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_feature_matrix/*.parquet")))
    for x in fm:
        f.append(pq.read_table(x, columns=["studyLocusId", "geneId", "eQtlColocH4Maximum", "sQtlColocH4Maximum"], filters=pc.field("studyLocusId").isin(pa.array(P.studyLocusId))).to_pandas())
    f = pd.concat(f); h = dict(zip(zip(f.studyLocusId, f.geneId), f[["eQtlColocH4Maximum", "sQtlColocH4Maximum"]].max(axis=1) >= H4)); return P, Y, wrong, np.array([bool(h.get(k, False)) for k in zip(P.studyLocusId, P.gene)])


def modal(h):
    """Index of the gene picked in most seeds (h: seeds x genes)."""
    return int(np.argmax(h.mean(0)))


def selftest():
    rng = np.random.default_rng(3); ok = True
    for nm, up, down, n, want in (("no effect, precise", .01, .01, 900, "no material gain"), ("gain 4", .05, .01, 1500, "adds at least 2"), ("gain 1", .012, .002, 1500, "adds, less than 2"), ("no effect, imprecise", .1, .1, 300, "undecided"), ("harm", .0, .03, 900, "no material gain")):
        u = rng.random(n); d = np.where(u < up, 1.0, np.where(u > 1 - down, -1.0, 0)); e, r = boot(np.repeat(d[:, None, None], 20, 2), np.arange(n), np.ones((n, 1)), 1000); w = word(ci(r[:, 0, 0])); ok &= w == want; print(nm, e.round(2).tolist(), ci(r[:, 0, 0]), "->", w, "" if w == want else f"EXPECTED {want}")
    for nm, g, want in (("same gain in four types", (.01,) * 4, False), ("one type differs", (.0, .0, .0, .09), True)):
        n = 400; D = np.concatenate([np.where(rng.random(n) < x + .01, 1.0, 0) - np.where(rng.random(n) < .01, 1.0, 0) for x in g]); W = np.eye(4)[np.repeat(np.arange(4), n)]; e, r = boot(np.repeat(D[:, None, None], 20, 2), np.arange(4 * n), W, 1000); h = hetero(e[:, 0], r[:, :, 0]); ok &= (h["p"] < .05) == want; print(nm, h)
    print("selftest passed" if ok else "selftest FAILED"); return 0 if ok else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    if "--counts-only" in sys.argv:
        return counts()
    P, hit, start, gene, an, h4 = load(); dry = "--dry" in sys.argv
    if dry:  # random candidate as label: tests the code, shows nothing about the question
        g0 = np.random.default_rng(1); P["gene"] = [c[g0.integers(len(c))] for c in P.cand]
    Q, _ = panel(P, TAU, PICS); Y = credit(Q.i, Q.gene, hit, start, gene); names = list(CON); dif = lambda Z: np.stack([Z[:, an.index(a)] - Z[:, an.index(b)] for a, b in CON.values()], 1)  # noqa: E731
    D, cl, w = dif(Y), clusters(Q, hit, start, gene), once(Q); cov = Q.coding.to_numpy() if "coding" in Q else None; old = earlier(); rng = np.random.default_rng(77); pl = [placebo(Q, P, rng) for _ in range(10)]; DP = np.zeros_like(D); cp = np.zeros(len(Q))
    for g in pl:
        m = np.array([x is not None for x in g]); DP[m] += dif(credit(Q.i[m], g[m], hit, start, gene)); cp += m
    has = cp > 0; DP[has] /= cp[has][:, None, None]; es = np.zeros(len(Q), bool)
    for r, (i, g) in enumerate(zip(Q.i, Q.gene)):
        j = np.nonzero(gene[start[i]:start[i + 1]] == g)[0]; es[r] = len(j) > 0 and h4[start[i] + j[0], :2].max() >= H4
    wrong = np.array([gene[start[i] + modal(hit[an.index("no_Q"), :, start[i]:start[i + 1]])] != g for i, g in zip(Q.i, Q.gene)]); body = np.array([g in set(b) for g, b in zip(Q.gene, Q.pick_body)])
    out = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "tau": TAU, "pics": PICS, "n_boot": NB, "seed": SEED, "margin": MARGIN, "sets": {}}; tm = {t: (Q.type == t).to_numpy() for t in TYPES}; every = np.ones(len(Q), bool); cs = np.where(Q.type == "crispri", 0.0, np.minimum(Q.trait_chance / Q.trait_labels, 1))
    S = {"pooled": every, **tm}; V_ = {"all": every, "gene in no earlier panel": ~Q.gene.isin(old).to_numpy(), "coding variant in the set": Q.coding.to_numpy(bool), "no coding variant": ~Q.coding.to_numpy(bool), "nearest gene body is the label": body, "nearest gene body is not the label": ~body, "labelled gene has eQTL/sQTL": es, "labelled gene has none": ~es, "fine-mapped only": Q.susie.to_numpy(bool)}
    groups = [(s, v, m & x) for s, m in S.items() for v, x in V_.items()]; W = np.column_stack([np.where(m, 1 / np.maximum(Q.gene.where(m).map(Q.gene[m].value_counts()).fillna(1).to_numpy(), 1), 0) for _, _, m in groups] + [np.where(m, 1.0, 0) for m in S.values()]); e, R = boot(np.concatenate([D, DP], 1), cl, W); nc = len(names)
    for g, (s, v, m) in enumerate(groups):
        x = {"rows": int(m.sum()), "genes": int(Q.gene[m].nunique()), "clusters": int(len(np.unique(cl[m]))), "chance_share": round(float((W[:, g] * cs).sum() / max(W[:, g].sum(), 1e-9)), 3)}
        for k, c in enumerate(names):
            c_ = x["chance_share"]; pe, pr = e[g, nc + k], R[:, g, nc + k]; co = (e[g, k] - c_ * pe) / (1 - c_); cr = (R[:, g, k] - c_ * pr) / (1 - c_); a, b = word(ci(R[:, g, k])), word(ci(cr)); x[c] = {"est": round(float(e[g, k]), 2), "ci95": ci(R[:, g, k]), "placebo": [round(float(pe), 2), ci(pr)], "corrected": round(float(co), 2), "corrected_ci95": ci(cr), **({"word": a if a == b else "undecided", "word_plain": a, "word_corrected": b} if x["clusters"] >= 30 else {})}
        out["sets"].setdefault(s, {})[v] = x
    for j, s in enumerate(S):
        g = len(groups) + j; out["sets"][s]["rows counted once"] = {c: {"est": round(float(e[g, k]), 2), "ci95": ci(R[:, g, k])} for k, c in enumerate(names)}
    ix = [next(g for g, (s, v, _) in enumerate(groups) if s == t and v == "all") for t in TYPES]; out["heterogeneity"] = {}
    for c in ("ALL", "ES"):
        k = names.index(c); out["heterogeneity"][c] = {**hetero(e[ix, k], R[:, ix, k]), "pairs": {f"{TYPES[a]} - {TYPES[b]}": {"est": round(float(e[ix[a], k] - e[ix[b], k]), 2), "ci95": ci(R[:, ix[a], k] - R[:, ix[b], k])} for a in range(4) for b in range(a + 1, 4)}}
    # the property fixed in advance: availability of an eQTL/sQTL colocalisation for the labelled gene. Types standardised to the pooled share.
    gi = {(s, v): g for g, (s, v, _) in enumerate(groups)}; sh = float((w * es).sum() / w.sum()); k = names.index("ES"); z = lambda t, A: sh * A[..., gi[(t, "labelled gene has eQTL/sQTL")], k] + (1 - sh) * A[..., gi[(t, "labelled gene has none")], k]  # noqa: E731
    out["standardised_to_QTL_availability"] = {"pooled_share": round(sh, 3), "types": {t: {"est": round(float(z(t, e)), 2), "ci95": ci(z(t, R))} for t in TYPES}, **hetero(np.array([z(t, e) for t in TYPES]), np.stack([z(t, R) for t in TYPES], 1))}
    # mechanism: when the model without QTL features is wrong, how often does the labelled gene have an eQTL/sQTL colocalisation?
    PR, YP, pw, pes = protein(); allr = {"pooled": every, **tm}; Wm = np.column_stack([np.where(m & wrong, w, 0) for m in allr.values()]); Wt = np.column_stack([np.where(m, w, 0) for m in allr.values()]); one = lambda a: np.repeat(np.asarray(a, float)[:, None, None], 2, 2)  # noqa: E731
    e1, R1 = boot(one(es), cl, Wm); e2, R2 = boot(one(wrong & es), cl, Wt); pc_ = np.unique(PR.gene, return_inverse=True)[1]; e3, R3 = boot(one(pes), pc_, pw[:, None].astype(float), seed=SEED + 1); e4, R4 = boot(one(pw & pes), pc_, np.ones((len(PR), 1)), seed=SEED + 1); mech = {}
    for j, s in enumerate(allr):
        mech[s] = {"wrong_rows": int((allr[s] & wrong).sum()), "label_has_QTL_when_wrong": round(float(e1[j, 0]), 1), "ci95": ci(R1[:, j, 0]), "correctable_loci": round(float(e2[j, 0]), 1), "correctable_ci95": ci(R2[:, j, 0]), "protein_minus_this": {"est": round(float(e3[0, 0] - e1[j, 0]), 1), "ci95": ci(R3[:, 0, 0] - R1[:, j, 0])}}
    mech["protein (v125)"] = {"wrong_rows": int(pw.sum()), "label_has_QTL_when_wrong": round(float(e3[0, 0]), 1), "ci95": ci(R3[:, 0, 0]), "correctable_loci": round(float(e4[0, 0]), 1), "correctable_ci95": ci(R4[:, 0, 0])}; out["mechanism"] = mech
    dp = np.stack([YP["FULL"] - YP["no_Q"], YP["no_P"] - YP["no_Q"]], 1); e5, R5 = boot(dp, pc_, np.ones((len(PR), 1)), seed=SEED + 2); ps = out["sets"]["pooled"]["all"]; gp = gi[("pooled", "all")]
    out["protein_reference"] = {c: {"est": round(float(e5[0, j]), 2), "ci95": ci(R5[:, 0, j]), "minus_pooled_clean": {"est": round(float(e5[0, j] - e[gp, names.index(c)]), 2), "ci95": ci(R5[:, 0, j] - R[:, gp, names.index(c)])}} for j, c in enumerate(("ALL", "ES"))}
    out["other_designs"] = {}
    for pics in (False, True):
        for tau in (0.15, 0.25, 1 / 3, 0.5, 9.0):
            q, _ = panel(P, tau, pics); d, v = dif(credit(q.i, q.gene, hit, start, gene))[:, :2], once(q); a, b = boot(d, clusters(q, hit, start, gene), v[:, None], 2000); c_ = share_chance(q, v); out["other_designs"][f"tau={tau:.2f}, {'with' if pics else 'without'} top hits"] = {"rows": len(q), "genes": int(q.gene.nunique()), "chance_share": round(c_, 3), **{c: {"est": round(float(a[0, k]), 2), "ci95": ci(b[:, 0, k]), "scaled_for_chance": round(float(a[0, k] / (1 - c_)), 2), "scaled_ci95": (np.array(ci(b[:, 0, k])) / (1 - c_)).round(2).tolist()} for k, c in enumerate(("ALL", "ES"))}}
    if dry:
        print("dry run complete", list(out), len(json.dumps(out))); return 0
    out["accuracy_pooled"] = {a: round(100 * float((w[:, None] * Y[:, j]).sum(0).mean() / w.sum()), 2) for j, a in enumerate(an)}; out["accuracy_body"] = round(100 * float((w * body).sum() / w.sum()), 2); json.dump(out, open(OUT / "analysis.json", "w"), indent=1)
    print(json.dumps({"primary": ps, "heterogeneity": out["heterogeneity"], "mechanism": mech, "protein": out["protein_reference"], **{t: {c: (out["sets"][t]["all"][c]["est"], out["sets"][t]["all"][c]["ci95"], out["sets"][t]["all"][c].get("word")) for c in ("ALL", "ES")} for t in TYPES}}, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
