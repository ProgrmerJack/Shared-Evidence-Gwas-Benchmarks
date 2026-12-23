"""v130_01 — Amendment 37: cited results recomputed with coincidental labels filtered out or corrected for. Each result keeps its own estimator, clusters and seed; the old value must be reproduced first.
Variants: old; filter_central (traits whose clump-aware share is at most 25%); filter_strict (closed-form share at most 25%); corrected_central and corrected_upper (all rows, coincidental share c removed).
Correction: a coincidental label is equally likely to be any of the n candidates, so a method with an answer earns 1/n on it, and the difference of two methods that both answer earns 0.
Sum of w (y - c * expected credit) / sum of w (1 - c). Label types without a share (CRISPRi; labels built from the locus' own signal: coding_own, pQTL, eQTL, sQTL) keep c = 0.
Modes: --selftest; --gate (old values only); default (--f10 adds the nearest-gene rate, slow). Writes results/v130_coincidence_audit/{recompute.json,f10.json}. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v125_qtl_new_labels/ (F38, F39, F43); amendments named in its code: Amendment 32, Amendment 37.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v114_l2g_matrix, v117_swap, v120_ot2026, v122_second_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v130_coincidence_audit/v130_01_recompute.py --gate  (logged runtime 4 min, logs/v130/v130_01_gate.log)
  Run: .venv/bin/python code/3_label_value/v130_coincidence_audit/v130_01_recompute.py  (logged runtime 5 min, logs/v130/v130_01.log)
  Run: .venv/bin/python code/3_label_value/v130_coincidence_audit/v130_01_recompute.py --f10  (logged runtime 82 s, logs/v130/v130_01_f10.log)
  Run: .venv/bin/python code/3_label_value/v130_coincidence_audit/v130_01_recompute.py --f10 --converged  (logged runtime 2 min, logs/v130/v130_01_f10c.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/25_v130/v130_01_recompute.py
End of reproduction notes.
"""
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v130_coincidence_audit"; sys.path[:0] = [str(REPO / "code" / d) for d in ("2_evidence_sharing/v122_second_method", "5_published_claims/v120_ot2026", "1_core/v112_independent_labels", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v105_v117_frozen_label_tests", "1_core/v100_v104_corrected_pipeline")]
os.environ.setdefault("V114_DRY_OUT", ".")
import v102_lib as V  # noqa: E402

TAU, VAR = 0.25, ("old", "filter_central", "filter_strict", "corrected_central", "corrected_upper"); OLD = lambda f: json.load(open(REPO / "results" / f))  # noqa: E731
_s = pd.read_parquet(OUT / "share.parquet"); SH = {(p, t, e): (c, u) for p, t, e, c, u in zip(_s.panel, _s.type, _s.efo, _s.share_clump, _s.share)}


def shares(panel, typ, efo):
    """Two arrays: central and upper share; NaN where the type has none."""
    x = np.array([SH.get((panel, t, e), (np.nan, np.nan)) for t, e in zip(typ, efo)], float).reshape(-1, 2); return x[:, 0], x[:, 1]


def variant(v, ce, up):
    """keep mask and c per row."""
    n = len(ce); z = np.zeros(n)
    if v == "filter_central":
        return ~(ce > TAU), z
    if v == "filter_strict":
        return ~(up > TAU), z
    return np.ones(n, bool), z if v == "old" else np.nan_to_num(ce if v == "corrected_central" else up)


def pct(r):
    return [round(float(np.percentile(r, q)), 2) for q in (2.5, 97.5)]


def ratio(Y, E, c, genes, nb, seed, cl=None):
    """Y rows x contrasts; E expected value on a coincidental label (same shape or 0). Cluster bootstrap with the project's generator. Points."""
    Y = np.asarray(Y, float); N = Y - c[:, None] * E; D = 1 - c; cl = V.gene_clusters(genes) if cl is None else cl; e = 100 * N.sum(0) / D.sum(); R = np.array([100 * (m[:, None] * N).sum(0) / (m * D).sum() for m in V.boot_multiplicities(cl, nb, seed)]); return e, R, int(len(np.unique(cl)))


def out(e, R, k):
    return {"est": round(float(e[k]), 2), "ci95": pct(R[:, k]), "exact": [float(np.percentile(R[:, k], q)) for q in (2.5, 97.5)]}


def v107_rows():
    """Rows of the matched panel (v107 primary, UKB) with locus index; same order as v107_01.rows_for."""
    import v107_01_matched as M
    L = M.build("UKB", M.RATERS); con = M.contam_set(); rec = []
    for s in V.SOURCES:
        if s in ("clingen", "chembl"):
            continue
        called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]; ys = {k: V.correctness(L[col], called) for k, col in M.RATERS.items()}; ok = np.all(np.column_stack([~np.isnan(y) for y in ys.values()]), axis=1) & np.array([c not in con if c is not None else False for c in called])
        for i in np.nonzero(ok)[0]:
            rec.append({"i": i, "source": s, **{k: ys[k][i] for k in M.RATERS}, "genes": sorted({called[i]} | set().union(*[set(L[c].iat[i]) for c in M.RATERS.values()]))})
    R = pd.DataFrame(rec); R["efo"] = L.efo.to_numpy()[R.i]; R["n"] = L.n_candidates.to_numpy()[R.i]; return L, R, con, M


def f6_f7(res):
    L, R, con, M = v107_rows(); Y = R[list(M.RATERS)].to_numpy(float); k = list(M.RATERS); C = np.column_stack([Y[:, k.index(a)] - Y[:, k.index(b)] for a, b in M.CONTRASTS]); nm = [f"{a}-{b}" for a, b in M.CONTRASTS]; ce, up = shares("v102_UKB", R.source, R.efo)
    for v in VAR:
        m, c = variant(v, ce, up); e, B, n = ratio(C[m], 0.0, c[m], R.genes[m].tolist(), M.N_BOOT, M.SEED); d = {x: out(e, B, j) for j, x in enumerate(nm)}; p = {x: {"ci95_pp": d[x]["ci95"]} for x in d}
        res.setdefault("F7", {})[v] = {"rows": int(m.sum()), "clusters": n, "L2G-body": d["L2G-body"], "cS2G-body": d["cS2G-body"], "L2G-TSS": d["L2G-TSS"], "cS2G-TSS": d["cS2G-TSS"], "word": f"L2G {M.decide(p, 'L2G')}; cS2G {M.decide(p, 'cS2G')}"}
        res.setdefault("F6 matched panel", {})[v] = {"rows": int(m.sum()), "clusters": n, "body-TSS": d["body-TSS"], "word": "gene body better" if d["body-TSS"]["ci95"][0] > 0 else "not shown"}
    return L, con, M


def f2(res, L, M):
    """v108 P0b: loci with a pQTL label and at least one independent label; independent side = mean over its sources."""
    S = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"]; IND = ["coding_ind", "burden", "crispri"]; one = {s: (L[f"call_{s}"].str.len() == 1).to_numpy() for s in S}; pk = np.all(np.column_stack([L[c].str.len().to_numpy() > 0 for c in M.RATERS.values()]), axis=1); cor = {}
    for s in ["pqtl_coloc"] + IND:
        called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]; cor[s] = {m: V.correctness(L[M.RATERS[m]], called) for m in ("L2G", "body")}
    sh = {s: shares("v102_UKB", [s] * len(L), L.efo) for s in IND}; ix = np.nonzero(pk & one["pqtl_coloc"] & np.any([one[s] for s in IND], axis=0))[0]
    for v in VAR:
        N, D, P, G = [], [], [], []; nl = 0
        for i in ix:
            a = []
            for s in IND:
                if one[s][i]:
                    m, c = variant(v, sh[s][0][i:i + 1], sh[s][1][i:i + 1])
                    if m[0]:
                        a.append((cor[s]["L2G"][i] - cor[s]["body"][i], c[0], L[f"call_{s}"].iat[i][0]))
            if a:
                N.append(np.mean([x[0] for x in a])); D.append(1 - np.mean([x[1] for x in a])); P.append(cor["pqtl_coloc"]["L2G"][i] - cor["pqtl_coloc"]["body"][i]); nl += len(a)
                G.append(sorted({L["call_pqtl_coloc"].iat[i][0], *[x[2] for x in a]} | set().union(*[set(L[c].iat[i]) for c in M.RATERS.values()])))
        N, D, P = map(np.asarray, (N, D, P)); cl = V.gene_clusters(G); f = lambda w: (100 * (w * P).sum() / w.sum(), 100 * (w * N).sum() / (w * D).sum())  # noqa: E731
        e = f(np.ones(len(P))); B = np.array([f(w) for w in V.boot_multiplicities(cl, 2000, 20261222)]); d = B[:, 0] - B[:, 1]; q = pct(d)
        res.setdefault("F2", {})[v] = {"rows": len(P), "independent_labels": nl, "clusters": int(len(np.unique(cl))), "lead vs pQTL label": {"est": round(e[0], 2), "ci95": pct(B[:, 0])}, "lead vs independent label": {"est": round(e[1], 2), "ci95": pct(B[:, 1])}, "difference": {"est": round(e[0] - e[1], 2), "ci95": q}, "word": "advantage depends on the label source" if q[0] > 0 or q[1] < 0 else "difference not shown"}


def f3(res, L):
    import v108_01_retrain as T
    P = pd.read_parquet(REPO / "results/v108_l2g_retrain/panel_UKB.parquet"); P["efo"] = L.efo.to_numpy()[P.i]; cols = ["TSS", "body", "L2G", "cS2G", "FULL", "NOPQTL", "NOQTLCOLOC"]; Q = P[P.source.isin(T.INDEP)].reset_index(drop=True); g = [sorted({c} | set().union(*[set(t) for t in tl])) for c, tl in zip(Q.called, zip(*[Q[f"pick_{k}"] for k in cols]))]
    Y = np.column_stack([Q.FULL - Q.body, Q.NOPQTL - Q.body, Q.FULL - Q.NOPQTL]); ce, up = shares("v102_UKB", Q.source, Q.efo); st = OLD("v108_l2g_retrain/retrain.json")["UKB"]["primary_seed777"]; g = np.array(g, dtype=object)
    for v in VAR:
        m, c = variant(v, ce, up); e, B, n = ratio(Y[m], 0.0, c[m], g[m].tolist(), T.N_BOOT, T.BOOT_SEED); d = [out(e, B, j) for j in range(3)]; a = {"pqtl_coloc": st["pqtl_coloc"], "INDEP": {"FULL-NOPQTL": {"diff_pp": d[2]["est"], "ci95_pp": d[2]["ci95"], "ci95_exact": d[2]["exact"]}}}
        res.setdefault("F3", {})[v] = {"rows": int(m.sum()), "clusters": n, "lead, full model": d[0], "lead, no pQTL features": d[1], "loss": d[2], "word": T.decide(a)["verdict"]}


def f5(res):
    import v112_03_analysis as A
    K = pd.read_parquet(A.OUT / "loci.parquet"); K = K[K.labelled].reset_index(drop=True)
    for c in list(A.R.values()) + [c for c in K if c.startswith("call_")]:
        K[c] = K[c].map(list)
    ex = A.contam_set() | A.gold()[0]
    for nm, src in (("F5", ["burden", "crispri"]), ("F5 independent coding labels", ["coding_ind"])):
        x = A.rows(K, src, ex); Y = {k: np.array([(1 / len(p)) if g in p else 0.0 for g, p in zip(x.gene, x[c])]) for k, c in A.R.items()}; C = np.column_stack([Y["L2G"] - Y["body"], Y["cS2G"] - Y["body"], Y["body"] - Y["TSS"]]); ce, up = shares("v112", x.source, x.efo)
        for v in VAR:
            m, c = variant(v, ce, up); e, B, n = ratio(C[m], 0.0, c[m], x.genes[m].tolist(), A.NB, A.SEED); d = [out(e, B, j) for j in range(3)]; res.setdefault(nm, {})[v] = {"rows": int(m.sum()), "clusters": n, "L2G-body": d[0], "cS2G-body": d[1], "word": f"L2G {A.word(d[0]['exact'])}; cS2G {A.word(d[1]['exact'])}"}
            if nm == "F5":
                res.setdefault("F6 independent labels", {})[v] = {"rows": int(m.sum()), "clusters": n, "body-TSS": d[2], "word": "gene body better" if d[2]["ci95"][0] > 0 else "not shown"}


def two_way(D, c, cl, w, nb=4000, seed=99):
    """Rows x seeds; clusters and seeds resampled together."""
    k = np.unique(cl, return_inverse=True)[1]; C, S = k.max() + 1, D.shape[1]; T = np.zeros((C, S)); np.add.at(T, k, 100 * D * w[:, None]); N = np.bincount(k, w * (1 - c), C); g = np.random.default_rng(seed); r = np.empty(nb)
    for b in range(nb):
        q = np.bincount(g.integers(0, C, C), minlength=C).astype(float); s = np.bincount(g.integers(0, S, S), minlength=S) / S; r[b] = q @ T @ s / (q @ N)
    return {"est": round(float(T.sum(0).mean() / N.sum()), 2), "ci95": pct(r)}, C


def f35(res):
    """All 12 QTL features on the v117 reference rows (UKB burden + K562), credit per seed from the second check's refit of the same models; v117's own point estimate is the gate."""
    O = REPO / "results/v125_qtl_new_labels/review"; L = pd.read_parquet(O / "labels.parquet"); z = np.load(O / "credit.npz"); i = np.nonzero(((L.u == "UKB") & L.lab.isin(["burden", "crispri"])).to_numpy())[0]; q = L.iloc[i]; C = lambda a: np.stack([z[f"c|{a}|{s}"][i] for s in range(101, 121)], 1).astype(float)  # noqa: E731
    Y = {"all 12": C("FULL") - C("no_Q"), "eQTL + sQTL": C("no_P") - C("no_Q")}; ce, up = shares("v102_UKB", q.lab, q.efo); wd = lambda a: "adds at least 2" if a[0] >= 2 else "adds, less than 2" if a[0] > 0 and a[1] < 2 else "no material gain" if a[0] <= 0 and a[1] < 2 else "undecided"  # noqa: E731
    for v in VAR:
        m, c = variant(v, ce, up); g = q.gene.to_numpy()[m]; w1 = 1 / pd.Series(g).map(pd.Series(g).value_counts()).to_numpy(); e = {"rows": int(m.sum())}
        for k, d in Y.items():
            e[k], e["clusters"] = two_way(d[m], c[m], g, np.ones(m.sum())); e[f"{k}, each gene once"] = two_way(d[m], c[m], g, w1)[0]
        e["word"] = wd(e["all 12"]["ci95"]); res.setdefault("F35", {})[v] = e


def f36(res):
    import v120_01_analysis as A
    t, conf, P, _ = A.indep("paper"); o = P.u.to_numpy(); D = A.pack(t, conf, o); cl = A.picks_clusters(t, P.gene.to_numpy(), o); n = P.candidates.str.len().to_numpy(float); ce, up = shares("v112", P.source, P.efo); tk = t.set_index("studyLocusId")
    for v in VAR:
        m, c = variant(v, ce, up); E = {a: (D[a][0] - c * D[a][1] / n, D[a][1] * (1 - c)) for a in A.ARMS}; E["S"], E["pos"] = D["S"], D["pos"] * (1 - c); q = A.subset(E, m); k = A.picks_clusters(tk.loc[o[m]].reset_index(), P.gene.to_numpy()[m], o[m]) if not m.all() else cl; r = A.run(q, k, np.ones(m.sum()))
        res.setdefault("F36", {})[v] = {"rows": int(m.sum()), "confident_loci": int(q["S"].sum()), "clusters": int(len(np.unique(k))), **{x: r[y] for x, y in (("gap to TSS", "A_TSS"), ("naming, TSS", "N_TSS"), ("gap to gene body", "A_body"), ("naming, gene body", "N_body"))}, "word": f"TSS: {r['word_TSS']}; gene body: {r['word_body']}"}


def f41(res, L):
    import v122_02_matrix as X
    P = pd.read_parquet(REPO / "results/v122_second_method/rows.parquet"); P = P[(P.u == "UKB") & P.answered & P.source.isin(X.LABELS)].reset_index(drop=True)
    for c in [c for c in P if c.startswith("pick_")]:
        P[c] = P[c].map(list)
    P["efo"], P["n"] = L.efo.to_numpy()[P.i], L.n_candidates.to_numpy()[P.i].astype(float); ce, up = shares("v102_UKB", P.source, P.efo)
    for v in VAR:
        m, c = variant(v, ce, up); p = P[m].reset_index(drop=True); c = c[m]; n = p.source.value_counts(); ls = [x for x in X.LABELS if n.get(x, 0) >= 10]; k = p.source.isin(ls).to_numpy(); p, c = p[k].reset_index(drop=True), c[k]; cell = p.source.map({l: i for i, l in enumerate(ls)}).to_numpy(); full = X.credit(p.pick_FULL, p.called); col = []
        for f in X.FAM:
            ab = np.array([len(x) == 0 for x in p[f"pick_{f}"]]); d = full - X.credit(p[f"pick_{f}"], p.called); col += [d - c * ab / p.n.to_numpy(), np.where(ab, 0, d)]
        Y = np.column_stack(col); cl = np.unique(X.T.clusters(p, ["TSS", "body", "FULL"]), return_inverse=True)[1]; K = cl.max() + 1; S = np.zeros((K, len(ls), Y.shape[1])); N = np.zeros((K, len(ls))); np.add.at(S, (cl, cell), Y); np.add.at(N, (cl, cell), 1 - c); g = np.random.default_rng(X.BSEED); f_ = lambda w: 100 * np.tensordot(w, S, 1) / (w @ N)[:, None]  # noqa: E731
        with np.errstate(invalid="ignore", divide="ignore"):
            pt = f_(np.ones(K)); B = np.array([f_(np.bincount(g.integers(0, K, K), minlength=K).astype(float)) for _ in range(X.N_BOOT)])
        con = []
        for part in (0, 1):
            a = {(f, l): pt[i, 2 * j + part] for j, f in enumerate(X.FAM) for i, l in enumerate(ls)}; r = {(f, l): B[:, i, 2 * j + part] for j, f in enumerate(X.FAM) for i, l in enumerate(ls)}; c0, cr = X.contrasts(a, ls), X.contrasts(r, ls); con.append({x: {"est": float(c0[x]), "ci95": X.T.ci(cr[x])} for x in c0})
            if part == 0:
                cells = {l: {"est": round(float(a[("EQTL_GTEX", l)]), 2), "ci95": [round(x, 2) for x in X.T.ci(r[("EQTL_GTEX", l)])]} for l in ("burden", "coding_ind", "eqtl_gtex") if l in ls}
        q = con[0]["excess_EQTL_GTEX"]; res.setdefault("F41", {})[v] = {"rows": int(len(p)), "burden rows": int((p.source == "burden").sum()), "clusters": int(K), "loss on burden labels": cells["burden"], "loss on independent coding labels": cells["coding_ind"], "loss on GTEx labels": cells["eqtl_gtex"], "extra loss on its own labels": {"est": round(q["est"], 2), "ci95": [round(x, 2) for x in q["ci95"]]}, "word": X.decide(con[0], con[1])["word"]}


def converged(X, lab, sample_weight=None):
    """v102_lib.propensity with a tight stopping rule. The frozen function stops at scikit-learn's default tolerance, too early for sources with few labels (found by v130_02, after the first F10 run)."""
    from sklearn.linear_model import LogisticRegression
    return np.clip(LogisticRegression(C=1.0, max_iter=20000, tol=1e-9).fit(X, lab.astype(int), sample_weight=sample_weight).predict_proba(X)[:, 1], 1e-6, 1.0)


# ---------- F10: nearest-gene rate (inverse-probability weighted, v102_03_B)
_G = {}


def _point(mult):
    X, D = _G["X"], _G["D"]; o = {v: {} for v in VAR}
    for s, (y, n, ce, up, lab) in D.items():
        cache = {}
        for v in VAR:
            k, c = variant(v, ce, up); l = lab & k
            if l.sum() < 5:
                continue
            key = l.tobytes()
            if key not in cache:
                cache[key] = V.propensity(X, l, sample_weight=mult)
            p = cache[key]; m = np.ones(len(y)) if mult is None else mult; u = l & ~np.isnan(y) & (m > 0)
            if not u.any():
                continue
            w = 1 / p[u]; w = np.minimum(w, np.quantile(w, V.WEIGHT_CAP_Q)) * m[u]; a, b = y[u] - c[u] / n[u], 1 - c[u]; o[v][s] = {"nearest1_ipw": float((w * a).sum() / (w * b).sum()), "nearest1_raw": float((m[u] * a).sum() / (m[u] * b).sum())}
    return o


def f10(u):
    import v102_03_B as B
    L = B.load(u); X, data, cl = B.prepare(L); D = {}
    for s, (lab, ys, _) in data.items():
        ce, up = shares(f"v102_{u}", [s] * len(L), L.efo); D[s] = (ys["nearest1"], L.n_candidates.to_numpy(float), ce, up, lab)
    _G.update(X=X, D=D); full = _point(None); nw = int(os.environ.get("V130_NPROC", 5))
    with ProcessPoolExecutor(max_workers=nw, mp_context=mp.get_context("fork")) as ex:
        reps = list(ex.map(_point, V.boot_multiplicities(cl, B.N_BOOT, B.SEED), chunksize=5))
    r = {}
    for v in VAR:
        nlab = {s: int((D[s][4] & variant(v, D[s][2], D[s][3])[0]).sum()) for s in D}; el = [s for s in D if nlab[s] >= V.MIN_LABELLED and s in full[v]]; b = B.pool_block(full[v], [x[v] for x in reps], el, "nearest1"); q = b["ipw"]["pooled"]; per = {}
        for s in full[v]:
            z = np.array([x[v][s]["nearest1_ipw"] for x in reps if s in x[v]]); per[s] = {"labels": nlab[s], "est": round(100 * full[v][s]["nearest1_ipw"], 1), "ci95": [round(100 * float(np.percentile(z, k)), 1) for k in (2.5, 97.5)], "eligible": s in el}
        r[v] = {"rate": {"est": round(100 * q, 2), "ci95": [round(100 * x, 2) for x in b["ipw"]["pooled_ci95"]]}, "sources": per, "Q_p": b["ipw"]["Q_p"], "max_deviation": round(100 * b["ipw"]["max_abs_dev_from_pooled"], 1), "odds_ratio_to_one_third": round(2 * q / (1 - q), 2), "word": "sources agree" if b.get("convergent") else "sources disagree"}
    return r


DIR = {"F2": ("difference", 1), "F3": ("loss", -1), "F5": ("L2G-body", -1), "F5 independent coding labels": ("L2G-body", -1), "F6 matched panel": ("body-TSS", 1), "F6 independent labels": ("body-TSS", 1), "F7": ("L2G-body", 1), "F35": ("all 12", -1), "F36": ("naming, gene body", -1), "F41": ("extra loss on its own labels", 1), "F10 UKB": ("rate", -1), "F10 FinnGen": ("rate", -1)}


def verdict(r, k, d):
    """Fixed rule of Amendment 37."""
    w = {v: r[v]["word"] for v in VAR}; c = [w["filter_central"], w["corrected_central"]]; b = [w["filter_strict"], w["corrected_upper"]]; s = "stands" if len(set(w.values())) == 1 else "changes" if any(x != w["old"] for x in c) else "stands at the central estimate, not at the limits"
    q = d * (r["corrected_central"][k]["est"] - r["old"][k]["est"]); z = d * (r["corrected_upper"][k]["est"] - r["old"][k]["est"]); lab = lambda x: "hurt" if x > 0.5 else "helped" if x < -0.5 else "little affected"  # noqa: E731
    return {"decision": s, "words": w, "claim_supported_by": "a larger value" if d > 0 else "a smaller value", "effect_of_coincidental_labels_on_the_claim": lab(q), "at_the_upper_limit": lab(z), "shift_central": round(r["corrected_central"][k]["est"] - r["old"][k]["est"], 2), "shift_upper": round(r["corrected_upper"][k]["est"] - r["old"][k]["est"], 2), "quantity": k}


def gate(res):
    m = OLD("v107/matched.json")["UKB"]["primary_with_L2G_exclusions"]["POOLED"]; a = OLD("v108/analyses.json")["P0b"]["UKB"]["primary"]["L2G"]; t = OLD("v108_l2g_retrain/retrain.json")["UKB"]["primary_seed777"]["INDEP"]; s = OLD("v112/analysis.json")["sets"]; x = OLD("v120_ot2026/analysis.json")["sets"]["indep:paper"]["pairs"]; c = OLD("v122_second_method/matrix.json")["UKB"]["answered"]["total"]
    E = [("F7", "L2G-body", m["L2G-body"]["diff_pp"], m["L2G-body"]["ci95_pp"]), ("F7", "cS2G-body", m["cS2G-body"]["diff_pp"], m["cS2G-body"]["ci95_pp"]), ("F6 matched panel", "body-TSS", m["body-TSS"]["diff_pp"], m["body-TSS"]["ci95_pp"]), ("F2", "difference", a["D_pp"], a["ci95_pp"]), ("F2", "lead vs independent label", a["minus_body_vs_independent_label_pp"], None),
         ("F3", "lead, full model", t["FULL-body"]["diff_pp"], t["FULL-body"]["ci95_pp"]), ("F3", "lead, no pQTL features", t["NOPQTL-body"]["diff_pp"], t["NOPQTL-body"]["ci95_pp"]), ("F3", "loss", t["FULL-NOPQTL"]["diff_pp"], t["FULL-NOPQTL"]["ci95_pp"]), ("F5", "L2G-body", s["PRIMARY"]["L2G-body"]["diff_pp"], s["PRIMARY"]["L2G-body"]["ci95_pp"]), ("F5", "cS2G-body", s["PRIMARY"]["cS2G-body"]["diff_pp"], s["PRIMARY"]["cS2G-body"]["ci95_pp"]),
         ("F6 independent labels", "body-TSS", s["PRIMARY"]["body-TSS"]["diff_pp"], s["PRIMARY"]["body-TSS"]["ci95_pp"]), ("F5 independent coding labels", "L2G-body", s["separate:coding_ind"]["L2G-body"]["diff_pp"], s["separate:coding_ind"]["L2G-body"]["ci95_pp"]), ("F35", "all 12", round(OLD("v117_swap/verify.json")["third_reference"]["UKB"]["R"]["contrasts"]["all_qtl:FULL-NOQTL"]["est"], 2), None),
         *[("F36", p, x[q]["est"], x[q]["ci95"]) for p, q in (("gap to TSS", "A_TSS"), ("naming, TSS", "N_TSS"), ("naming, gene body", "N_body"))], ("F41", "loss on burden labels", round(c["cells"]["EQTL_GTEX|burden"]["est"], 2), [round(v, 2) for v in c["cells"]["EQTL_GTEX|burden"]["ci95"]]), ("F41", "extra loss on its own labels", round(c["contrasts"]["excess_EQTL_GTEX"]["est"], 2), [round(v, 2) for v in c["contrasts"]["excess_EQTL_GTEX"]["ci95"]])]
    g = [{"result": r, "quantity": k, "stored": e, "now": res[r]["old"][k]["est"], "stored_ci": q, "now_ci": res[r]["old"][k]["ci95"], "ok": abs(e - res[r]["old"][k]["est"]) <= .011 and (q is None or max(abs(a_ - b_) for a_, b_ in zip(q, res[r]["old"][k]["ci95"])) <= .02)} for r, k, e, q in E]; return g


def selftest():
    """A known gain is hidden by coincidental labels; the correction must bring it back, and must not invent one."""
    rng = np.random.default_rng(8); ok = True; n, N = 20, 40000
    for true, c in ((10.0, .4), (0.0, .5), (-5.0, .2)):
        co = rng.random(N) < c; a, b = rng.random(N) < .6 + true / 100, rng.random(N) < .6; wa, wb = rng.random(N) < 1 / n, rng.random(N) < 1 / n; y = np.where(co, wa.astype(float) - wb, a.astype(float) - b); acc = np.where(co, wb, b).astype(float); g = [[str(i)] for i in range(N)]
        e0, *_ = ratio(y[:, None], 0.0, np.zeros(N), g, 2, 1); e1, *_ = ratio(y[:, None], 0.0, np.full(N, c), g, 2, 1); e2, *_ = ratio(acc[:, None], 1 / n, np.full(N, c), g, 2, 1); ok &= abs(e1[0] - true) < 1.8 and abs(e2[0] - 60) < 1.5; print(f"true {true:+.0f}, coincidental {c:.0%}: plain {e0[0]:+.1f}, corrected {e1[0]:+.1f}; accuracy 60 -> corrected {e2[0]:.1f}")
    r = lambda a, b, c, d, e: {v: {"word": w, "q": {"est": x}} for v, w, x in zip(VAR, "aaaaa" if a else b, (c, 0, 0, d, e))}  # noqa: E731
    for rr, d, want in ((r(1, "", 5, 7, 9), 1, ("stands", "hurt")), (r(0, "aabab", 5, 5.1, 4), -1, ("stands at the central estimate, not at the limits", "little affected")), (r(0, "abaaa", 1, 3, 4), -1, ("changes", "helped"))):
        z = verdict(rr, "q", d); ok &= (z["decision"], z["effect_of_coincidental_labels_on_the_claim"]) == want
    print("selftest passed" if ok else "selftest FAILED"); return 0 if ok else 1


def main():
    global VAR
    if "--selftest" in sys.argv:
        return selftest()
    if "--f10" in sys.argv:
        tight = "--converged" in sys.argv
        if tight:
            V.propensity = converged
        r = {f"F10 {u}": f10(u) for u in ("UKB", "FinnGen")}; b = {u: OLD(f"v102/B_{u}.json")["pooled_nearest1"]["ipw"] for u in ("UKB", "FinnGen")}; ok = all(abs(100 * b[u]["pooled"] - r[f"F10 {u}"]["old"]["rate"]["est"]) <= .02 and max(abs(100 * x - y) for x, y in zip(b[u]["pooled_ci95"], r[f"F10 {u}"]["old"]["rate"]["ci95"])) <= .05 for u in b)
        json.dump({"gate_old_values_reproduced": bool(ok), "results": r, "verdicts": {k: verdict(v, *DIR[k]) for k, v in r.items()}}, open(OUT / ("f10_converged.json" if tight else "f10.json"), "w"), indent=1, default=float); print("F10 gate", ok); return 0 if ok or tight else 1
    go = "--gate" in sys.argv; VAR = ("old",) if go else VAR; res = {}; L, con, M = f6_f7(res); f2(res, L, M); f3(res, L); f5(res); f35(res); f36(res); f41(res, L); g = gate(res); bad = [x for x in g if not x["ok"]]; print("old values reproduced:", len(g) - len(bad), "of", len(g), bad)
    if go or bad:
        return 1 if bad else 0
    json.dump({"gate": g, "results": res, "verdicts": {k: verdict(v, *DIR[k]) for k, v in res.items()}}, open(OUT / "recompute.json", "w"), indent=1, default=float); return 0


if __name__ == "__main__":
    sys.exit(main())
