"""v130_02 — separate recomputation for Amendment 37. Shared with the main code: frozen label, pick and credit files, and v101_01.load_sources / v112_02.MAP for the ClinGen, ChEMBL and mouse gene sets.
Own code: gene positions (GTF), burden gene sets, share estimates (closed form; random re-placement of whole loci instead of fixed shifts), credit from stored picks, clusters (graph search), multinomial bootstrap, words of the central variants.
Modes: --shares-only; default. Writes results/v130_coincidence_audit/verify.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v130_coincidence_audit/ (F50); amendments named in its code: Amendment 37.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v105, v106, v107, v108_l2g_retrain, v112, v116_rs_confirm, v120_ot2026, v121_where_which, v122_second_method, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12_study/study.parquet, Data/ot_gold_standards and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v130_coincidence_audit/v130_02_verify.py  (logged runtime 111 s, logs/v130/v130_02.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/25_v130/v130_02_verify.py
End of reproduction notes.
"""
import collections
import glob
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

R = Path(__file__).resolve().parents[3]; O = R / "results/v130_coincidence_audit"; sys.path[:0] = [str(R / "code" / d) for d in ("3_label_value/v121_where_which", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v112_independent_labels")]
import v121_05_verify as W  # noqa: E402

GG = W.genes(); T = {c: sorted((t, g) for g, _, _, t, _ in v) for c, v in GG.items() if c in {str(i) for i in range(1, 23)} | {"X"}}; TP = {c: np.array([t for t, _ in v]) for c, v in T.items()}; TG = {c: [g for _, g in v] for c, v in T.items()}; N = sum(map(len, TG.values())); CAT = ("old", "filter_central", "corrected_central", "corrected_upper", "filter_strict")


def window(c, x):
    a, b = np.searchsorted(TP[c], [x - 500_000, x + 500_001]); return TG[c][a:b]


def estimates(G, L, rng):
    """L: list of (chrom, pos, n). Closed form, and the same loci dropped at random places of the same chromosome, more than 500 kb from every locus of the trait, weighted by candidate number."""
    cl = sum(len(G) * n / N * (1 - n / N) ** (len(G) - 1) for *_, n in L); at = collections.defaultdict(list); [at[c].append(p) for c, p, _ in L]; at = {c: np.sort(v) for c, v in at.items()}; hit = tot = w = 0.0
    for c, _, n in (L if len(L) >= 300 else L * int(np.ceil(300 / len(L)))):
        for _ in range(6):
            z = int(rng.integers(TP[c][0], TP[c][-1]))
            if np.abs(at[c] - z).min() > 500_000:
                g = window(c, z)
                if g:  # places are weighted by gene number, because loci lie in gene-rich regions
                    hit += len(g) * (sum(x in G for x in g) == 1); w += len(g); tot += len(g) ** 2
                break
    return cl, (hit / w * len(L) * np.mean([n for *_, n in L]) / (tot / w) if w else np.nan)


def check_shares(res):
    from v101_01_coverage import load_sources, trait_relation
    from v112_02_mouse_gate import MAP
    S = pd.read_parquet(O / "share.parquet"); rng = np.random.default_rng(2718); _, cg, ch, _ = load_sources(trait_relation()); b = pd.concat([pq.read_table(f).to_pandas() for f in glob.glob(str(R / "Data/genebass/ot_25_12_evidence_gene_burden/*.parquet"))]); nm = b.diseaseFromSource.fillna("").str.lower()
    mis = ((b.diseaseId == "EFO_0004528") & nm.str.contains(r"^(?:\d+#)?haemoglobin concentration(?: \(\d+\))?$")) | ((b.diseaseId == "EFO_0020947") & nm.str.contains(r"^(?:\d+#)?triglycerides(?:\s*\(\d+\))?$")) | ((b.diseaseId == "EFO_0004732") & nm.str.contains(r"^(?:\d+#)?apolipoprotein a(?:\s*\(\d+\))?$")) | ((b.diseaseId == "EFO_0004302") & nm.str.contains(r"(?:arm|leg) predicted mass"))
    b = b[~b.statisticalMethod.isin(["syn", "synonymous"]) & ~mis]; al = b.groupby("diseaseId").targetId.agg(set).to_dict(); gb = b[b.projectId == "Genebass"].groupby("diseaseId").targetId.agg(set).to_dict(); rd = lambda d: pd.concat([pq.read_table(f).to_pandas() for f in glob.glob(str(R / "Data/ot_25_12" / d / "*.parquet"))])  # noqa: E731
    dz = rd("disease"); ids = dz.groupby("name").id.agg(list).to_dict(); mo = rd("mouse_phenotype").groupby("modelPhenotypeLabel").targetFromSourceId.agg(set).to_dict(); mp = {e: set().union(*[mo.get(f"{x} {r}", set()) for r in rr for x in ("increased", "decreased", "abnormal")]) for t, rr in MAP.items() for e in ids.get(t, [])}; im = rd("evidence_impc").groupby("diseaseId").targetId.agg(set).to_dict(); worst = {}
    F = {u: pd.read_parquet(R / f"results/v102/loci_{u}.parquet") for u in ("UKB", "FinnGen")}; K = pd.read_parquet(R / "results/v112/loci.parquet").rename(columns={"chromosome": "chrom", "position": "pos"}); co = {u: collections.defaultdict(set) for u in ("UKB", "FinnGen", "v112")}
    for u, f in F.items():
        for e, a, c in zip(f.efo, f.call_coding_own, f.call_coding_ind):
            co[u][e] |= {*a, *c}; co["v112"][e] |= {*a, *c}
    for e, c in zip(K.efo, K.call_coding_ind):
        co["v112"][e] |= set(c)
    by = {("v102_UKB"): F["UKB"], "v102_FinnGen": F["FinnGen"], "v112": K}; by = {p: {e: g for e, g in f.groupby("efo")} for p, f in by.items()}; tot = collections.defaultdict(lambda: np.zeros(4)); dif = 0
    for r in S[S.panel != "v125"].itertuples(index=False):
        u = r.panel.replace("v102_", ""); G = {"burden": (al if u == "v112" else gb).get(r.efo, set()), "clingen": cg(r.efo), "chembl": ch(r.efo), "coding_ind": co[u][r.efo], "mouse_mp": mp.get(r.efo, set()), "mouse_impc": im.get(r.efo, set())}[r.type]; g = by[r.panel][r.efo]; L = [(str(c), int(p), len(window(str(c), int(p)))) for c, p in zip(g.chrom, g.pos)]
        if r.type in ("burden", "coding_ind", "clingen", "chembl"):
            o = sum(len(x) == 1 for x in g[f"call_{r.type}"])
        else:
            o = sum(len(G & set(window(c, p))) == 1 for c, p, _ in L)
        a, s = estimates(G, L, rng); dif += (len(G) != r.set_size) + (o != r.labels) + (abs(a - r.expected) > 1e-6 * max(1, a)); tot[(r.panel, r.type)] += [o, a, s if s == s else 0, r.expected_clump if r.expected_clump == r.expected_clump else 0]
    res["shares"] = {f"{p}|{t}": {"labels": int(v[0]), "closed": round(v[1] / v[0], 3), "random_places": round(v[2] / v[0], 3), "main_clump": round(v[3] / v[0], 3)} for (p, t), v in tot.items()}; res["trait_rows_that_differ"] = int(dif); return dif == 0


def ctab(y, c, clu, B=4000, seed=161803):
    """y: rows x k (already net of c x expectation); returns estimates and intervals, in points."""
    y = np.asarray(y, float); y = y[:, None] if y.ndim == 1 else y; k = pd.factorize(np.array([str(x) for x in clu]))[0]; K = k.max() + 1; S = np.zeros((K, y.shape[1])); np.add.at(S, k, y); D = np.bincount(k, 1 - c, K); r = np.random.default_rng(seed); w = r.multinomial(K, np.full(K, 1 / K), size=B).astype(float); x = 100 * (w @ S) / (w @ D)[:, None]; return 100 * S.sum(0) / D.sum(), np.percentile(x, [2.5, 97.5], axis=0).T, x


def use(v, t):
    ce, up = t; z = np.zeros(len(ce)); return {"old": (z == 0, z), "filter_central": (~(ce > .25), z), "filter_strict": (~(up > .25), z), "corrected_central": (z == 0, np.nan_to_num(ce)), "corrected_upper": (z == 0, np.nan_to_num(up))}[v]


def main():
    res = {}; ok = check_shares(res); print(json.dumps(res, indent=1), flush=True)
    if "--shares-only" in sys.argv:
        return 0 if ok else 1
    J = json.load(open(O / "recompute.json"))["results"]; S = pd.read_parquet(O / "share.parquet"); H = {(p, t, e): (c, u) for p, t, e, c, u in zip(S.panel, S.type, S.efo, S.share_clump, S.share)}; sh = lambda p, t, e: tuple(np.array([H.get((p, a, b), (np.nan, np.nan)) for a, b in zip(t, e)], float).T)  # noqa: E731
    cr = lambda g, p: np.array([(a in set(b)) / len(b) if len(b) else 0.0 for a, b in zip(g, p)])  # noqa: E731
    L = pd.read_parquet(R / "results/v102/loci_UKB.parquet"); P = pd.read_parquet(R / "results/v108_l2g_retrain/panel_UKB.parquet"); P["efo"] = L.efo.to_numpy()[P.i]; pk = ["TSS", "body", "L2G", "cS2G", "FULL", "NOPQTL", "NOQTLCOLOC"]; Y = {k: cr(P.called, P[f"pick_{k}"]) for k in pk}; out = {}
    def comp(q, g, ks):  # noqa: E306
        return W.comp([{a, *[x for k in ks for x in q[k].iat[i]]} for i, a in enumerate(q[g])])
    def put(name, v, qs, e, i):  # noqa: E306
        for j, k in enumerate(qs):
            m = J[name][v][k]; out[f"{name} | {v} | {k}"] = {"est": round(float(e[j]), 2), "ci95": i[j].round(2).tolist(), "diff": round(abs(float(e[j]) - m["est"]), 3), "diff_ci": round(float(max(abs(i[j] - np.array(m["ci95"])))), 2)}
    t = sh(["v102_UKB"][0], P.source, P.efo); ind = P.source.isin(["coding_ind", "burden", "crispri"]).to_numpy()
    for v in CAT:
        m, c = use(v, t); q = P[m].reset_index(drop=True); e, i, _ = ctab(np.column_stack([Y["L2G"] - Y["body"], Y["cS2G"] - Y["body"]])[m], c[m], comp(q, "called", [f"pick_{k}" for k in pk[:4]])); put("F7", v, ["L2G-body", "cS2G-body"], e, i); e, i, _ = ctab((Y["body"] - Y["TSS"])[m], c[m], comp(q, "called", [f"pick_{k}" for k in pk[:4]])); put("F6 matched panel", v, ["body-TSS"], e, i)
        k = m & ind; q = P[k].reset_index(drop=True); e, i, _ = ctab(np.column_stack([Y["FULL"] - Y["body"], Y["NOPQTL"] - Y["body"], Y["FULL"] - Y["NOPQTL"]])[k], c[k], comp(q, "called", [f"pick_{x}" for x in pk])); put("F3", v, ["lead, full model", "lead, no pQTL features", "loss"], e, i)
    # F2 from the frozen loci and calls
    q = pd.read_parquet(R / "results/v102/coloc_calls_UKB.parquet").set_index("studyLocusId").call_pqtl_coloc; L["pq"] = [list(q[s]) if s in q.index and q[s] is not None else [] for s in L.studyLocusId]; L["cs"] = pd.read_parquet(R / "results/v102/cs2g_picks_UKB.parquet").cs2g_top; I = ("coding_ind", "burden", "crispri"); z = L[(L.pq.str.len() == 1) & np.any([L[f"call_{s}"].str.len() == 1 for s in I], axis=0) & (L.l2g_top.str.len() > 0) & (L.cs.str.len() > 0)]
    for v in CAT:
        a = []
        for r in z.itertuples(index=False):
            x = []
            for s in I:
                g = getattr(r, f"call_{s}"); ce = H.get(("v102_UKB", s, r.efo), (np.nan, np.nan))
                if len(g) == 1 and not (v == "filter_central" and ce[0] > .25) and not (v == "filter_strict" and ce[1] > .25):
                    d = lambda y: (y in set(r.l2g_top)) / len(r.l2g_top) - (y in set(r.nearest_body)) / len(r.nearest_body); cc = {"corrected_central": ce[0], "corrected_upper": ce[1]}.get(v, 0.0); x.append((d(g[0]), 0.0 if cc != cc else cc, g[0]))  # noqa: E731
            if x:
                p = r.pq[0]; a.append(((p in set(r.l2g_top)) / len(r.l2g_top) - (p in set(r.nearest_body)) / len(r.nearest_body), np.mean([y[0] for y in x]), np.mean([y[1] for y in x]), {p, *[y[2] for y in x], *r.l2g_top, *r.nearest_body, *r.nearest1, *r.cs}))
        cl = W.comp([x[3] for x in a]); e1, _, b1 = ctab([x[0] for x in a], np.zeros(len(a)), cl); e2, _, b2 = ctab([x[1] for x in a], np.array([x[2] for x in a]), cl); put("F2", v, ["difference"], e1 - e2, np.percentile(b1 - b2, [2.5, 97.5], axis=0).T)
    # F5, F6 independent, F36 from the frozen v112 loci and stored rows
    from v107_01_matched import contam_set
    from v112_03_analysis import gold
    ex = contam_set() | gold()[0]; K = pd.read_parquet(R / "results/v112/loci.parquet"); K = K[K.labelled & np.all([K[c].str.len() > 0 for c in ("nearest1", "nearest_body", "l2g_top", "cs2g_top")], axis=0)]
    q = pd.concat([K[K[f"call_{s}"].str.len() == 1].assign(source=s, gene=lambda x, s=s: x[f"call_{s}"].str[0]) for s in ("burden", "crispri")]); q = q[~q.gene.isin(ex)].reset_index(drop=True); y = {k: cr(q.gene, q[c]) for k, c in (("T", "nearest1"), ("B", "nearest_body"), ("L", "l2g_top"), ("C", "cs2g_top"))}; t = sh("v112", q.source, q.efo)
    for v in CAT:
        m, c = use(v, t); e, i, _ = ctab(np.column_stack([y["L"] - y["B"], y["C"] - y["B"], y["B"] - y["T"]])[m], c[m], comp(q[m].reset_index(drop=True), "gene", ["nearest1", "nearest_body", "l2g_top", "cs2g_top"])); put("F5", v, ["L2G-body", "cS2G-body"], e[:2], i[:2]); put("F6 independent labels", v, ["body-TSS"], e[2:], i[2:])
    w = pd.read_parquet(R / "results/v120_ot2026/rows_indep_paper.parquet"); u = pd.DataFrame(w.studyLocusId.str.split("|").tolist(), columns=["efo", "sl", "src"]); n = (u.efo + u.sl).map(dict(zip(K.efo + K.studyLocusId, K.n_candidates))).to_numpy(float); t = sh("v112", u.src, u.efo); cf = w.confident.to_numpy(bool)
    for v in CAT:
        m, c = use(v, t); pr = lambda a, s: (w[f"tp_{a}"] - c * w[f"n_{a}"] / n)[m & s].sum() / (w[f"n_{a}"] * (1 - c))[m & s].sum(); al = np.ones(len(w), bool); e = [100 * (pr("L2G05", al) - pr("TSS", al)), 100 * (pr("L2G05", cf) - pr("TSS", cf)), 100 * (pr("L2G05", cf) - pr("body", cf))]  # noqa: E731
        for k, x in zip(("gap to TSS", "naming, TSS", "naming, gene body"), e):
            out[f"F36 | {v} | {k}"] = {"est": round(float(x), 2), "diff": round(abs(float(x) - J["F36"][v][k]["est"]), 3)}
    # F35 with own two-way bootstrap
    B = R / "results/v125_qtl_new_labels/review"; l = pd.read_parquet(B / "labels.parquet"); zc = np.load(B / "credit.npz"); ix = np.nonzero(((l.u == "UKB") & l.lab.isin(["burden", "crispri"])).to_numpy())[0]; l = l.iloc[ix]; D = np.stack([zc[f"c|FULL|{s}"][ix].astype(float) - zc[f"c|no_Q|{s}"][ix] for s in range(101, 121)], 1); t = sh("v102_UKB", l.lab, l.efo)
    for v in CAT:
        m, c = use(v, t); k = pd.factorize(l.gene.to_numpy()[m])[0]; Kn = k.max() + 1; s = np.zeros((Kn, 20)); np.add.at(s, k, D[m]); d = np.bincount(k, (1 - c[m]), Kn); g = np.random.default_rng(577); a, b = g.multinomial(Kn, np.full(Kn, 1 / Kn), size=4000), g.multinomial(20, np.full(20, .05), size=4000) / 20; x = 100 * np.einsum("bk,ks,bs->b", a, s, b) / (a @ d); put("F35", v, ["all 12"], [100 * s.mean(1).sum() / d.sum()], np.percentile(x, [2.5, 97.5])[None])
    # F41 burden column
    X = pd.read_parquet(R / "results/v122_second_method/rows.parquet"); X = X[(X.u == "UKB") & X.answered].reset_index(drop=True); X["efo"], n = L.efo.to_numpy()[X.i], L.n_candidates.to_numpy()[X.i]; d = cr(X.called, X.pick_FULL) - cr(X.called, X.pick_EQTL_GTEX); si = (X.pick_EQTL_GTEX.str.len() == 0).to_numpy(); t = sh("v102_UKB", X.source, X.efo)
    for v in CAT:
        m, c = use(v, t); f = lambda s: 100 * (d - c * si / n)[m & (X.source == s)].sum() / (1 - c)[m & (X.source == s)].sum(); own = f("eqtl_gtex") - np.mean([f(s) for s in ("coding_own", "coding_ind", "burden", "crispri")])  # noqa: E731
        for k, x in (("loss on burden labels", f("burden")), ("extra loss on its own labels", own)):
            out[f"F41 | {v} | {k}"] = {"est": round(float(x), 2), "diff": round(abs(float(x) - J["F41"][v][k]["est"]), 3)}
    res["results"] = out; me, mc = max(x["diff"] for x in out.values()), max(x.get("diff_ci", 0) for x in out.values()); res["largest_difference"] = {"estimate": me, "interval_end": mc}; ok &= me <= .05; f = O / "f10_converged.json"  # same estimator, fits run to convergence; the first comparison, with f10.json, failed for sources with few labels
    if f.exists():  # nearest-gene rate: own weights (Newton logistic, same penalty), point estimates per source
        F10 = json.load(open(f))["results"]; import v102_lib as V
        from v102_03_B import load
        res["f10"] = {}
        for u in ("UKB", "FinnGen"):
            l = load(u); A = V.features(l); A1 = np.column_stack([np.ones(len(A)), A]); pen = np.diag([0.0] + [1.0] * A.shape[1])
            for s in ("burden", "clingen", "chembl", "coding_ind", "crispri", "pqtl_coloc", "coding_own"):
                one = (l[f"call_{s}"].str.len() == 1).to_numpy(); t = sh(f"v102_{u}", [s] * len(l), l.efo); yy = np.array([(c[0] in a) / len(a) if len(c) == 1 and a else np.nan for c, a in zip(l[f"call_{s}"], l.nearest1)])
                for v in CAT:
                    m, c = use(v, t); lab = one & m
                    if lab.sum() < 5 or s not in F10[f"F10 {u}"][v]["sources"]:
                        continue
                    th = np.zeros(A1.shape[1]); th[0] = np.log(lab.mean() / (1 - lab.mean()))
                    ll = lambda t_: float((lab * (A1 @ t_) - np.logaddexp(0, A1 @ t_)).sum() - .5 * t_ @ pen @ t_)  # noqa: E731
                    for _ in range(200):  # Newton steps on the penalised likelihood, halved until it rises
                        p = 1 / (1 + np.exp(-np.clip(A1 @ th, -500, 500))); st = np.linalg.solve((A1 * (p * (1 - p))[:, None]).T @ A1 + pen + 1e-10 * np.eye(len(th)), A1.T @ (lab - p) - pen @ th); z, l0 = 1.0, ll(th)
                        while ll(th + z * st) < l0 - 1e-12 and z > 1e-8:
                            z /= 2
                        th = th + z * st
                        if np.abs(z * st).max() < 1e-8:
                            break
                    p = np.clip(1 / (1 + np.exp(-A1 @ th)), 1e-6, 1)[lab]; w = np.minimum(1 / p, np.quantile(1 / p, .99)); x = 100 * (w * (yy[lab] - c[lab] / l.n_candidates.to_numpy()[lab])).sum() / (w * (1 - c[lab])).sum(); res["f10"][f"{u} | {v} | {s}"] = {"est": round(x, 1), "diff": round(abs(x - F10[f"F10 {u}"][v]["sources"][s]["est"]), 2)}
        res["f10_largest_difference"] = max(x["diff"] for x in res["f10"].values()); ok &= res["f10_largest_difference"] <= .3
    res["all_match"] = bool(ok); json.dump(res, open(O / "verify.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k not in ("results", "f10", "shares")}, indent=1)); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
