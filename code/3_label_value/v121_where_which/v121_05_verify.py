"""v121_05 — separate recomputation of Amendment 28. Own gene file reader, nearest genes, geometry share, protein-label mapping, leave-one-chromosome-out
refits (xgboost called directly), coverage curves (explicit loop over loci), clusters, bootstrap (other generator and seed), drug support and relative
success. Shared with the main run: raw files, the list of metabolite labels (checked for chance only), the published hyperparameters, Minikel's trial
universe and similarity table. Run with python -I. Writes results/v121_where_which/verify.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v121_where_which/ (F37, F38); amendments named in its code: Amendment 28.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v105, v106, v107, v108_l2g_retrain, v112, v116_rs_confirm.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12_study/study.parquet, Data/ot_gold_standards and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v121_where_which/v121_05_verify.py  (logged runtime 3 min, logs/v121/v121_05.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v121/v121_05_verify.py
End of reproduction notes.
"""
import collections
import glob
import gzip
import json
import math
import random
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import xgboost as xgb  # noqa: E402

R = Path(__file__).resolve().parents[3]; O = R / "results/v121_where_which"; sys.path[:0] = [str(R / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v112_independent_labels")]
GR = [round(0.1 + 0.05 * i, 2) for i in range(17)]


def genes():
    from v100_10_b1_benchmarks import GTF
    d = collections.defaultdict(list)
    for line in gzip.open(GTF, "rt"):
        p = line.split("\t")
        if line[0] != "#" and p[2] == "gene" and 'gene_type "protein_coding"' in p[8]:
            a, b = int(p[3]), int(p[4]); d[p[0][3:]].append((re.search(r'gene_id "(ENSG\d+)', p[8]).group(1), a, b, a if p[6] == "+" else b, re.search(r'gene_name "([^"]+)', p[8]).group(1)))
    return d


def geom(d, c, x):
    g = [(i, 0 if a <= x <= b else min(abs(a - x), abs(b - x)), s) for i, a, b, t, s in d.get(c, ()) if abs(t - x) <= 500000]
    if not g:
        return None
    m = min(q for _, q, _ in g); w = [math.exp(-1.024238616787792 * math.log(max(q, 5000) + 1)) for _, q, _ in g]; n = math.exp(-1.024238616787792 * math.log(max(m, 5000) + 1))
    return {i for i, _, _ in g}, [i for i, q, _ in g if q == m], n / sum(w), [s for _, q, s in g if q == m]


def curve(y, c, w, k):
    """Expected accuracy among the top fraction k; ties entered in proportion."""
    need = k * sum(w); got = hit = 0.0; by = collections.defaultdict(lambda: [0.0, 0.0])
    for a, b, v in zip(y, c, w):
        by[b][0] += v; by[b][1] += v * a
    for b in sorted(by, reverse=True):
        n, h = by[b]; f = min(1.0, (need - got) / n) if n else 0.0; got += f * n; hit += f * h
        if got >= need - 1e-9:
            break
    return hit / need


def contrast(yb, yl, cl, cg, w):
    m = lambda y, c: sum(curve(y, c, w, k) for k in GR) / len(GR)  # noqa: E731
    o = sum(a * b for a, b in zip(yb, w)) / sum(w); a, b = m(yb, cl), m(yb, cg)
    return {"gain_L2G": a - o, "gain_geo": b - o, "D": a - b, "which": m(yl, cl) - a, "Dmirror": m(yl, cl) - m(yl, cg)}


def comp(s):
    p = {}
    def f(x):
        while p.setdefault(x, x) != x:
            x = p[x]
        return x
    for i, g in enumerate(s):
        for q in g:
            p[f(("g", q))] = f(("l", i))
    return [f(("l", i)) for i in range(len(s))]


def boot(fn, cl, n, seed):
    rng = random.Random(seed); ids = list(dict.fromkeys(cl)); mem = collections.defaultdict(list); out = collections.defaultdict(list)
    for i, c in enumerate(cl):
        mem[c].append(i)
    for _ in range(n):
        w = [0] * len(cl)
        for c in rng.choices(ids, k=len(ids)):
            for i in mem[c]:
                w[i] += 1
        for k, v in fn(w).items():
            out[k].append(v)
    return {k: [round(float(np.percentile(v, q)), 4) for q in (2.5, 97.5)] for k, v in out.items()}


def decide(D, g, m):
    if g[0] <= 0: return "no test: L2G's confidence itself shows no gain here"
    if D[0] > 0: return "L2G's confidence adds over geometry" + (", by less than the margin" if D[1] < m else "")
    return "geometry does as well" if D[1] < m else "undecided"


def protein_labels(L):
    st = pd.concat([x for x in [pq.read_table(R / "Data/ot_25_12_study/study.parquet", columns=["studyId", "traitFromSource", "publicationTitle"]).to_pandas()]]); st = st[st.publicationTitle.astype(str).str.lower().str.contains("protein|proteom")]; names = collections.defaultdict(set)
    cl = lambda s: " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))  # noqa: E731
    for f in glob.glob(str(R / "Data/ot_25_12/target/*.parquet")):
        for t in pq.read_table(f, columns=["id", "biotype", "approvedName", "approvedSymbol", "nameSynonyms"], filters=pc.field("biotype") == "protein_coding").to_pylist():
            for x in [t["approvedName"], t["approvedSymbol"], *[q["label"] for q in t["nameSynonyms"] or ()]]:
                names[cl(x)].add(t["id"])
    tr = {s: names.get(cl(re.split(r"\b(?:protein )?levels?\b", re.sub(r"\(X[\d._]+\)", "", str(t)))[0]), set()) for s, t in zip(st.studyId, st.traitFromSource)}
    return {(r.studyLocusId): next(iter(tr[r.studyId])) for r in L.itertuples(index=False) if len(tr.get(r.studyId, ())) == 1 and next(iter(tr[r.studyId])) in set(r.candidates)}


def refit(rows, seeds=(1, 2, 3, 4, 5)):
    """rows: studyLocusId -> (chromosome, candidate set, drop pQTL features?)."""
    import v108_01_retrain as M
    par, feats, _ = M.published_model(); tr = pd.read_parquet(M.MODEL_DIR / "train.parquet"); need = set(tr.studyLocusId); ch = {}
    for f in glob.glob(str(M.OT / "credible_set_25.12/*.parquet")):
        t = pq.read_table(f, columns=["studyLocusId", "chromosome"], filters=pc.field("studyLocusId").isin(pa.array(sorted(need)))); ch.update(zip(t["studyLocusId"].to_pylist(), map(str, t["chromosome"].to_pylist())))
    tc = tr.studyLocusId.map(ch).to_numpy(str); fm = pd.concat([pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(pa.array(sorted(rows)))).to_pandas() for f in glob.glob(str(M.FM_DIR / "*.parquet"))])
    fm = fm[[g in rows[s][1] for s, g in zip(fm.studyLocusId, fm.geneId)]].reset_index(drop=True); c = fm.studyLocusId.map({k: v[0] for k, v in rows.items()}).to_numpy(str); dp = fm.studyLocusId.map({k: v[2] for k, v in rows.items()}).to_numpy(bool); out = np.zeros(len(fm))
    for drop in (False, True):
        fs = [x for x in feats if not (drop and x.startswith("pQtl"))]
        for k in sorted(set(c[dp == drop])):
            a, b = tc != k, (dp == drop) & (c == k)
            for s in seeds:
                m = xgb.XGBClassifier(**{**par, "random_state": s}, n_jobs=6).fit(tr.loc[a, fs].to_numpy(np.float32), tr.goldStandardSet[a].to_numpy()); out[b] += m.predict_proba(fm.loc[b, fs].to_numpy(np.float32))[:, 1] / len(seeds)
    d = collections.defaultdict(dict)
    for s, g, v in zip(fm.studyLocusId, fm.geneId, out):
        d[s][g] = float(v)
    return d


def main():
    n = int(sys.argv[sys.argv.index("--nb") + 1]) if "--nb" in sys.argv else 500
    G = genes(); A = json.load(open(O / "analysis.json"))["sets"]; D = pd.read_parquet(O / "loci.parquet"); res, ok = {}, True
    L = pd.read_parquet(R / "results/v112/loci.parquet", columns=["studyLocusId", "studyId", "efo", "chromosome", "position", "candidates", "call_burden", "call_crispri", "nearest1", "nearest_body", "l2g_top", "cs2g_top", "labelled"]); pl = protein_labels(L)
    p = D[D["set"] == "protein"]; mine = {k for k in pl}; res["protein_labels"] = {"main": len(p), "own": len(mine), "same": sum(pl.get(s) == g for s, g in zip(p.studyLocusId, p.gene))}; ok &= res["protein_labels"]["same"] == len(p) == len(mine)
    import v112_03_analysis as Z
    ex = Z.contam_set() | Z.gold()[0]; bc = [(r.studyLocusId, r.efo, c[0], s) for r in L[L.labelled].itertuples(index=False) if all(len(getattr(r, q)) for q in ("nearest1", "nearest_body", "l2g_top", "cs2g_top")) for s, c in (("burden", r.call_burden), ("crispri", r.call_crispri)) if len(c) == 1 and c[0] not in ex]
    pos = {r.studyLocusId: (str(r.chromosome), int(r.position)) for r in L.itertuples(index=False)}; me = pd.read_parquet(O / "metabolite_loci.parquet"); rows = {"protein": [(s, g) for s, g in pl.items()], "metabolite": list(zip(me.studyLocusId, me.gene)), "burcri": [(s, g) for s, _, g, _ in bc]}
    gm = {s: geom(G, *pos[s]) for v in rows.values() for s, _ in v}; m = D.drop_duplicates("studyLocusId").set_index("studyLocusId"); res["geometry_max_abs_difference"] = max(abs(gm[s][2] - m.geo[s]) for s in gm); res["nearest_gene_differs"] = sum(set(gm[s][1]) != set(m.pick_body[s]) for s in gm); ok &= res["geometry_max_abs_difference"] < 1e-9 and res["nearest_gene_differs"] == 0
    pr = {s for s, _ in rows["protein"]}; ov = pr & {s for k in ("metabolite", "burcri") for s, _ in rows[k]}; sc = refit({s: (pos[s][0], gm[s][0], False) for k in ("metabolite", "burcri") for s, _ in rows[k]}); sp = refit({s: (pos[s][0], gm[s][0], True) for s in pr}); res["protein_loci_also_in_other_sets"] = len(ov)
    for name, parts in (("PRIMARY new outcomes", ("protein", "metabolite")), ("burcri", ("burcri",)), ("POOLED new + burcri", ("protein", "metabolite", "burcri"))):
        yb, yl, cl, cg, gs = [], [], [], [], []
        for q in parts:
            for s, g in rows[q]:
                t = (sp if q == "protein" else sc)[s]; x = max(t.values()); pk = [a for a, v in t.items() if v == x]; b = gm[s][1]; yb.append((g in b) / len(b)); yl.append((g in pk) / len(pk)); cl.append(x); cg.append(gm[s][2]); gs.append({g, *b, *pk})
        c = comp(gs); f = lambda w: contrast(yb, yl, cl, cg, w); e = {k: round(100 * v, 2) for k, v in f([1] * len(yb)).items()}; ci = {k: [round(100 * a, 2) for a in v] for k, v in boot(f, c, n, 77).items()}  # noqa: B023,E731
        a = A[name]["all"]; mp = {"gain_L2G": a["gain_fair"], "gain_geo": a["gain_geo"], "D": a["D_fair"], "which": a["which_fair"], "Dmirror": a["Dmirror_fair"]}; w = decide(ci["D"], ci["gain_L2G"], 3.0)
        res[name] = {"loci": len(yb), "est": e, "ci95": ci, "max_diff_est": max(abs(e[k] - mp[k]["est"]) for k in e), "max_diff_ci": max(abs(x - y) for k in e for x, y in zip(ci[k], mp[k]["ci95"])), "word": w, "same_word": w == a["word"], "same_loci": len(yb) == A[name]["loci"]}; ok &= res[name]["max_diff_est"] <= 0.05 and res[name]["same_word"] and res[name]["same_loci"]; print(name, json.dumps(res[name]), flush=True)
    if (O / "drug.json").exists():
        import v116_01_rs as X
        M = json.load(open(O / "drug.json"))["sets"]["all placed loci"]; Q = pd.read_parquet(R / "results/v116_rs_confirm/loci.parquet"); Q = Q[(Q.l2g.str.len() > 0) & (Q.body_sym.str.len() > 0) & (Q.tss_sym.str.len() > 0)]; gq = {x: geom(G, x.split("_")[0], int(x.split("_")[1])) for x in Q.lead.unique()}
        pp, ind = X.load_common(); T = X.E.ti_universe(pp, ind); T = T[T.in_clinic]; sim = X.sim_lookup(); like = collections.defaultdict(set)
        for a, b in sim:
            like[b].add(a)
        sup = collections.defaultdict(list)  # (gene, indication) -> list of locus numbers
        univ = set(zip(T.gene, T.indication_mesh_id)); bi = collections.defaultdict(set)
        for g, i in univ:
            bi[g].add(i)
        for j, (b, ms) in enumerate(zip(Q.body_sym, Q.mesh)):
            for g in b:
                if g in bi:
                    for i in bi[g] & set().union(*[like[x] | {x} for x in ms]):
                        sup[(g, i)].append(j)
        T = T.reset_index(drop=True); la = T.launched.astype(float).to_numpy(); key = list(zip(T.gene, T.indication_mesh_id)); rng = np.random.default_rng(99); cf = {"L2G": Q.share.to_numpy(float), "geo": np.array([gq[x][2] if gq[x] else 0.0 for x in Q.lead])}; ks = [round(0.1 * i, 1) for i in range(1, 10)]; sg = {}
        for nm, v in cf.items():
            rk = np.empty(len(v), int); rk[np.lexsort((rng.random(len(v)), -v))] = np.arange(len(v))
            best = np.array([min((rk[j] for j in sup[k]), default=10**9) for k in key]); sg[nm] = np.column_stack([best < int(round(k * len(v))) for k in ks]).astype(float)
        al = np.array([bool(sup[k]) for k in key], float)
        def rs(s, w):  # noqa: E306
            a, b = (w * la) @ s, w @ s; return np.log((a / b) / (((w * la).sum() - a) / (w.sum() - b)))
        f = lambda w: (lambda z, g, o: {"gain_L2G": z - o, "gain_geo": g - o, "D": z - g})(rs(sg["L2G"], w).mean(), rs(sg["geo"], w).mean(), rs(al, w))  # noqa: E731
        ge = T.gene.to_numpy(); u, inv = np.unique(ge, return_inverse=True); e = {k: float(v) for k, v in f(np.ones(len(T))).items()}; B = pd.DataFrame([f(np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)) for _ in range(1000)]); ci = {k: [round(float(np.nanpercentile(B[k], q)), 4) for q in (2.5, 97.5)] for k in B}
        w = decide(ci["D"], ci["gain_L2G"], 0.05); res["drug"] = {"loci": len(Q), "est": {k: round(v, 4) for k, v in e.items()}, "ci95": ci, "max_diff_est": max(abs(e[k] - M["est"][k]["est"]) for k in e), "word": w, "same_word": w == M["word"]}; ok &= res["drug"]["max_diff_est"] < 0.015 and res["drug"]["same_word"]; print("drug", json.dumps(res["drug"]), flush=True)
    res["all_match"] = bool(ok); json.dump(res, open(O / "verify.json", "w"), indent=1); print("ALL MATCH", ok); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
