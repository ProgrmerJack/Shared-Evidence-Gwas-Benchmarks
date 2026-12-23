"""v120_02 — separate recomputation of v120_01 (Amendment 27). Shares no function with it except the list of excluded training genes (v107
contam_set, v112 gold). Own reading of the files, own pair sets, own nearest-gene search on the independent rows (GENCODE v38 parsed here), own
clusters (graph search), own bootstrap (other generator and seed), metrics by plain counting. Also: nearest genes of the held-out split recomputed from
GENCODE, as a check that the result does not hang on the paper's distance features. Run with python -I. Writes results/v120_ot2026/verify.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v120_ot2026/ (F36); amendments named in its code: Amendment 27, Amendment 19.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/ot_25_12, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/5_published_claims/v120_ot2026/v120_02_verify.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/17_v120/v120_02_verify.py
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
import pyarrow.parquet as pq  # noqa: E402

R = Path(__file__).resolve().parents[3]; OUT = R / "results/v120_ot2026"; Z = R / "Data/hpm_zenodo_23736960/data"
sys.path[:0] = [str(R / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "1_core/v112_independent_labels")]


def table(path, cols):
    for f in sorted(glob.glob(str(path) + "/*.parquet")) if Path(path).is_dir() else [str(path)]:
        t = pq.ParquetFile(f)
        for b in t.iter_batches(columns=cols):
            c = b.to_pydict()
            yield from zip(*[c[k] for k in cols])


def score_table(path, wanted):
    d = collections.defaultdict(dict)
    for l, g, s in table(path, ["studyLocusId", "geneId", "score"]):
        if l in wanted:
            d[l][g] = s
    return d


def gencode():
    from v100_10_b1_benchmarks import GTF
    by = collections.defaultdict(list)
    for line in gzip.open(GTF, "rt"):
        if line[0] == "#":
            continue
        p = line.rstrip("\n").split("\t")
        if p[2] == "gene" and 'gene_type "protein_coding"' in p[8]:
            a, b = int(p[3]), int(p[4]); by[p[0][3:]].append((re.search(r'gene_id "(ENSG\d+)', p[8]).group(1), a, b, a if p[6] == "+" else b))
    return by


def nearest(by, ch, pos, w=500000):
    c = [(g, abs(t - pos), 0 if a <= pos <= b else min(abs(a - pos), abs(b - pos))) for g, a, b, t in by.get(ch, []) if abs(t - pos) <= w]
    if not c:
        return set(), set(), set()
    t0, b0 = min(x[1] for x in c), min(x[2] for x in c)
    return {x[0] for x in c if x[1] == t0}, {x[0] for x in c if x[2] == b0}, {x[0] for x in c}


def components(sets):
    seen, adj = {}, collections.defaultdict(list)
    for i, s in enumerate(sets):
        for g in s:
            adj[g].append(i)
    k = 0
    for i in range(len(sets)):
        if i in seen:
            continue
        st = [i]; seen[i] = k
        while st:
            for g in sets[st.pop()]:
                for j in adj.pop(g, ()):
                    if j not in seen:
                        seen[j] = k; st.append(j)
        k += 1
    return [seen[i] for i in range(len(sets))]


def evaluate(L, w):
    """L: list of loci (dicts). Plain weighted counting."""
    def pr(arm, only):
        tp = n = p = 0.0
        for x, v in zip(L, w):
            if v and (not only or x["S"]):
                q = x[arm] & x["lab"]; n += v * len(q); tp += v * (x["gene"] in q); p += v
        return (tp / n if n else math.nan), (tp / p if p else math.nan)
    a, at = pr("L2G05", False), pr("L2Gtop", False); aS = pr("L2G05", True); r = {"prec_L2G05": a[0], "rec_L2G05": a[1], "rec_L2Gtop": at[1]}
    for b in ("TSS", "body"):
        z, s = pr(b, False), pr(b, True); r.update({f"prec_{b}": z[0], f"rec_{b}": z[1], f"prec_{b}_S": s[0], f"A_{b}": a[0] - z[0], f"N_{b}": aS[0] - s[0], f"C_{b}": s[0] - z[0], f"Frec_{b}": at[1] - z[1]})
    return r


def boot(L, cl, w, nb, seed):
    rng = random.Random(seed); ids = sorted(set(cl)); mem = collections.defaultdict(list)
    for i, c in enumerate(cl):
        mem[c].append(i)
    out = collections.defaultdict(list)
    for _ in range(nb):
        m = [0] * len(L)
        for c in rng.choices(ids, k=len(ids)):
            for i in mem[c]:
                m[i] += 1
        for k, v in evaluate(L, [a * b for a, b in zip(m, w)]).items():
            out[k].append(v)
    ci = {}
    for k, v in out.items():
        v = sorted(x for x in v if x == x); q = lambda p: v[min(len(v) - 1, int(p * len(v)))]  # noqa: E731
        ci[k] = [round(100 * q(.025), 2), round(100 * q(.975), 2)]
    return ci


def decide(a, n):
    if n[1] < 0: return "nearest gene better at equal coverage"
    if a[1] < 0: return "published claim does not hold"
    if a[0] > 0 and n[0] > 0: return "published claim holds"
    if a[0] > 0: return "holds through abstention only" if n[1] < 2 else "holds as published, better naming not shown"
    return "better naming shown, published gap undecided" if n[0] > 0 else "undecided"


def top(d):
    return {min(g for g in d if d[g] == max(d.values()))} if d else set()


def held(by):
    T = collections.defaultdict(list); c = ["studyLocusId", "geneId", "goldStandardSet", "distanceSentinelTssNeighbourhood", "distanceSentinelFootprintNeighbourhood"]
    for l, g, y, t, b in table(Z / "l2g_training_set/test_v3.parquet", c):
        T[l].append((g, y, t, b))
    sc = score_table(Z / "25.06/irene_1208_l2g_predictions", T); var = {}
    for l, v in table(Z / "l2g_training_set/20250625_gentropy_paper_v1", ["studyLocusId", "variantId"]):
        var[l] = v
    L = []
    for l in sorted(T):
        d = sc.get(l, {}); g = [x[0] for x in T[l] if x[1] == 1]; assert len(g) == 1
        ch, p = var[l].split("_")[:2]; nt, nb, _ = nearest(by, ch, int(p))
        L.append({"id": l, "gene": g[0], "lab": {x[0] for x in T[l]}, "S": any(v >= .5 for v in d.values()), "L2G05": {k for k, v in d.items() if v >= .5}, "L2Gtop": top(d),
                  "TSS": {x[0] for x in T[l] if x[2] == 1}, "body": {x[0] for x in T[l] if x[3] == 1}, "TSS_g": nt, "body_g": nb})
    return L, components([{x["gene"]} for x in L])


def indep(by, which):
    import v112_03_analysis as A
    ex = A.contam_set() | A.gold()[0]; cols = ["efo", "studyLocusId", "chromosome", "position", "call_burden", "call_crispri", "nearest1", "nearest_body", "l2g_top", "cs2g_top", "labelled"]; raw = []
    for r in table(R / "results/v112/loci.parquet", cols):
        r = dict(zip(cols, r))
        if r["labelled"] and all(r[k] for k in ("nearest1", "nearest_body", "l2g_top", "cs2g_top")):
            for s in ("burden", "crispri"):
                if len(r["call_" + s]) == 1 and r["call_" + s][0] not in ex:
                    raw.append({**r, "gene": r["call_" + s][0], "src": s})
    ids = {r["studyLocusId"] for r in raw}; paper = score_table(Z / "25.06/irene_1208_l2g_predictions", ids)
    if which == "paper":
        sc = paper
    else:
        from v101_01_coverage import OT
        sc = score_table(OT, ids)
    L, diff = [], 0
    for r in raw:
        if which != "25.12" and r["studyLocusId"] not in paper:
            continue
        nt, nb, cand = nearest(by, r["chromosome"], r["position"]); diff += (nt != set(r["nearest1"])) + (nb != set(r["nearest_body"])); d = {g: v for g, v in sc[r["studyLocusId"]].items() if g in cand}
        L.append({"id": f'{r["efo"]}|{r["studyLocusId"]}|{r["src"]}', "gene": r["gene"], "lab": cand, "S": any(v >= .5 for v in d.values()), "L2G05": {k for k, v in d.items() if v >= .5}, "L2Gtop": top(d), "TSS": nt, "body": nb})
    for x in L:  # the paper's Combined rule can add a pick only where L2Gtop already has it
        x["all"] = {x["gene"]} | x["L2G05"] | x["L2Gtop"] | x["TSS"] | x["body"]
    return L, components([x["all"] for x in L]), diff


def main():
    nb = int(sys.argv[sys.argv.index("--nb") + 1]) if "--nb" in sys.argv else 2000
    M = json.load(open(OUT / "analysis.json"))["sets"]; by = gencode(); res, ok = {}, True
    for name in ("heldout", "indep:paper", "indep:25.12"):
        if name == "heldout":
            L, cl = held(by); e = {}
        else:
            L, cl, diff = indep(by, name.split(":")[1]); e = {"nearest_gene_sets_that_differ_from_v112": diff}
        n = collections.Counter(x["gene"] for x in L); e.update(loci=len(L), confident=sum(x["S"] for x in L), clusters=len(set(cl)), genes=len(n)); worst = 0
        for wn, w in (("pairs", [1.0] * len(L)), ("gene_once", [1 / n[x["gene"]] for x in L])):
            est = evaluate(L, w); ci = boot(L, cl, w, nb, 4711); m = M[name][wn]; d = {k: round(abs(100 * est[k] - m[k]["est"]), 3) for k in est}; dc = {k: round(max(abs(a - b) for a, b in zip(ci[k], m[k]["ci95"])), 2) for k in ("A_TSS", "N_TSS", "A_body", "N_body", "Frec_TSS", "Frec_body")}
            wd = {b: decide(ci[f"A_{b}"], ci[f"N_{b}"]) for b in ("TSS", "body")}; same = {b: wd[b] == m[f"word_{b}"] for b in wd}
            e[wn] = {"est": {k: round(100 * v, 2) for k, v in est.items()}, "ci95": {k: ci[k] for k in dc}, "max_abs_difference_est_pp": max(d.values()), "max_abs_difference_ci_pp": max(dc.values()), "words": wd, "same_words": same}; worst = max(worst, max(d.values()))
            ok &= worst < 0.02 and all(same.values())
        s = M[name]["size"]; e["same_sizes"] = [len(L), e["confident"], e["clusters"]] == [s["loci"], s["confident_loci"], s["clusters"]]; ok &= e["same_sizes"]
        if name == "heldout":
            G = [{**x, "TSS": x["TSS_g"], "body": x["body_g"]} for x in L]; ci = boot(G, cl, [1.0] * len(G), nb, 4712); est = evaluate(G, [1.0] * len(G))
            f = lambda a, b: round(sum(bool(x[a] & x["lab"]) and x[a] & x["lab"] == x[b] & x["lab"] for x in L) / sum(bool(x[a] & x["lab"]) for x in L), 3)  # noqa: E731
            e["nearest_gene_from_GENCODE"] = {"same_gene_as_paper_feature": {"TSS": f("TSS", "TSS_g"), "body": f("body", "body_g")}, "est": {k: round(100 * v, 2) for k, v in est.items()}, "ci95": {k: ci[k] for k in ("A_TSS", "N_TSS", "A_body", "N_body")},
                                              "words": {b: decide(ci[f"A_{b}"], ci[f"N_{b}"]) for b in ("TSS", "body")}}
        res[name] = e; print(name, json.dumps(e, indent=1), flush=True)
    res["all_match"] = bool(ok); json.dump(res, open(OUT / "verify.json", "w"), indent=1); print("ALL MATCH", ok); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
