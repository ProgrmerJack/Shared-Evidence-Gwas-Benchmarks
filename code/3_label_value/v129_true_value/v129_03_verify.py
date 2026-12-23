"""v129_03 — separate recomputation for Amendment 36. Shared with the main code: raw files, the two fixed tables HMAP and OWN of v129_00, published hyperparameters, frozen CRISPRi labels.
Own code: gene positions, burden filter, monogenic, HPO and metabolite gene sets, labels of every design row, re-clumping of 150 randomly drawn traits from raw credible sets (no label lost or added), coincidence rate,
refits with native xgboost, credit, clusters (graph), bootstrap (multinomial, other seed), wrong labels, words, heterogeneity. Modes: --labels-only (no pick read); default. Writes results/v129_true_value/verify.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v129_true_value/ (F45); amendments named in its code: Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v105, v106, v107, v108_l2g_retrain, v112, v116_rs_confirm, v121_where_which, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/hpo_2026/genes_to_phenotype.txt, Data/hpo_2026/hp.obo, Data/human_gem/Human-GEM.txt, Data/metabolite_exome_supp, Data/minikel2024 and 14 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v129_true_value/v129_03_verify.py  (logged runtime 6 min, logs/v129/v129_03.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/24_v129/v129_03_verify.py
End of reproduction notes.
"""
import collections
import os
import glob
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

R = Path(__file__).resolve().parents[3]; O = R / "results/v129_true_value"; E = R / "Data/ot_26_12_evidence"; sys.path[:0] = [str(R / "code" / d) for d in ("3_label_value/v129_true_value", "3_label_value/v125_qtl_new_labels", "3_label_value/v121_where_which", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v105_v117_frozen_label_tests", "1_core/v100_v104_corrected_pipeline", "1_core/v112_independent_labels")]
import v121_05_verify as W  # noqa: E402
import v125_03_verify as Q  # noqa: E402
from v129_00_labels import HMAP, OWN  # noqa: E402


def read(d, cols):
    return pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in sorted(glob.glob(str(d) + "/*.parquet"))], ignore_index=True)


def gene_sets(traits, mets):
    b = read(E / "evidence_gene_burden", ["targetId", "diseaseId", "statisticalMethod", "pValueMantissa", "pValueExponent"]); syn = b.statisticalMethod.map(lambda m: m in ("syn", "synonymous") or bool(re.fullmatch(r"(ADD|ADD-SKATO?)_D\..+|META\.D\..+", m))); b = b[~syn & (b.pValueMantissa.astype(float) * 10.0 ** b.pValueExponent.astype(float) <= 6.7e-7)]; bur = collections.defaultdict(set); [bur[d].add(g) for d, g in zip(b.diseaseId, b.targetId)]
    t = tg = read(R / "Data/ot_26_12/target", None); on = {g[0] for v in W.genes().values() for g in v}; s2 = {}; [s2.__setitem__(a, i) for i, a in sorted(zip(t.id, t.approvedSymbol), key=lambda x: (x[0] in on, x[0]), reverse=False) if not (a in s2 and s2[a] in on)]; alt = collections.defaultdict(set)
    for c in ("symbolSynonyms", "obsoleteSymbols", "synonyms"):
        if c in t:
            for i, v in zip(t.id, t[c]):
                for x in (v if v is not None else []):
                    alt[x["label"] if isinstance(x, dict) else x].add(i)
    sym = lambda x: s2.get(x) or (next(iter(alt[x])) if len(alt.get(x, ())) == 1 else None)  # noqa: E731
    men = collections.defaultdict(set)
    for d, ok in (("evidence_orphanet", "Assessed"), ("evidence_clingen", "Definitive|Strong"), ("evidence_gene2phenotype", "definitive|strong"), ("evidence_genomics_england", "green")):
        x = read(E / d, ["targetId", "diseaseId", "confidence"]); x = x[x.confidence.astype(str).str.fullmatch(ok)]; [men[a].add(g) for a, g in zip(x.diseaseId, x.targetId)]
    h = pd.read_csv(R / "Data/hpo_2026/genes_to_phenotype.txt", sep="\t", dtype=str, keep_default_na=False); hp = collections.defaultdict(set)
    for g, n in zip(h.gene_symbol, h.hpo_name):
        if sym(g):
            hp[n].add(sym(g))
    al = collections.defaultdict(set); name = None
    for block in (R / "Data/hpo_2026/hp.obo").read_text(encoding="utf-8").split("\n\n"):
        name = re.search(r"^name: (.+)$", block, re.M)
        if name and block.lstrip().startswith("[Term]"):
            n = name.group(1).strip(); al[n.lower()].add(n); [al[x.lower()].add(n) for x in re.findall(r'^synonym: "(.*?)" EXACT', block, re.M)]
    dz = read(E / "disease", ["id", "name", "exactSynonyms"]); id2 = dict(zip(dz.id, dz.name))
    for i, n, sy in zip(dz.id, dz.name, dz.exactSynonyms):
        for x in {str(n).lower(), *(str(y).lower() for y in (sy if sy is not None else []))}:
            for q in al.get(x, ()):
                men[i] |= hp.get(q, set())
    for ns, terms in HMAP.items():
        g = set()
        for q in terms:
            for z in ([q] if q in hp else al.get(q.lower(), [])):
                g |= hp.get(z, set())
        for i, n in id2.items():
            if n in ns.split("|"):
                men[i] |= g
    # metabolites
    rhea = Q.label_table(); cn = pd.read_csv(Q.H / "chebi_names.tsv.gz", sep="\t", dtype=str, keep_default_na=False); cn = cn[cn.language_code.isin(["en", "la", ""])]; cn["k"] = np.where(cn.ascii_name != "", cn.ascii_name, cn.name); cn["k"] = cn.k.map(Q.clean); n2 = cn.groupby("k").compound_id.agg(set).to_dict(); ph = pd.read_csv(Q.H / "chebi_pH7_3_mapping.tsv", sep="\t", dtype=str).set_index("CHEBI").CHEBI_PH7_3.to_dict()
    ids = lambda n: {ph.get(i, i) for k in (n, "l-" + n) for i in n2.get(k, ())}  # noqa: E731
    gn, gi = collections.defaultdict(set), collections.defaultdict(set)
    for line in (R / "Data/human_gem/Human-GEM.txt").read_text(encoding="utf-8").splitlines()[1:]:
        f = line.split("\t"); gs = set(re.findall(r"ENSG\d+", f[2])) if len(f) > 2 else set()
        for m in re.findall(r"(?:^|\+ |> )(?:[\d.eE-]+ )?(\S.*?)\[[a-z]\](?= |$)", f[1]) if gs else []:
            gn[Q.clean(m)] |= gs
    for n, gs in gn.items():
        for i in ids(n):
            gi[i] |= gs
    import io
    import zipfile
    z = R / "Data/metabolite_exome_supp"; o = lambda p, f: pd.ExcelFile(io.BytesIO(zipfile.ZipFile(z / p / "supp.zip").read(f)))  # noqa: E731
    a = o("PMC11735408", "41588_2024_1965_MOESM4_ESM.xlsx").parse("ST5", header=2).dropna(subset=["Gene"]); x = o("PMC9247822", "mmc6.xlsx"); pr = list(zip(a.Gene, a.Biochemical)) + [(g, m) for g, m in x.parse("Gene-based_results")[["Gene_name", "Biochemical"]].itertuples(index=False)] + [(g.rsplit(".w", 1)[0], m) for g, m in x.parse("Window-based_results")[["Window_name", "Biochemical"]].itertuples(index=False)]; en, ei = collections.defaultdict(set), collections.defaultdict(set)
    for g, m in pr:
        if sym(g):
            k = Q.clean(str(m).replace("*", "")); en[k].add(sym(g)); [ei[i].add(sym(g)) for i in ids(k)]
    iem = collections.defaultdict(set); lead = re.compile(r"(?i)^(?:elevated|increased|decreased|reduced|abnormal|low|high) (?:(?:circulating|plasma|serum|urinary|urine|csf|cerebrospinal fluid|blood) )*(.+?) (?:concentration|level|levels|excretion)$")
    for n, g in hp.items():
        m = lead.match(n) or re.match(r"(?i)^(?:hyper|hypo)(.+?)(?:emia|uria)$", n)
        if m:
            k = Q.clean(m.group(1)); [iem[i].update(g) for y in {k, k + "e", k + "ine", re.sub("in$", "ine", k)} for i in ids(y)]
    S = {}
    for t in traits:
        if t.startswith("MET:"):
            n = t[4:]; k = ids(n); u = lambda d: set().union(*[d[i] for i in k if i in d]) if k else set(); r_, g_ = rhea(n), set(gn.get(n, ())) | u(gi); c = lambda q: q if len(q) <= 50 else set()  # noqa: E731
            r_, g_ = c(r_), c(g_); S[t] = {"burden": set(en.get(n, ())) | u(ei), "metabolite": c(r_ | g_), "mendelian": c(u(iem))}
        else:
            S[t] = {"burden": bur.get(t, set()), "metabolite": set(), "mendelian": men[t] if len(men.get(t, ())) <= 50 else set()}
    return S, id2, sym, dict(zip(tg.id, tg.approvedSymbol))


def met(t):
    t = str(t).replace("*", ""); m = re.match(r"(?i)^(?:plasma |serum |urine |csf )?metabolite levels? \((.+)\)\s*$", t); return Q.metabolite(m.group(1) if m else t)


def check_labels(P, D, res):
    gg = W.genes(); L = P[P.type != "crispri"]; tr = sorted(set(L.trait)); S, id2, sym, idsym = gene_sets(tr, None); cand = {i: W.geom(gg, str(c), int(p))[0] for i, c, p in L[["id", "chromosome", "pos"]].drop_duplicates().itertuples(index=False)}; bad = [(a, b, c) for a, b, c, g in zip(L.type, L.trait, L.id, L.gene) if S[b][a] & cand[c] != {g}]
    res["label_rows_checked"] = len(L); res["label_rows_different"] = len(bad); res["examples"] = [list(x) for x in bad[:5]]
    nm = dict(zip(*read(R / "Data/ot_26_12/target", ["id", "approvedName"]).T.to_numpy())); words = lambda s: " " + " ".join(re.findall(r"[a-z0-9]+", str(s).lower())) + " "  # noqa: E731
    def own(t, g):  # noqa: E306
        n = id2.get(t, t[4:] if t.startswith("MET:") else t); return any(re.search(k, str(n).lower()) and g in {sym(x) for x in v.split()} for k, v in OWN.items()) or (len(str(idsym.get(g))) > 2 and words(idsym.get(g)) in words(n)) or (len(words(nm.get(g)).strip()) > 6 and words(nm.get(g)) in words(n))
    res["own_product_rows_left"] = int(sum(own(t, g) for t, g in zip(P.trait, P.gene)))
    # loci of 150 random design traits rebuilt from raw credible sets
    rng = np.random.default_rng(99); pick = sorted(rng.choice(sorted(set(D[D.type != "crispri"].trait)), 150, replace=False)); st = read(R / "Data/ot_26_12/study", ["studyId", "studyType", "diseaseIds", "traitFromSource"]); st = st[st.studyType.astype(str) == "gwas"].drop_duplicates("studyId"); want = collections.defaultdict(set); mn = {t: met(t) for t in st.traitFromSource.dropna().unique()}
    for s, d, t in zip(st.studyId, st.diseaseIds, st.traitFromSource):
        for x in (d if d is not None else []):
            want[x].add(s)
        if mn.get(t):
            want["MET:" + mn[t]].add(s)
    allst = set().union(*[want[t] for t in pick]); c = pd.concat([pq.read_table(f, columns=["studyLocusId", "studyId", "chromosome", "position", "confidence", "pValueMantissa", "pValueExponent"], filters=pc.field("studyId").isin(pa.array(sorted(allst)))).to_pandas() for f in glob.glob(str(Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction/credible_set_25.12/*.parquet"))]); c["lp"] = np.log10(np.maximum(c.pValueMantissa.astype(float), 1e-300)) + c.pValueExponent; c = c[(c.lp <= np.log10(5e-8)) & c.chromosome.astype(str).isin([str(i) for i in range(1, 23)] + ["X"])]; miss = extra = 0; N = sum(len(v) for v in gg.values()); sh = collections.defaultdict(float)
    for t in pick:
        x = c[c.studyId.isin(want[t])].copy(); x["p"] = [0 if str(q).startswith("SuSiE") else 1 for q in x.confidence]; x = x.sort_values(["p", "lp", "studyLocusId"]); kept = collections.defaultdict(list); cls = {}; got = set()
        for i, ch, po, pk in zip(x.studyLocusId, x.chromosome.astype(str), x.position.astype(int), x.p):
            if any(abs(po - q) <= 500000 for q in kept[ch]):
                continue
            kept[ch].append(po); cls[(ch, po)] = pk == 0; w = W.geom(gg, ch, po)
            if w:
                for y in ("burden", "metabolite", "mendelian"):
                    g = S[t][y] & w[0]
                    if len(g) == 1 and not own(t, next(iter(g))):
                        got.add((y, i, next(iter(g))))
        # coincidence: random genes (closed form) and the same gene set at positions shifted by 2 to 6 Mb, away from every locus of the trait, scaled for the number of candidates
        for y in ("burden", "metabolite", "mendelian"):
            q = D[(D.trait == t) & (D.type == y)]; G = S[t][y]
            if not len(q) or not G:
                continue
            obs = fr = 0.0; nl = np.array([len((W.geom(gg, ch, po) or [()])[0]) for ch in kept for po in kept[ch] if cls[(ch, po)] in set(q.susie)]); nl = nl[nl > 0]; ns = []
            for ch in kept:
                for po in kept[ch]:
                    for dx in (-6, -5, -4, -3, -2, 2, 3, 4, 5, 6):
                        z = po + dx * 1_000_000
                        if z > 0 and all(abs(z - k) > 1_000_000 for k in kept[ch]):
                            w = W.geom(gg, ch, z)
                            if w:
                                ns.append(len(w[0])); fr += 1; obs += len(G & w[0]) == 1
            lab = q.drop_duplicates("susie").trait_labels.sum(); sh["labels"] += lab; sh["main"] += q.drop_duplicates("susie").trait_chance.sum(); sh["random_genes"] += float(sum(len(G) * n / N * (1 - n / N) ** (len(G) - 1) for n in nl)); sh["shifted"] += obs / fr * len(nl) * nl.mean() / np.mean(ns) if fr else 0.0
        main = set(map(tuple, P[(P.trait == t) & (P.type != "crispri")][["type", "id", "gene"]].to_numpy())); miss += len(got - main); extra += len(main - got)
    res["rebuilt_traits"] = {"traits": 150, "labels_only_in_own": miss, "labels_only_in_main": extra}
    res["coincidental_share_of_labels_150_traits"] = {k: round(sh[k] / sh["labels"], 3) for k in ("main", "random_genes", "shifted")} | {"labels": int(sh["labels"])}
    return not bad and res["own_product_rows_left"] == 0 and miss == extra == 0


def design(P, d):
    k = [(t == "crispri" or c / n <= d["tau"]) and (s or d["pics"]) for t, c, n, s in zip(P.type, P.trait_chance, P.trait_labels, P.susie)]; D = P[k]; m = collections.defaultdict(set); [m[(i, t)].add(g) for i, t, g in zip(D.id, D.trait, D.gene)]; return D[[len(m[(i, t)]) == 1 for i, t in zip(D.id, D.trait)]].reset_index(drop=True)


def main():
    P = pd.read_parquet(O / "panel.parquet"); d = json.load(open(O / "design.json")); D = design(P, d); res = {"rows": len(D), "genes": int(D.gene.nunique())}; ok = check_labels(P, D, res); res["labels_ok"] = bool(ok); print(json.dumps(res, indent=1), flush=True)
    if "--labels-only" in sys.argv:
        return 0 if ok else 1
    import v108_01_retrain as M
    import xgboost as xgb
    p0, feats, _ = M.published_model(); par = {k: v for k, v in p0.items() if k not in ("n_estimators", "random_state", "eval_metric")}; nr = int(p0.get("n_estimators", 100)); tr = pd.read_parquet(M.MODEL_DIR / "train.parquet"); ch = {}
    for f in glob.glob(str(M.OT / "credible_set_25.12/*.parquet")):
        t = pq.read_table(f, columns=["studyLocusId", "chromosome"], filters=pc.field("studyLocusId").isin(pa.array(sorted(set(tr.studyLocusId))))); ch.update(zip(t["studyLocusId"].to_pylist(), map(str, t["chromosome"].to_pylist())))
    gg = W.genes(); cand = {i: W.geom(gg, str(c), int(p))[0] for i, c, p in D[["id", "chromosome", "pos"]].drop_duplicates("id").itertuples(index=False)}; F = pd.concat([pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(pa.array(sorted(cand)))).to_pandas() for f in glob.glob(str(M.FM_DIR / "*.parquet"))]); F = F[[g in cand[s] for s, g in zip(F.studyLocusId, F.geneId)]].sort_values(["geneId", "studyLocusId"]).reset_index(drop=True); fc = F.studyLocusId.map(dict(zip(D.id, D.chromosome.astype(str)))).to_numpy(str); tc = tr.studyLocusId.map(ch).to_numpy(str); y = tr.goldStandardSet.to_numpy()
    A = {"FULL": list(feats), "no_Q": [f for f in feats if not re.match("[pes]Qtl", f)], "no_P": [f for f in feats if not f.startswith("pQtl")]}; XT, XF = {a: tr[f].to_numpy(np.float32) for a, f in A.items()}, {a: F[f].to_numpy(np.float32) for a, f in A.items()}; seeds = list(range(101, 121)); rows = F.groupby("studyLocusId").indices; gn = F.geneId.to_numpy(str)
    def fit(t):  # noqa: E306
        a, s = t; o = np.empty(len(F), np.float32)
        for c in np.unique(fc):
            k, u = tc != c, fc == c; o[u] = xgb.train(dict(par, seed=s, nthread=1), xgb.DMatrix(XT[a][k], label=y[k], nthread=1), nr).predict(xgb.DMatrix(XF[a][u], nthread=1))
        return t, {i: gn[j][o[j] == o[j].max()].tolist() for i, j in rows.items()}
    with ThreadPoolExecutor(5) as ex:
        T = dict(ex.map(fit, [(a, s) for a in A for s in seeds]))
    cr = lambda a, g: np.array([[(x in T[(a, s)][i]) / len(T[(a, s)][i]) for s in seeds] for i, x in zip(D.id, g)])  # noqa: E731
    Y = {a: cr(a, D.gene) for a in A}; G = {"ALL": Y["FULL"] - Y["no_Q"], "ES": Y["no_P"] - Y["no_Q"]}; maj = {i: {g for a in A for g, n in collections.Counter(x for s in seeds for x in T[(a, s)][i]).items() if n > 10} for i in rows}; cl = [str(x) for x in W.comp([{g, *maj[i]} for i, g in zip(D.id, D.gene)])]; res["clusters"] = len(set(cl)); B = json.load(open(O / "analysis.json")); rng = np.random.default_rng(314159); own_c = np.where(D.type == "crispri", 0, D.trait_chance / D.trait_labels)
    # wrong labels, own draw
    pool = P.groupby("type").gene.agg(set).to_dict(); here = P.groupby("id").gene.agg(set).to_dict(); mine = P.groupby(["type", "trait"]).gene.agg(set).to_dict(); acc = {k: np.zeros((len(D), 20)) for k in G}; n = np.zeros(len(D))
    for _ in range(10):
        g = []
        for i, t, r, c in zip(D.id, D.type, D.trait, D.cand):
            x = sorted((set(c) & pool[t]) - here[i] - mine[(t, r)]); g.append(x[int(rng.integers(len(x)))] if x else "")
        z = {a: cr(a, g) for a in A}; m = np.array([x != "" for x in g]); n += m; acc["ALL"] += (z["FULL"] - z["no_Q"]) * m[:, None]; acc["ES"] += (z["no_P"] - z["no_Q"]) * m[:, None]
    PL = {k: v / np.maximum(n, 1)[:, None] for k, v in acc.items()}; k = pd.factorize(np.array(cl))[0]; K = k.max() + 1; nb = 4000; wc = rng.multinomial(K, np.full(K, 1 / K), size=nb).astype(float); ws = rng.multinomial(20, np.full(20, .05), size=nb) / 20; rep = {}
    def bt(Z, w):  # noqa: E306
        s = np.zeros((K, 20)); np.add.at(s, k, Z * w[:, None]); t = np.bincount(k, w, K); return 100 * float((Z.mean(1) * w).sum() / w.sum()), 100 * np.einsum("bk,ks,bs->b", wc, s, ws) / (wc @ t)
    for s in ("pooled", "burden", "metabolite", "mendelian", "crispri"):
        m = np.ones(len(D), bool) if s == "pooled" else (D.type == s).to_numpy(); vc = collections.Counter(D.gene[m]); w = np.array([1 / vc[g] if q else 0.0 for g, q in zip(D.gene, m)]); c = float((w * own_c).sum() / w.sum())
        for q in G:
            e, r = bt(G[q], w); pe, pr = bt(PL[q], w); i1 = np.percentile(r, [2.5, 97.5]); co = (r - c * pr) / (1 - c); i2 = np.percentile(co, [2.5, 97.5]); wd = [("adds at least 2" if i[0] >= 2 else "adds, less than 2" if i[0] > 0 and i[1] < 2 else "no material gain" if i[0] <= 0 and i[1] < 2 else "undecided") for i in (i1, i2)]; wd = wd[0] if wd[0] == wd[1] else "undecided"; b = B["sets"][s]["all"][q]; rep[(s, q)] = (e, r)
            res[f"{s} {q}"] = {"est": round(e, 2), "ci95": i1.round(2).tolist(), "corrected": round((e - c * pe) / (1 - c), 2), "corrected_ci95": i2.round(2).tolist(), "diff_est": round(abs(e - b["est"]), 3), "diff_ci": round(float(max(np.abs(i1 - b["ci95"]))), 2), "diff_corrected": round(abs((e - c * pe) / (1 - c) - b["corrected"]), 2), "word": wd, "same_word": wd == b.get("word")}
    from scipy.stats import chi2
    for q in G:
        t = [rep[(s, q)] for s in ("burden", "metabolite", "mendelian", "crispri")]; e = np.array([x[0] - t[3][0] for x in t[:3]]); r = np.array([x[1] - t[3][1] for x in t[:3]]); h = float(e @ np.linalg.inv(np.cov(r)) @ e); res[f"heterogeneity {q}"] = {"chi2": round(h, 2), "p": round(float(chi2.sf(h, 3)), 4), "main": B["heterogeneity"][q]["p"]}
    ok &= res["pooled ES"]["same_word"] and res["pooled ALL"]["same_word"] and all(v["diff_est"] <= .05 for v in res.values() if isinstance(v, dict) and "diff_est" in v) and all((res[f"heterogeneity {q}"]["p"] < .05) == (B["heterogeneity"][q]["p"] < .05) for q in G); res["all_match"] = bool(ok); json.dump(res, open(O / "verify.json", "w"), indent=1); print(json.dumps(res, indent=1)); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
