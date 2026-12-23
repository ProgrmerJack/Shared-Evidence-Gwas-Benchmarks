"""v117_03 — independent recomputation of the decision quantities of Amendment 24 (--exp swap) and Amendment 25 (--exp inf). Own feature aggregation (pandas, raw
colocalisation of chromosomes 1, 16, 19, 22), own panels (joins), native xgboost.train for every seed, own clusters and two-way bootstrap (other seed), own rules.
Nothing is imported from v117_* or v118_*. Writes verify.json beside each result; exit code 1 on any mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v117_swap/ (F33, F34, F35); amendments named in its code: Amendment 24, Amendment 25, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v113_l2g_drug, v114_l2g_matrix, v118_matrix_inference.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_06/evidence/sourceId=, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v117_v118_swap/v117_03_verify.py --exp swap  (logged runtime 11 min, logs/v117/v117_03_verify.log)
  Run: .venv/bin/python code/2_evidence_sharing/v117_v118_swap/v117_03_verify.py --exp inf  (logged runtime 10 min, logs/v118/v118_02_verify.log)
  Run: .venv/bin/python code/2_evidence_sharing/v117_v118_swap/v117_03_verify.py --exp ref  (logged runtime 3 min, logs/v117/v117_03_ref.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/16_v117/v117_03_verify.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import itertools
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
from pyarrow import array as pa_array
import pyarrow.dataset as ds
import xgboost as xgb

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/1_core/v105_v117_frozen_label_tests"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
import v113_02_verify as Z  # noqa: E402  (earlier independent helpers: training table, native parameters, component clusters)

OUT = REPO / "results/v117_swap"
OT = Z.OT
G = {}
PRE = {"sqtl": "sQtl", "eqtl": "eQtl", "pqtl": "pQtl"}
PROJ = {"sqtl": "GTEx", "eqtl": "GTEx", "pqtl": "UKB_PPP_EUR"}


def feature_check():
    """coloc_max.parquet against a plain pandas aggregation for four chromosomes."""
    C = pd.read_parquet(OUT / "coloc_max.parquet"); st = ds.dataset(sorted(glob.glob(str(OT / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "projectId", "geneId"]).to_pandas().drop_duplicates("studyId").set_index("studyId")
    worst, n = 0.0, 0
    for ch in ("1", "16", "19", "22"):
        q = ds.dataset(sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "studyId", "isTransQtl"], filter=(pc.field("studyType") != "gwas") & (pc.field("chromosome") == ch)).to_pandas()
        q = q[q.isTransQtl.ne(True)].set_index("studyLocusId").studyId; want = C.studyLocusId.unique(); g = []
        for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/colocalisation/*.parquet"))):
            t = ds.dataset(f, format="parquet").to_table(columns=["leftStudyLocusId", "rightStudyLocusId", "rightStudyType", "clpp", "h4"], filter=(pc.field("chromosome") == ch) & (pc.field("rightStudyType") != "gwas") & pc.field("leftStudyLocusId").isin(want)).to_pandas()
            s = t.rightStudyLocusId.map(q); t = t[s.notna()].assign(study=s.dropna()); t["geneId"] = t.study.map(st.geneId); pr = t.study.map(st.projectId); k = t.rightStudyType
            t["source"] = np.where(((k == "pqtl") & (pr == "UKB_PPP_EUR")) | (k.isin(["eqtl", "sqtl"]) & (pr == "GTEx")), "A", "B"); g.append(t.dropna(subset=["geneId"]).groupby(["leftStudyLocusId", "geneId", "rightStudyType", "source"])[["clpp", "h4"]].max())
        a = pd.concat(g).groupby(level=[0, 1, 2, 3]).max(); lo = set(a.index.get_level_values(0)); b = C[C.studyLocusId.isin(lo)].set_index(["studyLocusId", "geneId", "kind", "source"])[["clpp", "h4"]].sort_index(); a.index.names = b.index.names
        if not a.sort_index().index.equals(b.index):
            return {"ok": False, "why": f"chromosome {ch}: keys differ"}
        worst = max(worst, float(np.abs(a.sort_index().to_numpy() - b.to_numpy()).max())); n += len(b)
    return {"ok": worst < 1e-12, "rows": n, "max_abs_diff": worst}


def measured_on_both():
    s = pd.read_csv(REPO / "Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz", sep="\t", usecols=["gene_id"]).gene_id
    t = ds.dataset(sorted(glob.glob(str(OT / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["geneId", "projectId"]).to_pandas()
    return set(s).intersection(t.geneId[t.projectId == "UKB_PPP_EUR"])


def swap_rows(u, mod, only):
    L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["studyLocusId", "chrom", "candidates", "nearest1", "nearest_body", "call_burden", "call_crispri"]).reset_index(names="i")
    q = pd.read_parquet(OUT / "qtl_calls.parquet").query("ty == @mod"); q["src"] = np.where(q.proj == PROJ[mod], "A", "B"); q = q[["sl", "gene", "src"]].drop_duplicates()
    if only is not None:
        q = q[q.gene.isin(only)]
    e = L[["i", "studyLocusId", "candidates"]].explode("candidates").merge(q, left_on=["studyLocusId", "candidates"], right_on=["sl", "gene"])
    w = e.groupby(["i", "src"]).gene.agg(lambda x: tuple(sorted(x))).unstack("src").reindex(columns=["A", "B"]); P = []
    for k, o in (("A", "B"), ("B", "A")):
        s = w[w[k].map(lambda x: isinstance(x, tuple) and len(x) == 1)]
        st = [("own_only" if not isinstance(y, tuple) else "mixed" if len(y) > 1 else "same" if y == x else "different") for x, y in zip(s[k], s[o])]
        P.append(pd.DataFrame({"i": s.index, "ref": k, "called": s[k].str[0].to_numpy(), "stratum": st}))
    for c in ("burden", "crispri"):
        s = L[L[f"call_{c}"].str.len() == 1]; P.append(pd.DataFrame({"i": s.i, "ref": "R", "called": s[f"call_{c}"].str[0], "stratum": c}))
    P = pd.concat(P, ignore_index=True).merge(L.drop(columns=["call_burden", "call_crispri"]), on="i"); P["body"] = Z.lst(P.nearest_body); P["tss"] = Z.lst(P.nearest1)
    return P.assign(u=u, sl=P.studyLocusId, chrom=P.chrom.astype(str), cand=Z.lst(P.candidates))[["u", "i", "ref", "called", "stratum", "sl", "chrom", "cand", "body", "tss"]]


def four(keys, C, pre):
    """Own version of the four features. keys: every protein-coding gene of each credible set."""
    c = C.groupby(["studyLocusId", "geneId"], as_index=False)[["clpp", "h4"]].max(); k = keys.merge(c, how="left", on=["studyLocusId", "geneId"]).fillna({"clpp": 0.0, "h4": 0.0})
    for a, b in (("clpp", "ColocClppMaximum"), ("h4", "ColocH4Maximum")):
        top = k.studyLocusId.map(k.groupby("studyLocusId")[a].max()); k[pre + b] = k[a]; k[pre + b + "Neighbourhood"] = (k[a] / top.where(top > 0)).fillna(0.0)
    return k.drop(columns=["clpp", "h4"])


def fit_one(a):
    """(tag, seed) -> share of credit arrays per row of the panels registered under that tag."""
    tag, seed = a; tr, te, y, cht, che, code, n, who = G[tag]; p = dict(Z.PAR, seed=seed, nthread=1); s = np.empty(len(te), np.float32)
    for c in np.unique(che):
        m = xgb.train(p, xgb.DMatrix(tr[cht != c], label=y[cht != c]), Z.NR); s[che == c] = m.predict(xgb.DMatrix(te[che == c]))
    best = np.full(n, -np.inf); np.maximum.at(best, code, s); top = s == best[code]; ties = np.bincount(code[top], minlength=n)
    return a, {w: np.where(pos >= 0, top[np.maximum(pos, 0)], False) / ties[cd] for w, (pos, cd) in who.items()}


def run(tasks, procs=4):
    with mp.get_context("fork").Pool(procs) as pool:
        return dict(pool.imap_unordered(fit_one, tasks))


def boot2(D, cl, cells, n=4000, seed=31415):
    """D rows x contrasts x seeds; gene clusters and seeds resampled together (multinomial weights)."""
    k = pd.factorize(cl)[0]; c = k.max() + 1; g = np.random.default_rng(seed); W = g.multinomial(c, np.full(c, 1 / c), size=n).astype(float); V = g.multinomial(D.shape[2], np.full(D.shape[2], 1 / D.shape[2]), size=n) / D.shape[2]; out = {}
    for l, m in cells.items():
        num = np.zeros((c, *D.shape[1:])); np.add.at(num, k[m], D[m]); den = np.bincount(k[m], minlength=c)
        out[l] = (100 * D[m].mean((0, 2)), 100 * np.einsum("bc,cjs,bs->bj", W, num, V, optimize=True) / (W @ den)[:, None])
    return out


def swap():
    R = json.load(open(OUT / "swap.json")); res = {"features": feature_check()}; print("features", res["features"], flush=True)
    C = pd.read_parquet(OUT / "coloc_max.parquet"); BP = measured_on_both(); res["both_platform_match"] = len(BP) == R["both_platform_proteins"]
    des = {"sqtl": ("sqtl", None), "eqtl": ("eqtl", None), "pqtl": ("pqtl", None), "pqtl_matched": ("pqtl", BP)}; P = {d: pd.concat([swap_rows(u, m, o) for u in ("UKB", "FinnGen")], ignore_index=True) for d, (m, o) in des.items()}
    allp = pd.concat(P.values()).drop_duplicates("sl"); cand = allp[["sl", "chrom", "cand"]].explode("cand").rename(columns={"sl": "studyLocusId", "cand": "geneId"})
    F = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "geneId", *Z.FEATS], filter=pc.field("studyLocusId").isin(sorted(set(allp.sl))) & (pc.field("isProteinCoding") == 1)).to_pandas()
    genes = F[["studyLocusId", "geneId"]].copy(); F = F.merge(cand, on=["studyLocusId", "geneId"], validate="one_to_one"); code, names = pd.factorize(F.studyLocusId); pos = {k: i for i, k in enumerate(zip(F.studyLocusId, F.geneId))}; cd = {s: i for i, s in enumerate(names)}
    tk = Z.TR[["studyLocusId", "geneId"]]; tg = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "geneId"], filter=pc.field("studyLocusId").isin(sorted(set(tk.studyLocusId))) & (pc.field("isProteinCoding") == 1)).to_pandas(); tasks = []; ch, cht, y = F.chrom.to_numpy(str), Z.TR.chrom.to_numpy(str), Z.TR.goldStandardSet.to_numpy()
    for d, (m, o) in des.items():
        base = [f for f in Z.FEATS if not f.startswith(PRE[m])]; new = [PRE[m] + x for x in ("ColocClppMaximum", "ColocClppMaximumNeighbourhood", "ColocH4Maximum", "ColocH4MaximumNeighbourhood")]
        who = {d: (np.array([pos.get(k, -1) for k in zip(P[d].sl, P[d].called)]), P[d].sl.map(cd).to_numpy())}
        for s in "AB":
            c = C[(C.kind == m) & (C.source == s)]; c = c if o is None else c[c.geneId.isin(o)]; a = F[["studyLocusId", "geneId"]].merge(four(genes, c, PRE[m]), how="left", on=["studyLocusId", "geneId"]); b = tk.merge(four(tg, c, PRE[m]), how="left", on=["studyLocusId", "geneId"])
            G[f"{d}|{s}"] = (np.hstack([Z.TR[base].to_numpy(np.float32), b[new].to_numpy(np.float32)]), np.hstack([F[base].to_numpy(np.float32), a[new].to_numpy(np.float32)]), y, cht, ch, code, len(names), who); tasks += [(f"{d}|{s}", k) for k in R["seeds"]]
    del F, genes, C; H = run(tasks); ok = True
    for d in des:
        Q = P[d]; Y = np.stack([np.stack([H[(f"{d}|{s}", k)][d] for k in R["seeds"]], 1) for s in "AB"], 1); D = (Y[:, 0] - Y[:, 1])[:, None]; res[d] = {}
        for u in ("UKB", "FinnGen"):
            z = (Q.u == u).to_numpy(); q = Q[z].reset_index(drop=True); m = R["designs"][d][u]["all_rows"]; cells = {f"{r}{'' if s is None else ':' + s}": ((q.ref == r) & (True if s is None else q.stratum == s)).to_numpy() for r in "AB" for s in (None, "own_only", "same", "different", "mixed")}
            cells = {k: v for k, v in cells.items() if v.sum() >= 10}; B = boot2(D[z], Z.comps(q, ["body", "tss"]), cells); r = {"n_match": all(int(v.sum()) == m["n"][k] for k, v in cells.items())}
            def pair(a, b):
                if a not in B or b not in B:
                    return None
                x, w = B[a], B[b]; e = {"own_A": (x[0][0], x[1][:, 0]), "own_B": (-w[0][0], -w[1][:, 0])}; e["delta_match"] = ((e["own_A"][0] + e["own_B"][0]) / 2, (e["own_A"][1] + e["own_B"][1]) / 2)
                return {k: {"est": float(v[0]), "ci95": Z.q95(v[1])} for k, v in e.items()}
            def word(e):
                (a, b), (c, f) = e["own_A"]["ci95"], e["own_B"]["ci95"]
                return "reciprocal reversal" if min(a, c) > 0 else "one source better on both references" if (a > 0 > f) or (c > 0 > b) else "null" if min(a, c) > -1 and max(b, f) < 1 else "one-sided" if max(a, c) > 0 else "undecided"
            dm, dc = 0.0, 0.0
            for nm, (a, b) in {"main": ("A", "B"), **{f"stratum_{s}": (f"A:{s}", f"B:{s}") for s in ("own_only", "same", "different", "mixed")}}.items():
                e, t = pair(a, b), m[nm]
                if (e is None) != (t is None):
                    r["n_match"] = False; continue
                if e:
                    r[nm] = {**e, "word_own_bootstrap": word(e), "word_from_main_intervals": word(t), "word_match": word(t) == t["word"]}
                    for k in ("own_A", "own_B", "delta_match"):
                        dm = max(dm, abs(e[k]["est"] - t[k]["est"])); h = (t[k]["ci95"][1] - t[k]["ci95"][0]) / 2; dc = max(dc, max(abs(v - w) for v, w in zip(e[k]["ci95"], t[k]["ci95"])) / h if h > 0 else 0)
            r.update(max_abs_diff_pp=float(dm), ci_max_diff_in_half_widths=float(dc)); res[d][u] = r; ok &= r["n_match"] and dm < 1e-9 and dc < 0.25 and all(v["word_match"] for v in r.values() if isinstance(v, dict))
            print(d, u, json.dumps({k: v for k, v in r.items() if k in ("n_match", "max_abs_diff_pp", "ci_max_diff_in_half_widths")}), flush=True)
    w = {d: res[d]["UKB"]["main"]["word_from_main_intervals"] for d in des}; rv = [w[x] == "reciprocal reversal" for x in ("sqtl", "eqtl", "pqtl")]
    o = ("matching evidence picks the winner in at least two modalities" if sum(rv) >= 2 else "shown for the primary modality only") if rv[0] else "no match effect in the primary modality" if w["sqtl"] == "null" else "not shown in the primary modality"
    res["overall"] = o; res["all_match"] = bool(ok and o == R["overall_UKB"] and res["features"]["ok"] and res["both_platform_match"]); return res, OUT / "verify.json"


def inf():
    D = REPO / "results/v118_matrix_inference"; R = json.load(open(D / "inference.json")); S = json.load(open(D / "control_sets.json")); F_ = {"PQTL": "pQtl", "EQTL": "eQtl", "SQTL": "sQtl", "VEP": "vep", "DIST": "distance"}
    fam = {k: [f for f in Z.FEATS if f.startswith(v)] for k, v in F_.items()}; fam["CONTEXT"] = [f for f in Z.FEATS if not any(f in v for v in fam.values())]; N6 = ["PQTL", "EQTL", "SQTL", "VEP", "DIST", "CONTEXT"]
    from v107_01_matched import contam_set
    lab = ["pqtl_coloc", "eqtl_coloc", "sqtl_coloc", "coding_own", "coding_ind", "burden", "crispri"]; cg = contam_set(); P = Z.rows("UKB", lab, cg); F = Z.features(P); code, names = pd.factorize(F.studyLocusId); pos = {k: i for i, k in enumerate(zip(F.studyLocusId, F.geneId))}; cd = {s: i for i, s in enumerate(names)}
    who = {"P": (np.array([pos.get(k, -1) for k in zip(P.sl, P.called)]), P.sl.map(cd).to_numpy())}; ch, cht, y = F.chrom.to_numpy(str), Z.TR.chrom.to_numpy(str), Z.TR.goldStandardSet.to_numpy(); Xt, Xe = Z.TR[Z.FEATS].to_numpy(np.float32), F[Z.FEATS].to_numpy(np.float32); ix = {f: i for i, f in enumerate(Z.FEATS)}; del F
    def put(tag, gone):
        j = [ix[f] for f in Z.FEATS if f not in gone]; G[tag] = (Xt[:, j], Xe[:, j], y, cht, ch, code, len(names), who)
    put("FULL", []); [put(f"no_{k}", v) for k, v in fam.items()]; tasks = [(t, s) for t in ["FULL"] + [f"no_{k}" for k in N6] for s in [*R["seeds"], 777]]
    sub = [x for f in S["controls"] for x in S["controls"][f]["size"][:6]] + S["controls"]["VEP"]["wide"][:10]; sub = {a: b for a, b in sub}
    H = run(tasks, 3); acc = lambda t, s: {l: 100 * H[(t, s)]["P"][(P.source == l).to_numpy()].mean() for l in lab}  # noqa: E731
    Y = np.stack([np.stack([H[("FULL", s)]["P"] - H[(f"no_{k}", s)]["P"] for s in R["seeds"]], 1) for k in N6], 1); B = boot2(Y, Z.comps(P, ["TSS", "body", "L2G", "cS2G"]), {l: (P.source == l).to_numpy() for l in lab})
    sh = {"PQTL": lab[0], "EQTL": lab[1], "SQTL": lab[2], "VEP": lab[3]}; part = {(a, sh[b]) for a in ("PQTL", "EQTL", "SQTL") for b in ("PQTL", "EQTL", "SQTL") if a != b} | {("VEP", "coding_ind"), ("VEP", "burden"), ("DIST", "coding_own")}; dj = [(k, l) for k in N6 for l in lab if sh.get(k) != l and (k, l) not in part]
    v = lambda w, k, l: B[l][w][..., N6.index(k)]; c = {}  # noqa: E731
    for nm, keep in {"S_all": N6, "S_without_PQTL": N6[1:], "S_without_EQTL": ["PQTL", *N6[2:]], "S_without_SQTL": [k for k in N6 if k != "SQTL"], "S_without_VEP": [k for k in N6 if k != "VEP"], "S_sharing_families_only": N6[:4], "S_sharing_families_only_without_PQTL": N6[1:4]}.items():
        z = [np.mean([v(w, k, sh[k]) for k in keep if k in sh], 0) - np.mean([v(w, k, l) for k, l in dj if k in keep], 0) for w in (0, 1)]; c[nm] = {"est": float(z[0]), "ci95": Z.q95(z[1])}
    for k in sh:
        z = [v(w, k, sh[k]) - np.mean([v(w, a, l) for a, l in dj if a == k], 0) for w in (0, 1)]; c[f"excess_{k}"] = {"est": float(z[0]), "ci95": Z.q95(z[1])}
    U = R["UKB"]; res = {"contrasts": c, "max_abs_diff_pp": max(abs(c[k]["est"] - U["contrasts"][k]["est"]) for k in c), "cells_max_abs_diff_pp": float(max(abs(v(0, k, l) - U["cells"][f"{k}|{l}"]["drop_pp"]) for k in N6 for l in lab)),
           "ci_max_diff_in_half_widths": max(max(abs(a - b) for a, b in zip(c[k]["ci95"], U["contrasts"][k]["ci95"])) / ((U["contrasts"][k]["ci95"][1] - U["contrasts"][k]["ci95"][0]) / 2) for k in c)}
    m = {k: (e["est"] >= 2 and e["ci95"][0] > 0) for k, e in U["contrasts"].items()}; ok3 = [k for k in ("EQTL", "SQTL", "VEP") if m[f"excess_{k}"] and m[f"dd_{k}"]]; pq = m["excess_PQTL"] and m["dd_PQTL"]; base = U["contrasts"]["S"]["ci95"][0] > 0 and m["W3"]
    res["verdict"] = "general rule supported" if base and len(ok3) >= 2 and m["additive_shared"] else "not separable from label sensitivity" if base and sum(m[f"excess_{k}"] for k in ("EQTL", "SQTL", "VEP")) >= 2 else "partly general" if pq and len(ok3) == 1 else "specific to pQTL" if pq and not ok3 else "not supported"
    w = c["S_without_PQTL"]; res["without_pQTL"] = "holds without pQTL" if w["ci95"][0] > 0 and w["est"] >= 2 else "detectable but below 2 pp without pQTL" if w["ci95"][0] > 0 else "not shown without pQTL"
    # matched sets: own enumeration with numpy ranks; controls: own refits of a subset, p-values recomputed from the stored picks of every control
    T_ = Z.TR[Z.FEATS]; rk = np.corrcoef(T_.rank().to_numpy().T); ms = (T_.to_numpy() == 0).mean(0); bst = xgb.train(dict(Z.PAR, seed=777), xgb.DMatrix(Xt, label=y), Z.NR); g = bst.get_score(importance_type="total_gain"); gn = np.array([g.get(f"f{i}", 0.0) for i in range(len(Z.FEATS))]); gn /= gn.sum(); res["matched_counts"] = {}
    pp = lambda s: (ms[s].mean(), gn[s].sum(), np.mean([abs(rk[a, b]) for a, b in itertools.combinations(s, 2)]))  # noqa: E731
    for k in sh:
        f0 = pp([ix[f] for f in fam[k]]); n = [0, 0]
        for s in itertools.combinations([i for f, i in ix.items() if f not in fam[k]], 4):
            q = pp(list(s)); n[0] += abs(q[0] - f0[0]) <= .1 and .5 <= q[1] / f0[1] <= 2 and abs(q[2] - f0[2]) <= .15; n[1] += abs(q[0] - f0[0]) <= .2 and 1 / 3 <= q[1] / f0[1] <= 3 and abs(q[2] - f0[2]) <= .25
        res["matched_counts"][k] = [int(n[0]), int(n[1])]
    res["matched_counts_match"] = all(res["matched_counts"][k] == [U["controls"][k]["n_tight"], U["controls"][k]["n_wide"]] for k in sh)
    for t, s in sub.items():
        put(t, s)
    H2 = run([(t, 777) for t in sub], 3); hz = np.load(D / "hits.npz"); hs = {(a, b): i for i, (a, b) in enumerate(zip(hz["sl"][hz["code"]], hz["gene"]))}; hc = {s: i for i, s in enumerate(hz["sl"])}; hp = np.array([hs.get(k, -1) for k in zip(P.sl, P.called)]); hcd = P.sl.map(hc).to_numpy()
    def stored(t):
        h = hz[f"{t}|777"]; n = np.bincount(hz["code"][h], minlength=len(hz["sl"])); return np.where(hp >= 0, np.isin(hp, h), False) / n[hcd]
    res["control_refits_identical"] = all(np.allclose(H2[(t, 777)]["P"], stored(t)) for t in sub); res["p"] = {}
    for k, l in sh.items():
        q = (P.source == l).to_numpy(); real = acc("FULL", 777)[l] - acc(f"no_{k}", 777)[l]; res["p"][k] = {nm: (1 + sum(100 * (H[("FULL", 777)]["P"][q].mean() - stored(t)[q].mean()) >= real - 1e-9 for t, _ in S["controls"][k][nm])) / (1 + len(S["controls"][k][nm])) for nm in ("wide", "size")}
    res["p_match"] = all(abs(res["p"][k][nm] - U["controls"][k][nm]["p"]) < 1e-12 for k in sh for nm in ("wide", "size"))
    res["all_match"] = bool(res["max_abs_diff_pp"] < 1e-9 and res["cells_max_abs_diff_pp"] < 1e-9 and res["ci_max_diff_in_half_widths"] < 0.25 and res["verdict"] == U["ensemble_verdict"] and res["without_pQTL"] == U["without_pQTL"] and res["matched_counts_match"] and res["control_refits_identical"] and res["p_match"])
    return res, D / "verify.json"


def raw_reference(u):
    """Burden and CRISPRi single-call rows rebuilt from source: frozen gene-trait burden pairs joined on the locus trait; K562 element-gene pairs (positive and
    expression decrease) joined on credible-set variant positions. The stored call columns are used only to report agreement."""
    L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["efo", "studyLocusId", "chrom", "candidates", "nearest1", "nearest_body", "call_burden", "call_crispri"]).reset_index(names="i")
    e = L[["i", "efo", "studyLocusId", "chrom", "candidates"]].explode("candidates").rename(columns={"candidates": "g"})
    b = e.merge(pd.read_parquet(REPO / "results/v102/burden_pairs_corrected.parquet").drop_duplicates(), left_on=["efo", "g"], right_on=["diseaseId", "geneId"])[["i", "g"]].assign(lab="burden")
    from v100_10_b1_benchmarks import genes_pc
    from v101_01_coverage import CRISPR
    k = pd.read_csv(CRISPR, sep="\t"); k = k[k.is_positive.astype(str).str.upper().eq("TRUE") & (k.effect_size < 0)]; n_pos = len(k)
    k["g"] = k.gene_symbol.map(genes_pc().drop_duplicates("symbol").set_index("symbol").gene); k["c"] = k.enhancer_chrom.str.replace("chr", "", regex=False); k = k.dropna(subset=["g"]); hit = []
    want = pa_array(sorted(set(L.studyLocusId)))
    for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))):
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "chromosome", "locus"], filter=pc.field("studyLocusId").isin(want)).to_pandas()
        for sl, c, lo in zip(t.studyLocusId, t.chromosome.astype(str), t.locus):
            q = k[k.c == c]
            if len(q) and lo is not None:
                v = np.array([int(x["variantId"].split("_")[1]) for x in lo]); m = ((v[:, None] >= q.enhancer_start.to_numpy()) & (v[:, None] <= q.enhancer_end.to_numpy())).any(0); hit += [(sl, g) for g in set(q.g[m])]
    c = e.merge(pd.DataFrame(hit, columns=["studyLocusId", "g"]).drop_duplicates(), on=["studyLocusId", "g"])[["i", "g"]].assign(lab="crispri")
    z = pd.concat([b, c]).groupby(["lab", "i"]).g.agg(lambda x: sorted(set(x))); z = z[z.str.len() == 1].str[0].rename("called").reset_index(); agree = {}
    for l in ("burden", "crispri"):
        o = L[L[f"call_{l}"].str.len() == 1].set_index("i")[f"call_{l}"].str[0].to_dict(); agree[l] = o == z[z.lab == l].set_index("i").called.to_dict()
    z = z.merge(L[["i", "studyLocusId", "chrom", "candidates"]], on="i"); z["body"] = Z.lst(L.set_index("i").nearest_body.loc[z.i]).to_numpy(); z["tss"] = Z.lst(L.set_index("i").nearest1.loc[z.i]).to_numpy()
    return z.assign(u=u, sl=z.studyLocusId, chrom=z.chrom.astype(str), cand=Z.lst(z.candidates)), agree, n_pos


def ref():
    """Third reference (burden + CRISPRi) of Amendment 24, recomputed. Picks of the swap models come from hits.npz; a subset is refitted natively here (never
    checked before: NONE and AB). FULL and NOQTL (all 12 QTL features removed) are fitted here for the 20 seeds, scored on these rows only (descriptive)."""
    R = json.load(open(OUT / "swap.json")); sd = R["seeds"]; parts = [raw_reference(u) for u in ("UKB", "FinnGen")]; P = pd.concat([x[0] for x in parts], ignore_index=True)
    res = {"labels_rebuilt_identical": {u: x[1] for u, x in zip(("UKB", "FinnGen"), parts)}, "crispri_positive_pairs": parts[0][2], "rows": {f"{u}|{l}": int(((P.u == u) & (P.lab == l)).sum()) for u in ("UKB", "FinnGen") for l in ("burden", "crispri")}}; print(res, flush=True)
    h = np.load(OUT / "hits.npz"); code, sln = h["code"], h["sl"]; at = pd.Series(np.arange(len(code)), index=pd.MultiIndex.from_arrays([sln[code], h["gene"]])); pos = at.reindex(pd.MultiIndex.from_arrays([P.sl, P.called])).fillna(-1).astype(int).to_numpy(); cd = pd.Series(np.arange(len(sln)), index=sln).loc[P.sl].to_numpy()
    def stored(k):
        t = np.zeros(len(code), bool); t[h[k]] = True; return np.where(pos >= 0, t[np.maximum(pos, 0)], False) / np.bincount(code[h[k]], minlength=len(sln))[cd]
    Y = {(m, a): np.stack([stored(f"{'pqtl' if (m == 'pqtl_matched' and a == 'NONE') else m}|{a}|{s}") for s in sd], 1) for m in ("sqtl", "eqtl", "pqtl", "pqtl_matched") for a in ("A", "B", "AB", "NONE")}
    # native fits on the reference loci only
    one = P.drop_duplicates("sl"); c = one[["sl", "chrom", "cand"]].explode("cand").rename(columns={"sl": "studyLocusId", "cand": "geneId"}); fl = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))), format="parquet")
    get = lambda s, col: fl.to_table(columns=["studyLocusId", "geneId", *col], filter=pc.field("studyLocusId").isin(sorted(s)) & (pc.field("isProteinCoding") == 1)).to_pandas()  # noqa: E731
    F = get(set(one.sl), Z.FEATS); allg = F[["studyLocusId", "geneId"]].copy(); F = F.merge(c, on=["studyLocusId", "geneId"], validate="one_to_one"); tk = Z.TR[["studyLocusId", "geneId"]]; tg = get(set(tk.studyLocusId), []); cc, nm = pd.factorize(F.studyLocusId)
    ix = pd.Series(np.arange(len(F)), index=pd.MultiIndex.from_arrays([F.studyLocusId, F.geneId])); who = {"r": (ix.reindex(pd.MultiIndex.from_arrays([P.sl, P.called])).fillna(-1).astype(int).to_numpy(), pd.Series(np.arange(len(nm)), index=nm).loc[P.sl].to_numpy())}
    y, cht, ch = Z.TR.goldStandardSet.to_numpy(), Z.TR.chrom.to_numpy(str), F.chrom.to_numpy(str); C = pd.read_parquet(OUT / "coloc_max.parquet"); put = lambda t, a, b: G.__setitem__(t, (a.astype(np.float32), b.astype(np.float32), y, cht, ch, cc, len(nm), who))  # noqa: E731
    noq = [f for f in Z.FEATS if "Qtl" not in f]; put("FULL", Z.TR[Z.FEATS].to_numpy(), F[Z.FEATS].to_numpy()); put("NOQTL", Z.TR[noq].to_numpy(), F[noq].to_numpy()); chk = []
    for m in ("sqtl", "eqtl", "pqtl"):
        base = [f for f in Z.FEATS if not f.startswith(PRE[m])]; nw = [PRE[m] + x for x in ("ColocClppMaximum", "ColocClppMaximumNeighbourhood", "ColocH4Maximum", "ColocH4MaximumNeighbourhood")]; put(f"{m}|NONE", Z.TR[base].to_numpy(), F[base].to_numpy()); q = C[C.kind == m]
        put(f"{m}|AB", np.hstack([Z.TR[base].to_numpy(), tk.merge(four(tg, q, PRE[m]), how="left", on=["studyLocusId", "geneId"])[nw].to_numpy()]), np.hstack([F[base].to_numpy(), F[["studyLocusId", "geneId"]].merge(four(allg, q, PRE[m]), how="left", on=["studyLocusId", "geneId"])[nw].to_numpy()])); chk += [(f"{m}|NONE", s) for s in sd[:3]] + [(f"{m}|AB", s) for s in sd[:3]]
    H = run([(t, s) for t in ("FULL", "NOQTL") for s in sd] + chk); res["native_refits_of_NONE_and_AB_identical"] = {f"{t}|{s}": bool(np.allclose(H[(t, s)]["r"], stored(f"{t}|{s}"))) for t, s in chk}
    for t in ("FULL", "NOQTL"):
        Y[("all_qtl", t)] = np.stack([H[(t, s)]["r"] for s in sd], 1)
    con = [(m, a, b) for m in ("sqtl", "eqtl", "pqtl", "pqtl_matched") for a, b in (("A", "B"), ("A", "NONE"), ("B", "NONE"), ("AB", "NONE"))] + [("all_qtl", "FULL", "NOQTL")]; D = np.stack([Y[(m, a)] - Y[(m, b)] for m, a, b in con], 1); worst = [0.0, 0.0]
    for u in ("UKB", "FinnGen"):
        k = (P.u == u).to_numpy(); q = P[k].reset_index(drop=True); cl = Z.comps(q, ["body", "tss"]); cells = {"R": np.ones(len(q), bool), "R_burden": (q.lab == "burden").to_numpy(), "R_crispri": (q.lab == "crispri").to_numpy()}; B = boot2(D[k], cl, cells, seed=27182); res[u] = {}
        for c_, m_ in cells.items():
            res[u][c_] = {"n": int(m_.sum()), "clusters": int(len(np.unique(cl[m_]))), "accuracy": {f"{m}|{a}": float(100 * Y[(m, a)][k][m_].mean()) for m, a in Y}, "mean_share_of_rows_with_changed_credit_per_seed_pct": {f"{m}:{a}-{b}": float(100 * (np.abs(D[k][m_, j]) > 1e-12).mean()) for j, (m, a, b) in enumerate(con)}, "contrasts": {f"{m}:{a}-{b}": {"est": float(B[c_][0][j]), "ci95": Z.q95(B[c_][1][:, j])} for j, (m, a, b) in enumerate(con)}}
            for m, a, b in con[:-1]:
                e, t = res[u][c_]["contrasts"][f"{m}:{a}-{b}"], R["designs"][m][u]["all_rows"]["contrasts"].get(f"{c_}:{a}-{b}")
                if t:
                    hw = (t["ci95"][1] - t["ci95"][0]) / 2; worst = [max(worst[0], abs(e["est"] - t["est"])), max(worst[1], max(abs(x - z) for x, z in zip(e["ci95"], t["ci95"])))]; e["main_run"] = t
    res.update(max_abs_diff_pp=worst[0], ci_endpoint_max_diff_pp=worst[1]); res["all_match"] = bool(worst[0] < 1e-9 and worst[1] < 0.5 and all(res["native_refits_of_NONE_and_AB_identical"].values()) and all(v for d in res["labels_rebuilt_identical"].values() for v in d.values()))
    full = json.load(open(OUT / "verify.json")); full["third_reference"] = res; json.dump(full, open(OUT / "verify.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k not in ("UKB", "FinnGen")}), flush=True); return res


if __name__ == "__main__":
    if sys.argv[-1] == "ref":
        r = ref(); print("VERIFIED" if r["all_match"] else "VERIFICATION FAILED", flush=True); raise SystemExit(0 if r["all_match"] else 1)
    r, f = {"swap": swap, "inf": inf}[sys.argv[sys.argv.index("--exp") + 1]](); json.dump(r, open(f, "w"), indent=1, default=float); print("VERIFIED" if r["all_match"] else "VERIFICATION FAILED", flush=True); raise SystemExit(0 if r["all_match"] else 1)
