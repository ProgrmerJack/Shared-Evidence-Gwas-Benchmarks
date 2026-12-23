"""v128_03 — evidence sharing in a third method, FLAMES (analysis notes, Amendment 35). The authors' released chromosome-held-out models score our labelled loci; one evidence family
is removed at scoring by setting its inputs to 0, the value FLAMES itself gives to missing evidence. Contrasts, decision rule and bootstrap are those of v122_02 (cS2G).
Negative control: ENCODE-rE2G (top gene by rE2G score, nearest gene body where it has none), which reads no QTL. Modes: --counts (no correctness), --dry (random called
genes), default = registered run. Writes results/v128_third_method/{matrix.json, rows.parquet}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v128_third_method/ (F44); amendments named in its code: Amendment 35.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v122_second_method, v123_swap_2612, v124_crispr_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v128_third_method/v128_03_matrix.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v128/v128_03_matrix.py
End of reproduction notes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

DRY, COUNTS = "--dry" in sys.argv, "--counts" in sys.argv
warnings.filterwarnings("ignore"); REPO = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "code/2_evidence_sharing/v122_second_method"), str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits")]
import v128_01_inputs as I  # noqa: E402
import v122_02_matrix as C  # noqa: E402

T, OUT = C.T, I.G.OUT
NAMES = {"EQTL_GTEX": "EQTL_GTEX", "EQTLGEN": "EQTL_EQTLGEN", "EQTL_CATALOGUE": "EQTL_CATALOGUE", "RQTL_CATALOGUE": "RQTL_CATALOGUE", "CODING": "CODING", "REGULATORY": "REGULATORY", "MAGMA": "MAGMA", "DISTANCE": "DISTANCE"}
FAM = list(NAMES.values()); QTLF = ("EQTL_GTEX", "EQTL_EQTLGEN", "EQTL_CATALOGUE", "RQTL_CATALOGUE"); QTLL = ("eqtl_gtex", "eqtl_other", "sqtl_coloc", "pqtl_coloc")
LABELS = [*QTLL, "coding_own", "coding_ind", "burden", "crispri", "metabolite"]; NONQTL = ("coding_ind", "burden", "crispri", "metabolite")  # crispri = old K562 and new screens together
VALID = ("EQTL_GTEX", "EQTL_EQTLGEN", "EQTL_CATALOGUE", "RQTL_CATALOGUE", "CODING", "REGULATORY")  # families whose complete absence occurs among the training loci; MAGMA (1%) and DISTANCE (0%) are shown but enter no contrast
THIN = ("crispri", "metabolite")  # labels too small to carry a double difference
SHARED = {("EQTL_GTEX", "eqtl_gtex"), ("CODING", "coding_own")}
PARTLY = {(f, l) for f in QTLF for l in QTLL if (f, l) not in SHARED} | {("CODING", "coding_ind"), ("CODING", "burden"), ("REGULATORY", "crispri"), ("DISTANCE", "coding_own")}


def contrasts(d, labels):
    """v122 contrasts over the VALID families. dd compares with a family only through a common label that is not THIN; the v122 form (any common label) is kept as dd_v122form."""
    m = lambda c: np.mean([d[k] for k in c], axis=0); dj = {f: [l for l in labels if C.cls(f, l) == "DISJOINT"] for f in VALID}; out = {"S": m(sorted(SHARED)) - m([(f, l) for f in VALID for l in dj[f]])}  # noqa: E731
    for f, l in sorted(SHARED):
        out[f"excess_{f}"] = d[(f, l)] - m([(f, k) for k in dj[f]])
        for nm, ban in (("dd", THIN), ("dd_v122form", ())):
            o = {g: [k for k in dj[f] if k in dj[g] and k not in ban] for g in VALID if g != f and l in dj[g]}; o = {g: v for g, v in o.items() if v}
            out[f"{nm}_{f}"] = out[f"excess_{f}"] - np.mean([d[(g, l)] - m([(g, k) for k in v]) for g, v in o.items()], axis=0)
    q = [x for x in dj["EQTL_GTEX"] if x != "coding_own"]; out["excess_EQTL_GTEX_against_labels_without_coding_own"] = d[("EQTL_GTEX", "eqtl_gtex")] - m([("EQTL_GTEX", k) for k in q]); out["GTEX_same_data_minus_same_kind"] = d[("EQTL_GTEX", "eqtl_gtex")] - d[("EQTL_GTEX", "eqtl_other")]
    return out


def verdict(r):
    """Word of v122 plus a note when the GTEx interval is too wide to say no."""
    w = dict(r["decision"]); e = r["total"]["contrasts"]["excess_EQTL_GTEX"]["ci95"]; w["gtex_undecided"] = bool("EQTL_GTEX" not in w["families_that_pass"] and e[0] <= C.MATERIAL <= e[1]); return w


def set_word(w):
    return {"holds": "holds in all three methods tested", "holds in part": "holds in two of three methods tested, in part in the third", "does not hold": "holds in two of three methods tested, not in the third"}[w]


def control_word(x):
    lo, hi = x["ci95"]
    return "control fails: a method without QTL evidence also gains on eQTL labels" if x["est"] >= C.MATERIAL and lo > 0 else "control behaves as expected: no extra lead on eQTL labels" if hi < C.MATERIAL else "control undecided"


def configure():
    C.FAM, C.LABELS, C.SHARED, C.PARTLY, C.contrasts = FAM, LABELS, SHARED, PARTLY, contrasts


def flames_table():
    A = pd.read_parquet(OUT / "genes.parquet"); A["locus_"] = A.sl + "|" + A.efo; inp = json.load(open(OUT / "inputs.json")); A["chrom"] = A.chrom.astype(int)
    A["CADD_sum"] = np.where((A.VEP_sum > .02) & (A.pip_in_gene > 0), np.exp(inp["cadd_fit"][1] + inp["cadd_fit"][0] * np.log(A.VEP_sum.clip(lower=1e-9))), 0.0)
    for f in [x[4:] for x in I.FEATS if x.startswith("rel_")]:
        if "distance" in f:
            g = A.groupby("locus_")[f]; hi, lo = g.transform("max"), g.transform("min"); A["rel_" + f] = np.where(hi == lo, 1.0, (hi - A[f]) / (hi - lo).where(hi > lo, 1))
        else:
            A["rel_" + f] = I.rel(A[f].to_numpy(float), A.locus_)
    return A


def picks(A, s, cand):
    """{locus|trait: sorted top candidate genes}; FLAMES always answers when a candidate gene is in its table."""
    k = np.fromiter((g in cand[l] for l, g in zip(A.locus_, A.ensg)), bool, len(A)); d = pd.DataFrame({"l": A.locus_[k].to_numpy(), "g": A.ensg[k].to_numpy(), "s": s[k]}); d = d[d.s == d.groupby("l").s.transform("max")]; return d.groupby("l").g.agg(sorted).to_dict()


def rows():
    """Frozen v122 rows of the traits with MAGMA output, the new CRISPRi labels and the metabolite labels; protein GWAS loci have no MAGMA output and cannot be scored."""
    R = pd.read_parquet(REPO / "results/v122_second_method/rows.parquet", columns=["u", "i", "source", "called", "studyLocusId", "pick_body", "pick_TSS", "pick_L2G"]); R = R[R.source != "eqtl_union"]; o = []
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["efo", "candidates"]); q = R[R.u == u].copy(); q["efo"] = L.efo.to_numpy()[q.i]; q["cands"] = [list(x) for x in L.candidates.iloc[q.i]]; o.append(q)
    c = pd.read_parquet(REPO / "results/v124_crispr_labels/labels.parquet"); o.append(pd.DataFrame({"u": np.where(c.universe == "FinnGen", "FinnGen", "UKB"), "i": -1, "source": "crispri", "called": c.gene, "studyLocusId": c.studyLocusId, "pick_body": [sorted(x) for x in c.nearest_body], "pick_TSS": [sorted(x) for x in c.nearest1], "pick_L2G": [[] for _ in range(len(c))], "efo": c.efo, "cands": [list(x) for x in c.candidates]}))
    P = pd.concat(o, ignore_index=True); P["locus_"] = P.studyLocusId + "|" + P.efo; return P.drop_duplicates(["u", "locus_", "source", "called"]).reset_index(drop=True)


def re2g(P):
    """ENCODE-rE2G score per gene (Open Targets 26.12 feature e2gMean, credible sets matched in v123); top candidate, or no call."""
    m = pd.read_parquet(REPO / "results/v123_swap_2612/map.parquet").dropna().set_index("studyLocusId").cs26; ids = m.reindex(P.studyLocusId.unique()).dropna(); inv = dict(zip(ids, ids.index)); o = []
    for f in sorted((REPO / "Data/ot_26_12/l2g_feature_matrix").glob("*.parquet")):
        o.append(ds.dataset(f, format="parquet").to_table(columns=["credibleSetId", "geneId", "e2gMean"], filter=pc.field("credibleSetId").isin(sorted(inv)) & (pc.field("isProteinCoding") == 1) & (pc.field("e2gMean") > 0)).to_pandas())
    d = pd.concat(o); d["s"] = d.credibleSetId.map(inv); d = {k: dict(zip(g.geneId, g.e2gMean)) for k, g in d.groupby("s")}; out = []
    for s, c in zip(P.studyLocusId, P.cands):
        v = {g: x for g, x in d.get(s, {}).items() if g in set(c)}; mx = max(v.values()) if v else 0; out.append(sorted(g for g, x in v.items() if x == mx) if v else [])
    return out


def advantage(Q, methods, labels):
    """Lead over nearest gene body on GTEx eQTL labels minus the mean lead on labels without QTL evidence, per method (pp)."""
    Y = {m: C.credit(Q[f"pick_{m}"], Q.called) for m in (*methods, "body")}; cell = Q.source.map({l: i for i, l in enumerate(labels)}).to_numpy(); cl = T.clusters(Q, ["TSS", "body", "FULL"]); A = np.column_stack([Y[m] - Y["body"] for m in methods]); R = T.boot_means(A, cell, len(labels), cl, C.N_BOOT, C.BSEED + 7); pt = np.array([A[cell == i].mean(0) for i in range(len(labels))]); e = labels.index("eqtl_gtex"); o = [labels.index(l) for l in labels if l in NONQTL]; out = {}
    for j, m in enumerate(methods):
        out[m] = {"on_eqtl_gtex": {"est": 100 * pt[e, j], "ci95": T.ci(100 * R[:, e, j])}, "on_non_qtl_labels": {"est": 100 * pt[o, j].mean(), "ci95": T.ci(100 * R[:, o, j].mean(1))}, "difference": {"est": 100 * (pt[e, j] - pt[o, j].mean()), "ci95": T.ci(100 * (R[:, e, j] - R[:, o, j].mean(1)))}, "by_label": {l: {"est": 100 * pt[i, j], "ci95": T.ci(100 * R[:, i, j])} for i, l in enumerate(labels)}}
    return out


def main():
    configure(); chk = [json.load(open(OUT / "inputs.json"))["gate"]["passes"], json.load(open(OUT / "annotate_check.json"))["passes"]]
    if not all(chk):
        raise SystemExit("gate not passed")
    T.require_frozen("matrix", None); out = Path(os.environ["V128_DRY_OUT"]) if DRY else OUT; out.mkdir(parents=True, exist_ok=True)
    if not (DRY or COUNTS):
        fz = json.load(open(REPO / "docs/frozen_inputs/frozen_inputs_v128.json"))
        for p, h in fz["sha256"].items():
            if hashlib.sha256((REPO / p).read_bytes()).hexdigest() != h:
                raise SystemExit(f"HOLD: {p} differs from its registered hash")
    A = flames_table(); P = rows(); tot = P.groupby(["u", "source"]).size(); P = P[P.locus_.isin(set(A.locus_))].reset_index(drop=True); cand = {}
    for l, c in zip(P.locus_, P.cands):
        cand.setdefault(l, set()).update(c)
    A = A[A.locus_.isin(cand)].reset_index(drop=True); pk = {"FULL": picks(A, I.score(A), cand)}; zero = {**{NAMES[f]: v for f, v in I.FAMILIES.items()}, "NO_QTL": [c for f in ("EQTL_GTEX", "EQTL_CATALOGUE", "RQTL_CATALOGUE", "EQTLGEN") for c in I.FAMILIES[f]]}
    for f, cols in zero.items():
        x = A.copy(); x[cols] = 0.0; pk[f] = picks(x, I.score(x), cand)
    for a, d in pk.items():
        P[f"pick_{a}"] = [d.get(l, []) for l in P.locus_]
    P["pick_rE2G"] = re2g(P); P["rE2G_answers"] = P.pick_rE2G.str.len() > 0; P["pick_rE2G"] = [r if r else b for r, b in zip(P.pick_rE2G, P.pick_body)]; P = P[P.pick_FULL.str.len() > 0].reset_index(drop=True)
    if DRY:
        r = np.random.default_rng(3); P["called"] = [c[r.integers(len(c))] for c in P.cands]
    if COUNTS:
        o = {"rows_all_traits": {f"{u}|{l}": int(n) for (u, l), n in tot.items()}, "scored": {}}
        for u in ("UKB", "FinnGen"):
            q = P[P.u == u].reset_index(drop=True); cl = T.clusters(q, ["TSS", "body", "FULL"])
            for l in LABELS:
                k = (q.source == l).to_numpy()
                if k.sum():
                    z = np.unique(cl[k], return_counts=True)[1]; o["scored"][f"{u}|{l}"] = {"rows": int(k.sum()), "gene_clusters": len(z), "effective_clusters": round(float(k.sum() ** 2 / (z ** 2).sum()), 1), "rE2G_answers_pct": round(100 * float(q.rE2G_answers[k].mean()), 1), "top_gene_changes_pct": {f: round(100 * float(np.mean([a != b for a, b in zip(q[f"pick_{f}"][k], q.pick_FULL[k])])), 1) for f in (*FAM, "NO_QTL")}}
                    print(u, l, json.dumps(o["scored"][f"{u}|{l}"]), flush=True)
        json.dump(o, open(OUT / "counts.json", "w"), indent=1); return
    res = {"dry": DRY, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "classes": {f"{f}|{l}": C.cls(f, l) for f in FAM for l in LABELS}}
    for u in ("UKB", "FinnGen"):
        q = P[P.u == u]; n = q.source.value_counts(); ls = [l for l in LABELS if n.get(l, 0) >= 10]; q = q[q.source.isin(ls)].reset_index(drop=True)
        if not {"eqtl_gtex", "coding_own", "coding_ind"} <= set(ls):
            continue
        res[u] = C.analyse(q, ["FULL", *FAM], ls); res[u]["labels"] = ls; res[u]["advantage_over_body"] = advantage(q, ["FULL", "NO_QTL", "EQTL_GTEX", "rE2G", "TSS"], ls); k = q.source.isin(NONQTL) | (q.source == "eqtl_gtex"); res[u]["labels_without_enough_rows"] = {l: int(n.get(l, 0)) for l in LABELS if l not in ls}
    for u in [k for k in ("UKB", "FinnGen") if k in res]:
        res[u]["verdict"] = verdict(res[u]); res[u]["control_rE2G"] = control_word(res[u]["advantage_over_body"]["rE2G"]["difference"])
    w = res["UKB"]["decision"]["word"]; res["FLAMES_word_UKB"] = w; res["set_word"] = set_word(w); json.dump(res, open(out / "matrix.json", "w"), indent=1, default=float); P.drop(columns="cands").to_parquet(out / "rows.parquet", index=False); print("finished (dry)" if DRY else json.dumps({"FLAMES": res["UKB"]["verdict"], "set": res["set_word"], "control": res["UKB"]["control_rE2G"]}), flush=True)


if __name__ == "__main__":
    main()
