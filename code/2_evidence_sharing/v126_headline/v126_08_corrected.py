"""v126_08 — corrections to Amendment 33 asked for by the code review, fixed before any outcome was read (Note 33a). The registered scripts and their output are not changed.
(1) A study counts as a protein assay only if it measures a named protein, and then it is left out on BOTH sides (the registered flag took lipids, cell counts and creatinine
too, and only from the QTL side). (2) cS2G: silence scores 0, so on random labels the gain is positive where the GTEx strategy is the only one that answers; that expectation,
(answers with GTEx - answers without) / candidates, is subtracted row by row; a second version keeps only loci where both versions answer. (3) Opportunity is matched by kind.
Modes: --labels (writes corrected/labels.parquet, gtex_link.parquet, counts), --null (random candidates as called genes: no label used), default = corrected run.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v122_second_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_08_corrected.py --labels  (logged runtime 91 s, logs/v126/v126_08_labels.log)
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_08_corrected.py --null  (logged runtime 2 min, logs/v126/v126_08_null.log)
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_08_corrected.py  (logged runtime 34 s, logs/v126/v126_08_run.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_08_corrected.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v126_headline"; NEW = OUT / "corrected"
sys.path[:0] = [str(REPO / p) for p in ("code/2_evidence_sharing/v126_headline", "code/2_evidence_sharing/v108_v119_l2g_refits", "code/2_evidence_sharing/v122_second_method", "code/1_core/v105_v117_frozen_label_tests", "code/1_core/v100_v104_corrected_pipeline")]
import v126_03_headline as H  # noqa: E402

PAPERS = set("36349687 21873549 24578125 27329260 28887542 30206230 34002480 34260947 34542150 35028426 35396452 35446786 35459240 36792583 37286573 37352370 37859345 37989062 38116117 38714679 38815977 39013416 39067062 39251807 39747951".split())
NAMED = re.compile(r"protein level|protein quantitative|^levels? of protein|\(X\d+\.\d+\)|cystatin|alkaline phosphatase|(?:amino|glutamyl ?)transferase|apolipoprotein|c-reactive protein|thyroid.stimulating hormone|thyrotropin|fibrinogen|amylase|\blipase\b|creatine kinase|lactate dehydrogenase|sex hormone.binding|prostate.specific antigen|ferritin|transferrin(?! sat)|\balbumin\b(?!.*(?:creatinine|globulin))|\bIg[AGME]\b|tau protein|alpha.?1.?(?:anti|glyco|feto)|troponin|natriuretic|insulin-like growth factor|interleukin|adiponectin|leptin|uromodulin", re.I)
NOT = re.compile(r"metabolite level|non-albumin|response to", re.I); UKB_CONTROLS = {"33649486"}  # keratoconus study with UK Biobank controls, cohorts field silent
QTL3 = list(H.SH); REFL = list(H.REF); SETS = ("strict_clean", "wide_clean", "strict", "wide")


def make_labels():
    NEW.mkdir(exist_ok=True); R = pd.read_parquet(OUT / "labels.parquet"); U = pd.read_parquet(OUT / "universe.parquet", columns=["studyLocusId", "efo", "trait"]).drop_duplicates(["studyLocusId", "efo"]); R = R.merge(U, on=["studyLocusId", "efo"], how="left", validate="many_to_one"); t = R.trait.astype(str)
    R["use"] = ~((R.pubmedId.isin(PAPERS) | t.str.contains(NAMED)) & ~t.str.contains(NOT)); R.loc[R.pubmedId.isin(UKB_CONTROLS), "biobank"] = "known"; R.to_parquet(NEW / "labels.parquet", index=False)
    import v122_03_verify as C2
    one = R.drop_duplicates("studyLocusId"); x = C2.links(sorted(one.studyLocusId)); c = one[["studyLocusId", "candidates"]].explode("candidates").set_axis(["sl", "g"], axis=1); k = C2.picks(x, {s: w if s == "GTeX_Finemapped" else 0 for s, w in C2.S7.items()}, c).to_dict(); pd.DataFrame({"studyLocusId": one.studyLocusId, "gtex_link": [s in k for s in one.studyLocusId]}).to_parquet(NEW / "gtex_link.parquet", index=False)
    q = R[R.use]; C = {n: q[m].groupby("label").size().to_dict() for n, m in (("strict_clean", q.strict & (q.biobank == "none")), ("wide_clean", q.biobank == "none"), ("strict", q.strict), ("wide", q.strict | True))}; json.dump(C, open(NEW / "counts.json", "w"), indent=1, default=int); print(json.dumps(C, default=int))


def load():
    """The registered loader on the corrected label table; the fits and cS2G picks cover every labelled locus, so they are reused."""
    for f in ("picks.npz", "fm_flags.parquet", "cs2g.parquet"):
        if not (NEW / f).exists():
            (NEW / f).symlink_to(Path("..") / f)
    H.OUT = NEW; R, Y, S = H.load(); F = pd.read_parquet(OUT / "fm_flags.parquet").groupby("studyLocusId")[["p4", "e4", "s4"]].max() >= 0.8
    for c in F:
        R[c] = R.studyLocusId.map(F[c]).fillna(False).astype(bool)
    R["gtex_link"] = R.studyLocusId.map(pd.read_parquet(NEW / "gtex_link.parquet").set_index("studyLocusId").gtex_link).to_numpy(); return R, Y, S


def matched(R, D, B, lab):
    """Loci with a QTL colocalisation for some candidate; the reference is given the QTL-built labels' share of loci with a pQTL colocalisation. Reference types pooled by row."""
    any_ = R[["p4", "e4", "s4"]].any(axis=1).to_numpy(); p = R.p4.to_numpy(); al = any_ & np.isin(lab, REFL); s = [B.mean(D, any_ & (lab == l)) for l in QTL3]; f = [B.mean(p.astype(float), any_ & (lab == l)) for l in QTL3]
    if min((al & p).sum(), (al & ~p).sum()) < 10:
        return {"reference_rows": [int((al & p).sum()), int((al & ~p).sum())]}
    a, b = B.mean(D, al & p), B.mean(D, al & ~p); o = []
    for i in (0, 1):
        pi = sum(x[i] for x in f) / 300; sh = sum(x[i] for x in s) / 3; r = pi * a[i] + (1 - pi) * b[i]; o.append((sh, r, sh - r))
    return {"reference_rows": [int((al & p).sum()), int((al & ~p).sum())], "share_with_pqtl": float(sum(x[0] for x in f) / 300), **{n: H.est(o[0][j], o[1][j]) for j, n in enumerate(("shared", "non_shared", "overstatement"))}}


def cs2g(R, B, lab, m):
    """GTEx gain minus its random-label expectation, and the version restricted to loci where cS2G answers with and without GTEx."""
    f, r = R.cs_FULL.str.len().to_numpy() > 0, R.cs_noGTEX.str.len().to_numpy() > 0; D = H.credit(R.cs_FULL, R.gene) - H.credit(R.cs_noGTEX, R.gene); E = (f.astype(float) - r) / R.candidates.str.len().to_numpy(); o = {}
    for n, A, k in (("raw", D, f), ("minus_random_label_expectation", D - E, f), ("both_versions_answer", D, f & r)):
        s, t = H.combine(B, A, lab, m & k, {"eqtl_gtex": 1}), H.combine(B, A, lab, m & k, H.REF); o[n] = {"n": {l: int((m & k & (lab == l)).sum()) for l in ("eqtl_gtex", *REFL)}, "by_label": {l: H.est(*B.mean(A, m & k & (lab == l))) for l in np.unique(lab) if (m & k & (lab == l)).sum() >= 10}}
        if s and t:
            o[n].update(shared=H.est(*s), non_shared=H.est(*t), overstatement=H.est(s[0] - t[0], s[1] - t[1])); o[n]["word"] = H.word(o[n]["overstatement"])
    return o


def same_kind(R, Y, B, lab):
    o = {}
    for f, c, l in (("noPQTL", "p4", "pqtl_coloc"), ("noEQTL", "e4", "eqtl_coloc"), ("noSQTL", "s4", "sqtl_coloc")):
        D = Y["FULL"] - Y[f]; k = R[c].to_numpy(); a, b = k & (lab == l), k & np.isin(lab, REFL); o[l] = {"rows": [int(a.sum()), int(b.sum())]}
        if min(a.sum(), b.sum()) >= 10:
            x, y = B.mean(D, a), B.mean(D, b); o[l].update(shared=H.est(*x), non_shared_pooled=H.est(*y), overstatement=H.est(x[0] - y[0], x[1] - y[1]))
    return o


def one_set(R, Y, keep):
    o = {"L2G_and_raw_cS2G": H.block(R, Y, keep), "override": H.override(R, keep), "both_label_types": H.both(R, Y, keep)}; q = R[keep].reset_index(drop=True); y = {a: v[keep] for a, v in Y.items()}; lab = q.label.to_numpy(); B = H.Boot(q.cl.to_numpy()); al = np.ones(len(q), bool)
    o["cS2G"] = cs2g(q, B, lab, al); o["cS2G_loci_with_a_GTEx_link"] = cs2g(q, B, lab, q.gtex_link.to_numpy(bool)); o["L2G_opportunity_matched"] = matched(q, y["FULL"] - y["NOQTL"], B, lab); o["L2G_same_kind_of_QTL"] = same_kind(q, y, B, lab)
    a = o["L2G_and_raw_cS2G"]["L2G"]["all_QTL"].get("word"); b = o["cS2G"]["minus_random_label_expectation"].get("word"); o["words"] = {"L2G": a, "cS2G": b, "cS2G_both_answer": o["cS2G"]["both_versions_answer"].get("word"), "joint": H.joint(a, b) if a and b else None}; return o


def null(n=200):
    """No label used: called genes replaced by random candidates, n draws; how often each word appears, and the mean overstatement."""
    H.N_BOOT = 1000; R, Y, S = load(); out = {}
    for s in ("strict_clean", "wide_clean"):
        m = S[s] & R.label.isin([*QTL3, *REFL, "eqtl_gtex"]).to_numpy(); q = R[m].reset_index(drop=True); lab = q.label.to_numpy(); B = H.Boot(q.cl.to_numpy(), n=1000); al = np.ones(len(q), bool); g = np.random.default_rng(71); w = {k: [] for k in ("L2G", "raw", "minus_random_label_expectation", "both_versions_answer")}
        for _ in range(n):
            q["gene"] = [c[g.integers(len(c))] for c in q.candidates]; c = cs2g(q, B, lab, al); full, red = H.credit(q.en_FULL, q.gene), H.credit(q.en_NOQTL, q.gene); d = full - red; a, b = H.combine(B, d, lab, al, H.SH), H.combine(B, d, lab, al, H.REF); e = H.est(a[0] - b[0], a[1] - b[1]); w["L2G"].append((e["est"], H.word(e)))
            for k in c:
                if "word" in c[k]:
                    w[k].append((c[k]["overstatement"]["est"], c[k]["word"]))
        out[s] = {k: {"draws": len(v), "mean": float(np.mean([x[0] for x in v])), "overstatement_pct": float(100 * np.mean([x[1].startswith("overstatement") for x in v])), "opposite_pct": float(100 * np.mean([x[1] == "opposite" for x in v]))} for k, v in w.items() if v}; print(s, json.dumps(out[s]), flush=True)
    json.dump(out, open(NEW / "null.json", "w"), indent=1)


def main():
    if "--labels" in sys.argv:
        return make_labels()
    if "--null" in sys.argv:
        return null()
    R, Y, S = load(); res = {s: one_set(R, Y, S[s]) for s in SETS}; json.dump(res, open(NEW / "headline.json", "w"), indent=1); R.drop(columns=["candidates", "nearest1", "nearest_body"]).assign(**{f"mean_credit_{m}": v.mean(1) for m, v in Y.items()}).to_parquet(NEW / "rows.parquet", index=False); print("finished", flush=True)


if __name__ == "__main__":
    main()
