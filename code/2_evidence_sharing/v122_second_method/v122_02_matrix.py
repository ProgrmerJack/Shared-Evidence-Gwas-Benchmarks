"""v122_02 — evidence sharing in cS2G (analysis notes, Amendment 29). Each family of constituent strategies is removed, the published weights and normalisation
are kept, and the loss on labels that share its evidence is compared with the loss on labels that do not.
Modes: --counts (no label correctness computed), --dry (random called genes), default = registered run. Writes results/v122_second_method/{matrix.json, rows.parquet}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v122_second_method/ (F41); amendments named in its code: Amendment 29.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v122_second_method/v122_02_matrix.py  (logged runtime 3 min, logs/v122/v122_02_matrix.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v122/v122_02_matrix.py
End of reproduction notes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "2_evidence_sharing/v108_v119_l2g_refits")]
import v113_lib as T  # noqa: E402
from v122_lib import FAMILIES, K, OUT, REPO, W, Locus  # noqa: E402

DRY, COUNTS = "--dry" in sys.argv, "--counts" in sys.argv
LABELS = ["eqtl_gtex", "eqtl_other", "sqtl_coloc", "pqtl_coloc", "coding_own", "coding_ind", "burden", "crispri"]
FAM = list(FAMILIES)
SHARED = {("EQTL_GTEX", "eqtl_gtex"), ("EXON", "coding_own")}
PARTLY = {("EQTL_GTEX", "eqtl_other"), ("EQTL_GTEX", "sqtl_coloc"), ("EQTL_GTEX", "pqtl_coloc"), ("EQTL_EQTLGEN", "eqtl_gtex"), ("EQTL_EQTLGEN", "eqtl_other"),
          ("EQTL_EQTLGEN", "sqtl_coloc"), ("EQTL_EQTLGEN", "pqtl_coloc"), ("EXON", "coding_ind"), ("EXON", "burden"), ("ENHANCER", "crispri")}
N_BOOT, BSEED, DSEED, N_CTL, MATERIAL = (200 if DRY else 4000), 20261260, 20261261, (5 if DRY else 199), 2.0


def cls(f, l):
    return "SHARED" if (f, l) in SHARED else "PARTLY" if (f, l) in PARTLY else "DISJOINT"


def panel(u):
    """Every single-call row of the frozen labels; eQTL labels split by study (v117 calls), sQTL and pQTL as in v114."""
    L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet"); q = pd.read_parquet(REPO / f"results/v114_l2g_matrix/qtl_calls_{u}.parquet").set_index("studyLocusId")
    e = pd.read_parquet(REPO / "results/v117_swap/qtl_calls.parquet"); e = e[e.ty == "eqtl"]; g = {"eqtl_gtex": e[e.proj == "GTEx"], "eqtl_other": e[e.proj != "GTEx"]}; g = {k: v.groupby("sl").gene.agg(set).to_dict() for k, v in g.items()}; P = []
    for l in [*LABELS, "eqtl_union"]:
        if l in g:
            c = [sorted(g[l].get(s, set()) & set(x)) for s, x in zip(L.studyLocusId, L.candidates)]
        elif l == "eqtl_union" or l in ("sqtl_coloc", "pqtl_coloc"):
            c = [list(x) for x in q[{"eqtl_union": "call_eqtl_coloc", "sqtl_coloc": "call_sqtl_coloc", "pqtl_coloc": "call_pqtl_coloc"}[l]].loc[L.studyLocusId]]
        else:
            c = [list(x) for x in L[f"call_{l}"]]
        k = np.array([len(x) == 1 for x in c]); P.append(pd.DataFrame({"u": u, "i": np.nonzero(k)[0], "source": l, "called": [x[0] for x in c if len(x) == 1]}))
    P = pd.concat(P, ignore_index=True); P["studyLocusId"] = L.studyLocusId.to_numpy()[P.i]; P["cands"] = [list(x) for x in L.candidates.iloc[P.i]]
    for n, c in (("body", "nearest_body"), ("TSS", "nearest1"), ("L2G", "l2g_top")):
        P[f"pick_{n}"] = [sorted(x) for x in L[c].iloc[P.i]]
    return P


def credit(picks, called):
    """1/ties if the called gene is among the picks; an abstention (no pick) earns 0."""
    return np.array([(c in p) / len(p) if len(p) else 0.0 for p, c in zip(picks, called)])


def contrasts(d, labels):
    cells = [(f, l) for f in FAM for l in labels]; m = lambda c: np.mean([d[k] for k in c], axis=0); dj = {f: [l for l in labels if cls(f, l) == "DISJOINT"] for f in FAM}  # noqa: E731
    out = {"S": m([c for c in cells if c in SHARED]) - m([c for c in cells if cls(*c) == "DISJOINT"])}
    for f, l in sorted(SHARED):
        out[f"excess_{f}"] = d[(f, l)] - m([(f, k) for k in dj[f]]); o = [g for g in FAM if g != f and l in dj[g] and set(dj[g]) & set(dj[f]) - {l}]
        out[f"dd_{f}"] = out[f"excess_{f}"] - np.mean([d[(g, l)] - m([(g, k) for k in dj[f] if k in dj[g]]) for g in o], axis=0)
    out["same_kind_EQTLGEN_on_eqtl_labels"] = m([("EQTL_EQTLGEN", "eqtl_gtex"), ("EQTL_EQTLGEN", "eqtl_other")]) - m([("EQTL_EQTLGEN", k) for k in dj["EQTL_EQTLGEN"]])
    out["same_kind_GTEX_on_other_cohorts"] = d[("EQTL_GTEX", "eqtl_other")] - m([("EQTL_GTEX", k) for k in dj["EQTL_GTEX"]]); out["GTEX_same_data_minus_same_kind"] = d[("EQTL_GTEX", "eqtl_gtex")] - d[("EQTL_GTEX", "eqtl_other")]
    return out


def decide(c, naming):
    mat = lambda k: c[k]["est"] >= MATERIAL and c[k]["ci95"][0] > 0  # noqa: E731
    p = [f for f, _ in sorted(SHARED) if mat(f"excess_{f}") and mat(f"dd_{f}")]; s = c["S"]["ci95"][0] > 0
    w = "holds" if s and len(p) == 2 else "holds in part" if s and len(p) == 1 else "does not hold"
    return {"word": w, "families_that_pass": {f: ("also changes the gene named" if naming[f"excess_{f}"]["ci95"][0] > 0 else "through coverage only") for f in p}}


def analyse(P, arms, labels):
    Y = {a: credit(P[f"pick_{a}"], P.called) for a in arms}; ab = {a: np.array([len(x) == 0 for x in P[f"pick_{a}"]]) for a in arms}; body = credit(P.pick_body, P.called); cell = P.source.map({l: i for i, l in enumerate(labels)}).to_numpy(); cl = T.clusters(P, ["TSS", "body", "FULL"])
    col = [Y["FULL"], body]; nm = [("acc", "FULL"), ("acc", "body")]
    for f in FAM:
        d = Y["FULL"] - Y[f]; col += [d, np.where(ab[f], d, 0), np.where(ab[f], 0, d), Y["FULL"] - np.where(ab[f], body, Y[f])]; nm += [("total", f), ("coverage", f), ("naming", f), ("fallback", f)]
    A = np.column_stack(col); R = T.boot_means(A, cell, len(labels), cl, N_BOOT, BSEED); pt = np.array([A[cell == i].mean(0) for i in range(len(labels))]); ix = {k: i for i, k in enumerate(nm)}
    out = {"n": {l: int((P.source == l).sum()) for l in labels}, "clusters": {l: int(len(np.unique(cl[cell == i]))) for i, l in enumerate(labels)}, "n_clusters": int(len(np.unique(cl))), "acc": {l: {"FULL": 100 * pt[i, 0], "body": 100 * pt[i, 1], **{f: 100 * float(Y[f][cell == i].mean()) for f in FAM if True}} for i, l in enumerate(labels)},
           "vs_body": {l: {"FULL": {"est": 100 * (pt[i, 0] - pt[i, 1]), "ci95": T.ci(100 * (R[:, i, 0] - R[:, i, 1]))}, **{f: {"est": 100 * (pt[i, 0] - pt[i, 1] - pt[i, ix[("total", f)]]), "ci95": T.ci(100 * (R[:, i, 0] - R[:, i, 1] - R[:, i, ix[("total", f)]]))} for f in FAM}} for i, l in enumerate(labels)},
           "pct_abstain": {f: {l: 100 * float(ab[f][cell == i].mean()) for i, l in enumerate(labels)} for f in FAM}, "pct_pick_changed_but_answered": {f: {l: 100 * float(np.mean([bool(x) and x != y for x, y in zip(P[f"pick_{f}"][cell == i], P.pick_FULL[cell == i])])) for i, l in enumerate(labels)} for f in FAM}}
    for part in ("total", "coverage", "naming", "fallback"):
        d0 = {(f, l): 100 * pt[i, ix[(part, f)]] for f in FAM for i, l in enumerate(labels)}; dr = {(f, l): 100 * R[:, i, ix[(part, f)]] for f in FAM for i, l in enumerate(labels)}; c0, cr = contrasts(d0, labels), contrasts(dr, labels)
        out[part] = {"cells": {f"{f}|{l}": {"class": cls(f, l), "est": float(d0[(f, l)]), "ci95": T.ci(dr[(f, l)])} for f in FAM for l in labels}, "contrasts": {k: {"est": float(c0[k]), "ci95": T.ci(cr[k])} for k in c0}}
        nc = [l for l in labels if l != "crispri"]; c1, c2 = contrasts(d0, nc), contrasts(dr, nc); out[part]["contrasts_without_crispri"] = {k: {"est": float(c1[k]), "ci95": T.ci(c2[k])} for k in c1}
    out["decision"] = decide(out["total"]["contrasts"], out["naming"]["contrasts"]); return out


def main():
    b = json.load(open(OUT / "build.json"))
    if not (b["gate1"]["passes"] and b["gate2"]["passes"]):
        raise SystemExit("gate not passed")
    T.require_frozen("matrix", None); P = {u: panel(u) for u in ("UKB", "FinnGen")}; L = pd.read_parquet(OUT / "links.parquet"); L = L[L.studyLocusId.isin(set().union(*[set(p.studyLocusId) for p in P.values()]))].reset_index(drop=True); S = Locus(L); A = pd.concat(P.values()).rename(columns={"cands": "candidates"}); mask = S.mask(A)
    zero = {f: np.where(np.isin(K, FAMILIES[f]), 0.0, W) for f in FAM}; zero["NO_EQTL"] = np.where(np.isin(K, ["GTeX_Finemapped", "eQTLGen_Finemapped"]), 0.0, W); pk = {"FULL": S.picks(W, None, mask), **{f: S.picks(w, None, mask) for f, w in zero.items()}}
    contam = T.M.contam_set(); out = Path(os.environ["V122_DRY_OUT"]) if DRY else OUT; out.mkdir(parents=True, exist_ok=True)
    for u, p in P.items():
        for a in pk:
            p[f"pick_{a}"] = [pk[a].get(s, []) for s in p.studyLocusId]
        p["answered"] = p.pick_FULL.str.len() > 0; p["v107"] = p.answered & (p.pick_L2G.str.len() > 0) & ~p.called.isin(contam)
        if DRY:
            r = np.random.default_rng(3); p["called"] = [c[r.integers(len(c))] for c in p.cands]
    if COUNTS:
        for u, p in P.items():
            q = p[p.answered]; cl = T.clusters(q, ["TSS", "body", "FULL"]); print("\n", u, "clusters", len(np.unique(cl)))
            for l in [*LABELS, "eqtl_union"]:
                k = (q.source == l).to_numpy(); z = np.unique(cl[k], return_counts=True)[1]; print(f"{l:11s} single {int((p.source == l).sum()):6d} answered {k.sum():6d} clusters {len(z):5d} eff {k.sum() ** 2 / max((z ** 2).sum(), 1):6.1f} | abstain/changed % " + "  ".join(f"{f[:9]} {100 * np.mean([len(x) == 0 for x in q[f'pick_{f}'][k]]):.1f}/{100 * np.mean([bool(x) and x != y for x, y in zip(q[f'pick_{f}'][k], q.pick_FULL[k])]):.1f}" for f in FAM))
        return
    res = {"dry": DRY, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "weights": dict(zip(K, W.tolist())), "n_class": {c: sum(cls(f, l) == c for f in FAM for l in LABELS) for c in ("SHARED", "PARTLY", "DISJOINT")}}
    for u, p in P.items():
        res[u] = {}
        for nm, k in (("answered", p.answered), ("v107_rule", p.v107)):
            q = p[k & p.source.isin(LABELS)]; n = q.source.value_counts(); ls = [l for l in LABELS if n.get(l, 0) >= 10]; q = q[q.source.isin(ls)].reset_index(drop=True); res[u][nm] = analyse(q, ["FULL", *FAM], ls)
        q = p[p.answered]; res[u]["eqtl_union_and_both_eqtl_families_removed"] = {l: {"n": int((q.source == l).sum()), "FULL": 100 * float(credit(q.pick_FULL, q.called)[(q.source == l).to_numpy()].mean()), "NO_EQTL": 100 * float(credit(q.pick_NO_EQTL, q.called)[(q.source == l).to_numpy()].mean()), **{f: 100 * float(credit(q[f"pick_{f}"], q.called)[(q.source == l).to_numpy()].mean()) for f in FAM}} for l in [*LABELS, "eqtl_union"] if (q.source == l).any()}; print(u, "done", flush=True)
    q = P["UKB"][P["UKB"].answered].reset_index(drop=True); full = credit(q.pick_FULL, q.called); rng = np.random.default_rng(DSEED); res["controls"] = {}
    for f, l in sorted(SHARED):
        fi = np.isin(K, FAMILIES[f]); k = (q.source == l).to_numpy(); inm = L.studyLocusId.isin(set(q.studyLocusId[k])).to_numpy(); Vk = S.V.copy(); n = int((Vk[inm][:, fi] > 0).sum()); r_, c_ = np.nonzero((Vk > 0) & ~fi & inm[:, None]); z = []
        for _ in range(N_CTL):
            V = S.V.copy(); s = rng.choice(len(r_), min(n, len(r_)), replace=False); V[r_[s], c_[s]] = 0; t = S.picks(W, V, mask); z.append(100 * float(full[k].mean() - credit([t.get(x, []) for x in q.studyLocusId[k]], q.called[k]).mean()))
        real = 100 * float(full[k].mean() - credit(q[f"pick_{f}"][k], q.called[k]).mean()); res["controls"][f] = {"label": l, "links_removed": n, "links_available": len(r_), "real_drop": real, "n": len(z), "mean": float(np.mean(z)), "max": max(z), "p": (1 + sum(x >= real - 1e-9 for x in z)) / (1 + len(z))}; print("control", f, flush=True)
    w = res["UKB"]["answered"]["decision"]["word"]; res["cS2G_word_UKB"] = w; res["methods_word"] = {"holds": "holds in both methods tested", "holds in part": "holds in L2G, in part in cS2G", "does not hold": "shown for L2G only"}[w]
    json.dump(res, open(out / "matrix.json", "w"), indent=1); pd.concat(P.values()).drop(columns=["cands"]).to_parquet(out / "rows.parquet", index=False); print("finished (dry)" if DRY else json.dumps({"cS2G": res["UKB"]["answered"]["decision"], "methods": res["methods_word"]}), flush=True)


if __name__ == "__main__":
    main()
