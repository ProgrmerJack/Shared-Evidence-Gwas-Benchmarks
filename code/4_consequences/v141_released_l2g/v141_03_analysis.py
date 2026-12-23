"""v141_03 — Amendment 49 analysis. Modes: --decide (label-free counts and forecast half-widths), --selftest (labels shuffled within panel: words
reachable, nothing real read), default (the analysis; writes analysis.json).
Groups at each locus (released top gene g, refit without all QTL features gQ, refit without pQTL gP):
  I  = QTL-independent: gQ = g and gP = g.     DP = pQTL-driven: gP != g.     DES = QTL-dependent through eQTL/sQTL: gQ != g, gP = g.
  QTL-dependent D = DES at protein loci (DP given separately: there a pQTL is partly the label), DES + DP elsewhere. 22.09: one QTL group (D).
Precision = share of loci where g is the labelled gene; every labelled gene counts once within a group; bootstrap over genes (2,000, seed 49).
Primary: L2G 26.12, panels A + B pooled (each labelled gene once; A alone beside it), credible sets not in the released training rows, released top >= 0.5:
  Delta = precision(D) - precision(I).  Calibration: O = mean stated score - precision, for D and for I; reliability by score bins of 0.1.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v141_released_l2g/ (F69); amendments named in its code: Amendment 49, Amendment 36.
  Run: .venv/bin/python code/4_consequences/v141_released_l2g/v141_03_analysis.py --decide  (logged runtime 4 s, logs/v141/v141_03_decide.log)
  Run: .venv/bin/python code/4_consequences/v141_released_l2g/v141_03_analysis.py  (logged runtime 9 s, logs/v141/v141_03_analysis.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v141/v141_03_analysis.py
End of reproduction notes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "results/v141_released_l2g"; NB = 2000; SEED = 49; MARGIN = 10.0; BINS = [.5, .6, .7, .8, .9, 1.0001]


def load(rel):
    if rel == "2209":
        P = pd.read_parquet(OUT / "panel_2209.parquet"); P["stated"] = P.share_rel; P["in_training"] = False  # 22.09 fills training_gs on every row (the gold-standard set used) and scores by chromosome folds (training_fold)
        P["grp"] = np.where(P.gene_noQ != P.gene_rel, "D", "I"); return P
    key = "credibleSetId" if rel == "2612" else "studyLocusId"; P = pd.read_parquet(OUT / f"panels_{rel}.parquet").merge(pd.read_parquet(OUT / f"tops_{rel}.parquet"), on=key, how="inner")
    P["gene_rel"] = P.gene_FULL  # released scores (refit = released, difference 0); ties broken by distance to the gene body, as registered
    P["stated"] = P.score_rel; dq = P.gene_noQ != P.gene_rel; dp = dq & (P.gene_noP != P.gene_rel)  # Note 49a: dependent = noQ top differs (as registered); DP = dependent and noP top differs
    P["grp"] = np.select([dp & (P["sub"] == "protein"), dq], ["DP", "D"], "I"); P["is_dp"] = dp; P["credibleSetId"] = P[key]
    return P.sort_values("panel").drop_duplicates(["credibleSetId", "gene", "panel"]).reset_index(drop=True)  # Note 49a: one row per credible set x labelled gene within a panel


def boot_idx(genes, rng):
    u, inv = np.unique(genes, return_inverse=True); return u, inv, rng.integers(0, len(u), size=(NB, len(u)))


def wstats(P, rng):
    """Per group: precision, stated, O; bootstrap over genes with each gene once within group."""
    u, inv, B = boot_idx(P.gene.to_numpy(), rng); cnt = np.stack([np.bincount(b, minlength=len(u)) for b in B]); out = {}; reps = {}
    for g in sorted(P.grp.unique()):
        m = (P.grp == g).to_numpy(); gi = inv[m]; c = P.correct.to_numpy(float)[m]; s = P.stated.to_numpy(float)[m]
        ng = np.bincount(gi, minlength=len(u)).astype(float); w = np.where(ng[gi] > 0, 1 / ng[gi], 0)
        pc = np.bincount(gi, w * c, len(u)); ps = np.bincount(gi, w * s, len(u)); has = (ng > 0).astype(float)
        est = 100 * pc.sum() / has.sum(), 100 * ps.sum() / has.sum(); bw = cnt * has; den = bw.sum(1); den[den == 0] = np.nan
        bp = 100 * (cnt * pc).sum(1) / den; bs = 100 * (cnt * ps).sum(1) / den; reps[g] = (bp, bs)
        out[g] = {"loci": int(m.sum()), "genes": int(has.sum()), "precision": ci(est[0], bp), "stated": ci(est[1], bs), "O = stated - precision": ci(est[1] - est[0], bs - bp),
                  "calibration word": oword(est[1] - est[0], bs - bp),
                  "reliability": [{"bin": f"{a:.1f}-{min(b, 1):.1f}", "loci": int(((s >= a) & (s < b)).sum()), "precision": round(100 * float(c[(s >= a) & (s < b)].mean()), 1) if ((s >= a) & (s < b)).any() else None,
                                   "stated": round(100 * float(s[(s >= a) & (s < b)].mean()), 1) if ((s >= a) & (s < b)).any() else None} for a, b in zip(BINS[:-1], BINS[1:])]}
    return out, reps


def ci(e, r):
    r = r[np.isfinite(r)]; return {"est": round(float(e), 2), "ci95": [round(float(np.percentile(r, 2.5)), 2), round(float(np.percentile(r, 97.5)), 2)] if len(r) else None}


def word(d):
    e, (lo, hi) = d["est"], d["ci95"]
    if hi < 0:
        return "QTL-dependent picks are less often right" if e <= -MARGIN else "less often right, by less than 10 points"
    if lo > 0:
        return "QTL-dependent picks are more often right"
    if lo > -MARGIN and hi < MARGIN:
        return "as often right (within 10 points)"
    return "undecided"


def oword(e, r):
    r = r[np.isfinite(r)]; lo, hi = np.percentile(r, [2.5, 97.5])
    if e >= MARGIN and lo > 0:
        return "overconfident"
    if e <= -MARGIN and hi < 0:
        return "underconfident"
    if lo > -MARGIN and hi < MARGIN:
        return "calibrated within 10 points"
    return "undecided"


def contrast(P, a="D", b="I"):
    rng = np.random.default_rng(SEED); s, reps = wstats(P, rng)
    if a not in reps or b not in reps:
        return {"groups": s, "note": f"group {a} or {b} empty"}
    d = ci(s[a]["precision"]["est"] - s[b]["precision"]["est"], reps[a][0] - reps[b][0]); dO = ci(s[a]["O = stated - precision"]["est"] - s[b]["O = stated - precision"]["est"], (reps[a][1] - reps[a][0]) - (reps[b][1] - reps[b][0]))
    return {"groups": s, f"Delta precision {a} - {b}": d, "word": word(d), f"O({a}) - O({b})": dO}


def part2(P):
    """All released scores: where the released pick is wrong because of QTL features (the model without them names the labelled gene) and where they fix it."""
    o = {}
    sub = [("all loci", P)] + ([("protein loci without pQTL-driven picks", P[(P["sub"] == "protein") & ~P.is_dp])] if "is_dp" in P and (P["sub"] == "protein").any() else [])
    for name, Q in sub:  # Note 49a: the registered protein-locus line
        brk = (P.loc[Q.index, "gene_rel"] != Q.gene) & (Q.gene_noQ == Q.gene); fix = (Q.gene_rel == Q.gene) & (Q.gene_noQ != Q.gene); dep = Q.gene_noQ != Q.gene_rel
        o[name] = {"loci": len(Q), "QTL-dependent picks": int(dep.sum()), "QTL features make the pick wrong (breaks)": int(brk.sum()), "genes": int(Q.gene[brk].nunique()), "QTL features fix the pick (fixes)": int(fix.sum()),
                   "genes ": int(Q.gene[fix].nunique()), "net fixes - breaks": int(fix.sum() - brk.sum()), "breaks per QTL-dependent pick, %": round(100 * float(brk.sum() / max(dep.sum(), 1)), 1),
                   "at released >= 0.5: breaks / fixes / dependent": [int((brk & (Q.stated >= .5)).sum()), int((fix & (Q.stated >= .5)).sum()), int((dep & (Q.stated >= .5)).sum())]}
    return o


def run(selftest=False):
    res = {}; rng = np.random.default_rng(7)
    for rel in ("2612", "2512", "2209"):
        P = load(rel); P = P[~P.in_training].copy()
        if selftest:
            P["gene"] = P.groupby(["panel", "sub"]).gene.transform(lambda v: rng.permutation(v.to_numpy()))
        P["correct"] = P.gene_rel == P.gene; S = P[P.stated >= .5]; r = {}
        for nm, Q in (("PRIMARY (26.12): A + B pooled", S.sort_values("panel").drop_duplicates(["credibleSetId", "gene"])), ("A: protein + metabolite (known truth)", S[S.panel.str.startswith("A")]), ("A: protein", S[S["sub"] == "protein"]), ("A: metabolite", S[S["sub"] == "metabolite"]), ("B: truth with error (v129)", S[S.panel == "B"])):
            if len(Q):
                r[nm] = contrast(Q)
        if rel != "2209":
            r["A: protein, pQTL-driven picks against independent (pQTL partly the label)"] = contrast(S[S["sub"] == "protein"], "DP", "I")
            r["B by label type"] = {t: contrast(S[(S.panel == "B") & (S["sub"] == t)]) for t in sorted(S[S.panel == "B"]["sub"].unique())}
            r["B: coincidental share of labels, range over traits (min, mean, max)"] = [round(float(x), 3) for x in (P[P.panel == "B"].chance.min(), P[P.panel == "B"].chance.mean(), P[P.panel == "B"].chance.max())]
        r["PART 2"] = {p: part2(P[P.panel.str.startswith(p)]) for p in ("A", "B") if P.panel.str.startswith(p).any()}
        if rel != "2209":
            tr = load(rel); tr = tr[tr.in_training & (tr.stated >= .5)].copy(); tr["correct"] = tr.gene_rel == tr.gene
            r["in the released training rows (in-sample scores, not used above)"] = contrast(tr[tr.panel.str.startswith("A")]) if len(tr) else None
        res[rel] = r
    return res


def consequence(res):
    s = json.load(open(OUT / "supported.json")); o = {"note": "ARITHMETIC, not a measurement: counts of supported pairs times measured error rates; intervals from the precision intervals only."}
    for src, rel, nm, key in (("minikel_2209", "2612", "PRIMARY (26.12): A + B pooled", "OTG-alone pairs resting ONLY on QTL-dependent picks (every OTG row placed and QTL-dependent)"), ("ot_2612", "2612", "PRIMARY (26.12): A + B pooled", "pairs resting ONLY on QTL-dependent picks")):
        n = s[src][key]; g = res[rel].get(nm, {}).get("groups", {})
        if "D" in g and "I" in g:
            pd_, pi = g["D"]["precision"], g["I"]["precision"]
            o[src] = {"pairs resting only on QTL-dependent picks": n, "bound whatever the precision": [0, n], "precision used": nm + f", L2G {rel}" + (" (22.09 precision not measurable: 1 dependent locus; 26.12 value transferred, an assumption)" if src.startswith("minikel") else ""), "expected wrong (n x (1 - precision D))": [round(n * (1 - x / 100)) for x in (pd_["est"], pd_["ci95"][1], pd_["ci95"][0])],
                      "excess wrong over independent picks (n x (precision I - precision D))": round(n * (pi["est"] - pd_["est"]) / 100)}
    return o


def decide():
    o = {}
    for rel in ("2612", "2512", "2209"):
        P = load(rel); P = P[~P.in_training & (P.stated >= .5)]; r = {}
        for nm, Q in (("A", P[P.panel.str.startswith("A")]), ("A protein", P[P["sub"] == "protein"]), ("A metabolite", P[P["sub"] == "metabolite"]), ("B", P[P.panel == "B"])):
            if not len(Q):
                continue
            c = Q.groupby("grp").agg(loci=("gene", "size"), genes=("gene", "nunique")); r[nm] = c.to_dict("index")
            if {"D", "I"} <= set(c.index):
                hw = 196 * np.sqrt(.7 * .3 * (1 / c.loc["D", "genes"] + 1 / c.loc["I", "genes"])); r[nm]["forecast half-width of Delta (p = 0.7, genes)"] = round(float(hw), 1); r[nm]["ratio for 10 points"] = round(10 / hw, 2); r[nm]["ratio for 20 points"] = round(20 / hw, 2)
        o[rel] = r
    return o


def main():
    a = argparse.ArgumentParser(); a.add_argument("--decide", action="store_true"); a.add_argument("--selftest", action="store_true"); x = a.parse_args()
    if x.decide:
        r = decide(); json.dump(r, open(OUT / "decidability.json", "w"), indent=1, default=int); print(json.dumps(r, indent=1, default=int)); return
    r = run(x.selftest)
    if x.selftest:
        w = [v["word"] for rel in r.values() for v in rel.values() if isinstance(v, dict) and "word" in v]; print("SELFTEST words:", sorted(set(w))); json.dump(r, open(OUT / "selftest.json", "w"), indent=1, default=int); return
    r["consequence"] = consequence(r); json.dump(r, open(OUT / "analysis.json", "w"), indent=1, default=int); print("written")


if __name__ == "__main__":
    main()
