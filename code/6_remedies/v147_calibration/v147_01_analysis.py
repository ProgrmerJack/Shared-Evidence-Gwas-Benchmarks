"""v147_01 — Amendment 55 analysis. Modes: --decide (label-free counts), --selftest (labels shuffled), default (writes analysis.json).
Groups (Amendment 49, corrected): dq = top without QTL features differs from the released top; dp = dq and top without pQTL differs; DES = dq and not dp; I = not dq.
PART 1 (PRIMARY): released L2G 25.12 on rebuilt features at cis-pQTL signals (v136, v138), top >= 0.5: precision(DES) - precision(I), each gene once,
  bootstrap over genes (2,000, seed 55). DP (truth-sharing) apart. Words as Amendment 49 (margin 10 points).
PART 2: calibration map logit(P) = a + b logit(s), fitted by weighted maximum likelihood (each gene once within group) separately for D and I on a FIT set
  and applied to HELD-OUT sets. PRIMARY calibration error |O| = |mean stated - precision| (each gene once); ECE over 10 bins reported beside it
  (on about 120 held-out rows ECE has a sampling floor near the effect, so it is not the registered measure). PRIMARY: 25.12, fit on UKB-PPP signals,
  held out: Sun 2018 + EPIC + MESA. Success: |O|(D) after <= half of before, and |O|(I) after <= before + 1 point. Also: little-shared labels (B) of 25.12
  and 26.12; 26.12 map fitted on panel A of Amendment 49; Open Targets 26.12 supported target-disease pairs recounted under recalibrated scores (counts).
PART 3 (pre-specified): at metabolite loci and little-shared loci (Amendment 49 panels, 26.12 and 25.12): DP - I and DES - I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v147_calibration/ (F71); amendments named in its code: Amendment 55, Amendment 49.
  Inputs from earlier results (paths written in this file or its imports): v141_released_l2g.
  Raw inputs named in this file or its imports: Data/ot_26_12/credible_set, Data/ot_26_12/study.
  Run: .venv/bin/python code/6_remedies/v147_calibration/v147_01_analysis.py  (logged runtime 99 s, logs/v147/v147_01_analysis.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/35_v147/v147_01_analysis.py
End of reproduction notes.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3]; OUT = R / "results/v147_calibration"; P49 = R / "results/v141_released_l2g"; NB = 2000; MARGIN = 10.0
EDGES = np.linspace(0, 1, 11)


def groups(T):
    dq = T.gene_noQ != T.gene_rel; dp = dq & (T.gene_noP != T.gene_rel); T = T.copy(); T["grp"] = np.where(dp, "DP", np.where(dq, "DES", "I")); return T


def pqtl(rel):
    T = groups(pd.read_parquet(OUT / f"pqtl_tops_{rel}.parquet")); T["stated"] = T.score_rel; T["clean"] = (T.cod_true == 0) & (T.cod_other == 0) & (T.para == False); return T  # noqa: E712


def panels(rel):
    key = "credibleSetId" if rel == "2612" else "studyLocusId"; P = pd.read_parquet(P49 / f"panels_{rel}.parquet").merge(pd.read_parquet(P49 / f"tops_{rel}.parquet"), on=key)
    P = P[~P.in_training].copy(); P["gene_rel"] = P.gene_FULL; P["stated"] = P.score_rel; P["key"] = P[key]; P = groups(P)
    P["grpD"] = np.where((P.grp == "DP") & (P["sub"] == "protein"), "DPprot", np.where(P.grp == "I", "I", "D"))  # Amendment 49's D
    return P.sort_values("panel").drop_duplicates(["key", "gene", "panel"]).reset_index(drop=True)


def ci(e, r):
    r = r[np.isfinite(r)]; return {"est": round(float(e), 2), "ci95": [round(float(np.percentile(r, 2.5)), 2), round(float(np.percentile(r, 97.5)), 2)] if len(r) else None}


def gw(df):
    """weight: each gene once within its group"""
    return 1 / df.groupby(["grp", "gene"]).gene.transform("size").to_numpy(float)


def contrast(df, a, b, rng):
    df = df[df.grp.isin([a, b])].reset_index(drop=True); out = {}
    if not ((df.grp == a).any() and (df.grp == b).any()):
        return {"note": f"{a} or {b} empty"}
    u, inv = np.unique(df.gene, return_inverse=True); B = rng.integers(0, len(u), (NB, len(u))); cnt = np.stack([np.bincount(x, minlength=len(u)) for x in B]); res = {}
    for g in (a, b):
        m = (df.grp == g).to_numpy(); gi = inv[m]; n = np.bincount(gi, minlength=len(u)).astype(float); w = 1 / n[gi]; has = (n > 0).astype(float)
        pc = np.bincount(gi, w * df.correct.to_numpy(float)[m], len(u)); ps = np.bincount(gi, w * df.stated.to_numpy(float)[m], len(u)); den = (cnt * has).sum(1).astype(float); den[den == 0] = np.nan
        e = 100 * pc.sum() / has.sum(); es = 100 * ps.sum() / has.sum(); bp = 100 * (cnt * pc).sum(1) / den; bs = 100 * (cnt * ps).sum(1) / den; res[g] = (e, bp, es, bs)
        out[g] = {"loci": int(m.sum()), "genes": int(has.sum()), "precision": ci(e, bp), "stated": ci(es, bs), "O": ci(es - e, bs - bp)}
    d = ci(res[a][0] - res[b][0], res[a][1] - res[b][1]); lo, hi = d["ci95"]; e = d["est"]
    w = ("QTL-dependent picks are less often right" if e <= -MARGIN else "less often right, by less than 10 points") if hi < 0 else "QTL-dependent picks are more often right" if lo > 0 else "as often right (within 10 points)" if (lo > -MARGIN and hi < MARGIN) else "undecided"
    out[f"Delta {a} - {b}"] = d; out["word"] = w; return out


def logit(s):
    s = np.clip(np.asarray(s, float), 1e-4, 1 - 1e-4); return np.log(s / (1 - s))


def fit_map(df):
    """weighted logistic regression of correct on logit(stated), Newton steps"""
    x = np.c_[np.ones(len(df)), logit(df.stated)]; y = df.correct.to_numpy(float); w = gw(df); b = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-x @ b)); g = x.T @ (w * (y - p)); H = (x * (w * p * (1 - p))[:, None]).T @ x; s = np.linalg.solve(H + 1e-9 * np.eye(2), g); b += s
        if np.abs(s).max() < 1e-10:
            break
    return b


def apply_map(b, s):
    return 1 / (1 + np.exp(-(b[0] + b[1] * logit(s))))


def ece(df, col):
    w = gw(df); s = df[col].to_numpy(float); c = df.correct.to_numpy(float); k = np.clip(np.digitize(s, EDGES[1:-1]), 0, 9); tot = 0.0
    for j in range(10):
        m = k == j
        if m.any():
            tot += w[m].sum() * abs((w[m] * c[m]).sum() / w[m].sum() - (w[m] * s[m]).sum() / w[m].sum())
    return 100 * tot / w.sum()


def big(df, col):
    """calibration in the large: |mean stated - precision|, each gene once within group (PRIMARY calibration error)"""
    w = gw(df); return 100 * abs((w * df[col].to_numpy(float)).sum() - (w * df.correct.to_numpy(float)).sum()) / w.sum()


def ece_boot(df, col, rng, f=None):
    f = f or ece
    u = df.gene.unique(); idx = {g: np.nonzero(df.gene.to_numpy() == g)[0] for g in u}; out = []
    for _ in range(400):
        pick = rng.choice(u, len(u)); rows = np.concatenate([idx[g] for g in pick]); x = df.iloc[rows].copy(); x["gene"] = x.gene.astype(str) + "_" + np.repeat(np.arange(len(pick)), [len(idx[g]) for g in pick]).astype(str); out.append(f(x, col))
    return np.array(out)


def remedy(fit, tests, Dname, rng):
    maps = {g: fit_map(fit[fit.grp == g]) for g in (Dname, "I")}; res = {"map (a, b) of logit(P) = a + b logit(s)": {g: [round(float(v), 4) for v in b] for g, b in maps.items()}, "fit rows": {g: int((fit.grp == g).sum()) for g in maps}}
    for nm, t in tests.items():
        r = {}
        for g in (Dname, "I"):
            x = t[t.grp == g].copy()
            if len(x) < 5:
                r[g] = {"rows": len(x)}; continue
            x["cal"] = apply_map(maps[g], x.stated); r[g] = {"rows": len(x), "genes": int(x.gene.nunique())}
            for lab, f in (("|O|", big), ("ECE", ece)):
                b0, b1 = f(x, "stated"), f(x, "cal"); bb0, bb1 = ece_boot(x, "stated", rng, f), ece_boot(x, "cal", rng, f)
                r[g].update({f"{lab} before": ci(b0, bb0), f"{lab} after": ci(b1, bb1), f"{lab} after / before": ci(b1 / b0 if b0 else np.nan, bb1 / bb0)})
        if "|O| before" in r.get(Dname, {}) and "|O| before" in r.get("I", {}):
            ok = r[Dname]["|O| after"]["est"] <= .5 * r[Dname]["|O| before"]["est"] and r["I"]["|O| after"]["est"] <= r["I"]["|O| before"]["est"] + 1
            r["registered success (|O| of D at least halved, I not worse by > 1 point)"] = bool(ok)
        res[nm] = r
    return res, maps


def recount(maps):
    T = pd.read_parquet(P49 / "tops_2612.parquet", columns=["credibleSetId", "gene_FULL", "score_rel", "gene_noQ"]); dq = (T.gene_noQ != T.gene_FULL).to_numpy()
    T["cal"] = np.where(dq, apply_map(maps["D"], T.score_rel), apply_map(maps["I"], T.score_rel))
    import pyarrow.dataset as ds
    cs = ds.dataset(sorted(glob.glob(str(R / "Data/ot_26_12/credible_set/*.parquet"))), format="parquet").to_table(columns=["id", "studyId"]).to_pandas().rename(columns={"id": "credibleSetId"})
    st = ds.dataset(sorted(glob.glob(str(R / "Data/ot_26_12/study/*.parquet"))), format="parquet").to_table(columns=["studyId", "studyType", "diseaseIds"]).to_pandas(); st = st[st.studyType == "gwas"]
    T["dq"] = dq; T = T[(T.score_rel >= .5) | (T.cal >= .5)].merge(cs, on="credibleSetId").merge(st[["studyId", "diseaseIds"]], on="studyId").explode("diseaseIds").dropna(subset=["diseaseIds"])
    g = T.groupby(["gene_FULL", "diseaseIds"]).agg(before=("score_rel", lambda v: bool((v >= .5).any())), after=("cal", lambda v: bool((v >= .5).any())), onlyq=("dq", "all"))
    return {"pairs supported before (released >= 0.5)": int(g.before.sum()), "after recalibration": int(g.after.sum()), "lost": int((g.before & ~g.after).sum()), "gained": int((~g.before & g.after).sum()),
            "pairs resting only on QTL-dependent picks: before / after": [int((g.before & g.onlyq).sum()), int((g.after & g.onlyq).sum())], "note": "counts only; top gene unchanged, its score recalibrated by group"}


def run(selftest=False):
    rng = np.random.default_rng(55); sh = np.random.default_rng(7); res = {}
    S = {r: pqtl(r) for r in ("2512", "2612approx")}; PN = {r: panels(r) for r in ("2612", "2512")}
    for d in list(S.values()) + list(PN.values()):
        if selftest:
            d["gene"] = d.gene.sample(frac=1, random_state=sh.integers(1e9)).to_numpy()
        d["correct"] = d.gene_rel == d.gene
    p1 = {}
    for rel, T in S.items():
        H = T[T.stated >= .5]; lab = "released 25.12 model" if rel == "2512" else "26.12 model, APPROXIMATE features"
        p1[f"PRIMARY: {lab}, all cohorts, DES vs I" if rel == "2512" else f"{lab}, all cohorts, DES vs I"] = contrast(H, "DES", "I", rng)
        p1[f"{lab}: DP vs I (pQTL partly the truth)"] = contrast(H, "DP", "I", rng)
        p1[f"{lab}: independent cohorts (Sun 2018, EPIC, MESA), DES vs I"] = contrast(H[H.cohort != "UKB_PPP_EUR"], "DES", "I", rng)
        p1[f"{lab}: clean truth (v136 cohorts), DES vs I"] = contrast(H[H.clean], "DES", "I", rng)
        for c in sorted(H.cohort.unique()):
            p1[f"{lab}: cohort {c}, DES vs I"] = contrast(H[H.cohort == c], "DES", "I", rng)
    res["PART 1"] = p1
    T = S["2512"]; T = T[T.grp != "DP"].rename(columns={}).copy(); T["grp"] = T.grp.replace({"DES": "D"}); fit = T[T.cohort == "UKB_PPP_EUR"]; held = T[T.cohort != "UKB_PPP_EUR"]
    B25 = PN["2512"][PN["2512"].panel == "B"].copy(); B25["grp"] = np.where(B25.grp == "I", "I", np.where(B25.grp == "DES", "D", "DP"))
    r25, _ = remedy(fit, {"PRIMARY: held-out cohorts (Sun 2018, EPIC, MESA)": held, "little-shared labels B, released 25.12 (eQTL/sQTL-dependent)": B25}, "D", rng)
    A26 = PN["2612"][PN["2612"].panel == "A"].copy(); A26 = A26[A26.grpD != "DPprot"]; A26["grp"] = A26.grpD; B26 = PN["2612"][PN["2612"].panel == "B"].copy(); B26["grp"] = B26.grpD
    r26, maps26 = remedy(A26, {"little-shared labels B, released 26.12": B26}, "D", rng)
    res["PART 2"] = {"25.12, map fitted on UKB-PPP signals (rebuilt features)": r25, "26.12, map fitted on panel A of Amendment 49 (released scores)": r26}
    if not selftest:
        res["PART 2"]["Open Targets 26.12 recount under the 26.12 maps"] = recount(maps26)
    p3 = {}
    for rel, P in PN.items():
        H = P[P.stated >= .5]
        for nm, x in (("metabolite loci", H[H["sub"] == "metabolite"]), ("little-shared loci (B)", H[H.panel == "B"])):
            p3[f"{rel} {nm}: DP vs I"] = contrast(x, "DP", "I", rng); p3[f"{rel} {nm}: DES vs I"] = contrast(x, "DES", "I", rng)
    res["PART 3"] = p3; return res


def decide():
    o = {}
    for rel in ("2512", "2612approx"):
        T = pqtl(rel); H = T[T.stated >= .5]; c = H.groupby("grp").agg(loci=("gene", "size"), genes=("gene", "nunique")).to_dict("index"); hw = 196 * np.sqrt(.21 * (1 / c["DES"]["genes"] + 1 / c["I"]["genes"]))
        o[rel] = {"groups at >= 0.5": c, "forecast half-width DES - I (p 0.7)": round(float(hw), 1), "ratio for 10 points": round(10 / hw, 2), "ratio for 20 points": round(20 / hw, 2),
                  "PART 2 held-out cohorts, rows (all scores) D / I": [int(((T.cohort != "UKB_PPP_EUR") & (T.grp == "DES")).sum()), int(((T.cohort != "UKB_PPP_EUR") & (T.grp == "I")).sum())], "PART 2 fit rows D / I": [int(((T.cohort == "UKB_PPP_EUR") & (T.grp == "DES")).sum()), int(((T.cohort == "UKB_PPP_EUR") & (T.grp == "I")).sum())]}
    for rel in ("2612", "2512"):
        P = panels(rel); H = P[P.stated >= .5]
        o[f"PART 3 {rel}"] = {nm: x.groupby("grp").gene.nunique().to_dict() for nm, x in (("metabolite", H[H["sub"] == "metabolite"]), ("B", H[H.panel == "B"]))}
    return o


def main():
    a = argparse.ArgumentParser(); a.add_argument("--decide", action="store_true"); a.add_argument("--selftest", action="store_true"); x = a.parse_args()
    if x.decide:
        r = decide(); json.dump(r, open(OUT / "decidability.json", "w"), indent=1, default=int); print(json.dumps(r, indent=1, default=int)); return
    r = run(x.selftest)
    if x.selftest:
        print("SELFTEST words:", sorted({v["word"] for p in ("PART 1", "PART 3") for v in r[p].values() if "word" in v}), "| success flags:", [v.get("registered success (|O| of D at least halved, I not worse by > 1 point)") for p in r["PART 2"].values() for v in p.values() if isinstance(v, dict)]); json.dump(r, open(OUT / "selftest.json", "w"), indent=1, default=float); return
    json.dump(r, open(OUT / "analysis.json", "w"), indent=1, default=float); print("written")


if __name__ == "__main__":
    main()
