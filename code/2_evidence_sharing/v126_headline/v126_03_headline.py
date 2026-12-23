"""v126_03 — Amendment 33: overstatement = gain from QTL evidence on labels built from QTL evidence minus gain on labels not built from it, on loci of other cohorts.
Modes: --counts (no label correctness), --dry (called genes replaced by random candidates), default = registered run. Writes results/v126_headline/headline.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_03_headline.py  (logged runtime 80 s, logs/v126/v126_03_headline.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_03_headline.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v126_headline"
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits")]
import v113_lib as T  # noqa: E402

DRY, COUNTS = "--dry" in sys.argv, "--counts" in sys.argv
SEEDS = list(range(401, 421)); N_BOOT, BSEED, MARGIN = (300 if DRY else 5000), 20261300, 2.0
REF = {"burden": 0.5, "crispri": 0.25, "metabolite": 0.25}  # non-shared reference, fixed weights (forecast precision, rounded)
SH = {"pqtl_coloc": 1 / 3, "sqtl_coloc": 1 / 3, "eqtl_coloc": 1 / 3}
SETS = ("strict_clean", "strict", "wide_clean", "wide")
ARMS = ("FULL", "NOQTL", "noPQTL", "noEQTL", "noSQTL", "noCONTEXT", "NOISE")


def load():
    R = pd.read_parquet(OUT / "labels.parquet"); R = R[R.use].reset_index(drop=True); z = np.load(OUT / "picks.npz"); sl, code, gene = z["sl"], z["code"], z["gene"]; R = R[R.studyLocusId.isin(set(sl))].reset_index(drop=True)
    if DRY:
        r = np.random.default_rng(5); R["gene"] = [c[r.integers(len(c))] for c in R.candidates]
    ix = pd.Series(np.arange(len(sl)), index=sl); pos = pd.Series(np.arange(len(code)), index=pd.MultiIndex.from_arrays([sl[code], gene])); R["sc"] = ix.loc[R.studyLocusId].to_numpy(); R["pc"] = pos.reindex(pd.MultiIndex.from_arrays([R.studyLocusId, R.gene])).fillna(-1).astype(int).to_numpy()
    F = pd.read_parquet(OUT / "fm_flags.parquet"); a = F.groupby("studyLocusId")[["p4", "e4", "s4"]].max().max(axis=1); R["any_qtl"] = (R.studyLocusId.map(a) >= 0.8).to_numpy()

    def cr(h):
        n = np.bincount(code[h], minlength=len(sl)); t = np.zeros(len(code), bool); t[h] = True; p = R.pc.to_numpy(); return np.where(p >= 0, t[np.maximum(p, 0)], False) / n[R.sc.to_numpy()]
    Y = {m: np.stack([cr(z[f"{m}|{s}"]) for s in SEEDS], 1) for m in ARMS}; top = {}
    for m in ("FULL", "NOQTL", "noPQTL"):
        s = z[f"mean|{m}"]; mx = np.full(len(sl), -np.inf); np.maximum.at(mx, code, s); h = np.nonzero(s == mx[code])[0]; top[m] = {}
        for c, g in zip(code[h], gene[h]):
            top[m].setdefault(int(c), []).append(str(g))
    C = pd.read_parquet(OUT / "cs2g.parquet").set_index("studyLocusId").loc[R.studyLocusId]
    for a in ("FULL", "noGTEX", "noEQTL", "noPROMOTER"):
        R[f"cs_{a}"] = [list(x) for x in C[a]]
    for m in top:
        R[f"en_{m}"] = [top[m][int(c)] for c in R.sc]
    R["cl"] = T.V.gene_clusters([sorted({g, *a, *b}) for g, a, b in zip(R.gene, R.nearest1, R.nearest_body)]); base = {"strict_clean": R.strict & (R.biobank == "none"), "strict": R.strict, "wide_clean": R.biobank == "none", "wide": R.strict | True}
    return R, Y, {k: v.to_numpy() for k, v in base.items()}


def credit(p, g):
    return np.array([(y in x) / len(x) if len(x) else 0.0 for x, y in zip(p, g)])


class Boot:
    """Gene clusters and seeds resampled together; one joint resample for every cell of one locus set."""

    def __init__(self, cl, n=N_BOOT, seed=BSEED, k=len(SEEDS)):
        self.u, self.i = np.unique(cl, return_inverse=True); g = np.random.default_rng(seed); c = len(self.u); self.W = g.multinomial(c, np.full(c, 1 / c), size=n).astype(float); self.S = g.multinomial(k, np.full(k, 1 / k), size=n) / k

    def mean(self, D, m):
        """D rows x seeds (or rows): point mean and replicates over the rows in mask m."""
        D = D if D.ndim == 2 else np.repeat(D[:, None], self.S.shape[1], 1); num = np.zeros((len(self.u), D.shape[1])); np.add.at(num, self.i[m], D[m]); den = np.bincount(self.i[m], minlength=len(self.u))
        with np.errstate(invalid="ignore", divide="ignore"):
            return 100 * D[m].mean(), 100 * np.einsum("bc,cs,bs->b", self.W, num, self.S, optimize=True) / (self.W @ den)


def est(x, r):
    return {"est": float(x), "ci95": T.ci(r)}


def word(e):
    lo, hi = e["ci95"]
    if hi < 0:
        return "opposite"
    if lo > 0:
        return "overstatement" if e["est"] >= MARGIN else "overstatement, below 2 points"
    return "no overstatement" if hi < MARGIN else "undecided"


def joint(a, b):
    ov = [w.startswith("overstatement") for w in (a, b)]
    if all(ov):
        return "overstatement in both methods"
    if "opposite" in (a, b):
        return "opposite in at least one method"
    if ov[0]:
        return "overstatement in L2G only"
    if ov[1]:
        return "overstatement in cS2G only"
    return "no overstatement" if a == b == "no overstatement" else "undecided"


def combine(B, D, lab, mask, w):
    """Weighted mean over label types; a type with fewer than 10 rows makes the combination unavailable."""
    p = {l: B.mean(D, mask & (lab == l)) for l in w if (mask & (lab == l)).sum() >= 10}
    return None if len(p) < len(w) else (sum(w[l] * p[l][0] for l in w), sum(w[l] * p[l][1] for l in w))


def block(R, Y, keep, one_per_gene=False):
    """All registered contrasts for one locus set."""
    R = R[keep].reset_index(drop=True); Y = {m: v[keep] for m, v in Y.items()}; lab = R.label.to_numpy(); B = Boot(R.cl.to_numpy()); al = np.ones(len(R), bool); o = {"n": {l: int((lab == l).sum()) for l in np.unique(lab)}, "clusters": {l: int(R.cl[lab == l].nunique()) for l in np.unique(lab)}}
    gain = {"all_QTL": Y["FULL"] - Y["NOQTL"], "pQTL": Y["FULL"] - Y["noPQTL"], "eQTL": Y["FULL"] - Y["noEQTL"], "sQTL": Y["FULL"] - Y["noSQTL"], "eQTL_sQTL_without_pQTL": Y["noPQTL"] - Y["NOQTL"], "NOISE_control": Y["NOISE"] - Y["NOQTL"], "CONTEXT": Y["FULL"] - Y["noCONTEXT"]}
    shared = {"all_QTL": SH, "pQTL": {"pqtl_coloc": 1}, "eQTL": {"eqtl_coloc": 1}, "sQTL": {"sqtl_coloc": 1}, "eQTL_sQTL_without_pQTL": {"eqtl_coloc": .5, "sqtl_coloc": .5}, "NOISE_control": SH, "CONTEXT": SH}; o["L2G"] = {}
    for f, D in gain.items():
        s, n = combine(B, D, lab, al, shared[f]), combine(B, D, lab, al, REF); e = {"by_label": {l: est(*B.mean(D, lab == l)) for l in np.unique(lab) if (lab == l).sum() >= 10}}
        if s and n:
            e.update(shared=est(*s), non_shared=est(*n), overstatement=est(s[0] - n[0], s[1] - n[1])); e["word"] = word(e["overstatement"])
            if f == "all_QTL":
                for l in SH:
                    x = B.mean(D, lab == l); e[f"overstatement_{l}_alone"] = est(x[0] - n[0], x[1] - n[1])
                for l in REF:
                    x = B.mean(D, lab == l); e[f"overstatement_against_{l}_alone"] = est(s[0] - x[0], s[1] - x[1])
                two = combine(B, D, lab, al, {"eqtl_coloc": .5, "sqtl_coloc": .5}); e["overstatement_without_pqtl_labels"] = est(two[0] - n[0], two[1] - n[1])
        o["L2G"][f] = e
    full, ans = credit(R.cs_FULL, R.gene), (R.cs_FULL.str.len() > 0).to_numpy(); o["cS2G"] = {"answered": {l: int((ans & (lab == l)).sum()) for l in np.unique(lab)}}
    for f, a in (("GTEx_eQTL", "noGTEX"), ("both_eQTL", "noEQTL"), ("PROMOTER_control", "noPROMOTER")):
        D = full - credit(R[f"cs_{a}"], R.gene); s, n = combine(B, D, lab, ans, {"eqtl_gtex": 1}), combine(B, D, lab, ans, REF); e = {"by_label": {l: est(*B.mean(D, ans & (lab == l))) for l in np.unique(lab) if (ans & (lab == l)).sum() >= 10}}
        if s and n:
            e.update(shared=est(*s), non_shared=est(*n), overstatement=est(s[0] - n[0], s[1] - n[1])); e["word"] = word(e["overstatement"])
        o["cS2G"][f] = e
    if o["L2G"]["all_QTL"].get("word") and o["cS2G"]["GTEx_eQTL"].get("word"):
        o["joint"] = joint(o["L2G"]["all_QTL"]["word"], o["cS2G"]["GTEx_eQTL"]["word"])
    return o


def override(R, keep):
    """Loci where the 20-seed ensemble names another gene once QTL features are added: who is right? Per label type; clusters resampled."""
    R = R[keep].reset_index(drop=True); lab = R.label.to_numpy(); new, old = credit(R.en_FULL, R.gene), credit(R.en_NOQTL, R.gene); ch = np.array([x != y for x, y in zip(R.en_FULL, R.en_NOQTL)]); B = Boot(R.cl.to_numpy(), k=1); o = {}
    for nm, m in {**{l: lab == l for l in np.unique(lab)}, "QTL-built labels (all three)": np.isin(lab, list(SH)), "non-shared labels (burden, CRISPRi, metabolite)": np.isin(lab, list(REF))}.items():
        k = m & ch; e = {"rows": int(m.sum()), "changed": int(k.sum()), "changed_pct": float(100 * k.sum() / m.sum()), "clusters_changed": int(R.cl[k].nunique()), "new_right": float(new[k].sum()), "old_right": float(old[k].sum()), "neither": float((1 - new[k] - old[k]).sum())}
        if k.sum() >= 10:
            a, b = B.mean(new, k), B.mean(old, k); e.update(new_right_pct=est(*a), old_right_pct=est(*b), new_minus_old=est(a[0] - b[0], a[1] - b[1]), neither_pct=est(100 - a[0] - b[0], 100 - a[1] - b[1]))
        o[nm] = e
    return o


def corrected(R, Y, keep):
    """Loci where the seed-mean model without QTL features is wrong. Adding any features can only help there, so a random label also gains: a changed pick hits a random other
    candidate with probability 1/(n - 1). That expectation is subtracted row by row. No decision word."""
    R = R[keep].reset_index(drop=True); lab = R.label.to_numpy(); B = Boot(R.cl.to_numpy()); al = np.ones(len(R), bool); D = (Y["FULL"] - Y["NOQTL"])[keep]; n = R.candidates.str.len().to_numpy(); ch = np.array([x != y for x, y in zip(R.en_FULL, R.en_NOQTL)]); x = D - (ch / np.maximum(n - 1, 1))[:, None]; o = {"n": {l: int((lab == l).sum()) for l in np.unique(lab)}, "random_label_expectation": {l: float(100 * (ch / np.maximum(n - 1, 1))[lab == l].mean()) for l in np.unique(lab)}}
    for nm, A in (("raw", D), ("minus_random_label_expectation", x)):
        s, t = combine(B, A, lab, al, SH), combine(B, A, lab, al, REF); o[nm] = {"by_label": {l: est(*B.mean(A, lab == l)) for l in np.unique(lab) if (lab == l).sum() >= 10}, **({"shared": est(*s), "non_shared": est(*t), "overstatement": est(s[0] - t[0], s[1] - t[1])} if s and t else {})}
    return o


def both(R, Y, keep):
    """Loci that carry a QTL-built and a non-shared label: same loci, same models, two judges. QTL-built credit averaged over the labels present."""
    R = R[keep].reset_index(drop=True); D = (Y["FULL"] - Y["NOQTL"])[keep]; k = (R.studyLocusId + "|" + R.efo).to_numpy(); s, n = R.label.isin(list(SH)).to_numpy(), R.label.isin(list(REF)).to_numpy(); c = sorted(set(k[s]) & set(k[n]))
    if len(c) < 10:
        return {"loci": len(c)}
    a = np.stack([D[s & (k == x)].mean(0) for x in c]); b = np.stack([D[n & (k == x)].mean(0) for x in c]); cl = np.array([R.cl[k == x].iat[0] for x in c]); B = Boot(cl); al = np.ones(len(c), bool); x, y, z = B.mean(a, al), B.mean(b, al), B.mean(a - b, al); same = np.mean([bool(set(R.gene[s & (k == q)]) & set(R.gene[n & (k == q)])) for q in c])
    return {"loci": len(c), "clusters": int(len(np.unique(cl))), "labels_name_the_same_gene": float(same), "gain_QTL_built": est(*x), "gain_non_shared": est(*y), "difference": est(*z), "word": word(est(*z))}


def main():
    R, Y, S = load()
    if COUNTS:
        ch = {a: (Y["FULL"] != Y["FULL"]).mean() for a in ()}; print("rows", len(R), ch)
        for s, m in S.items():
            q = R[m]; print(s, {l: (len(g), g.cl.nunique(), f"any QTL {100 * g.any_qtl.mean():.0f}%", f"ensemble pick changes {100 * np.mean([x != y for x, y in zip(g.en_FULL, g.en_NOQTL)]):.1f}%", f"cS2G answers {int((g.cs_FULL.str.len() > 0).sum())}", f"changes {100 * np.mean([x != y for x, y in zip(g.cs_FULL, g.cs_noGTEX) if len(x)]):.1f}%") for l, g in q.groupby("label")})
        return
    res = {"dry": DRY, "reference_weights": REF, "shared_weights": SH, "seeds": SEEDS}; wrong = credit(R.en_NOQTL, R.gene) < 0.5
    for s, m in S.items():
        res[s] = {"registered": block(R, Y, m), "opportunity_any_candidate_has_QTL": block(R, Y, m & R.any_qtl.to_numpy()), "opportunity_model_without_QTL_is_wrong": corrected(R, Y, m & wrong), "override": override(R, m), "both_label_types": both(R, Y, m)}
        g = R[m].drop_duplicates(["label", "gene"]).index; k = np.zeros(len(R), bool); k[g] = True; res[s]["one_row_per_gene"] = block(R, Y, k); print(s, "done", flush=True)
    p = res["strict_clean"]["registered"]; res["decision"] = {"L2G": p["L2G"]["all_QTL"]["word"], "cS2G": p["cS2G"]["GTEx_eQTL"]["word"], "joint": p["joint"]}; out = Path(os.environ["V126_DRY_OUT"]) if DRY else OUT; out.mkdir(parents=True, exist_ok=True); json.dump(res, open(out / "headline.json", "w"), indent=1)
    if not DRY:
        R.drop(columns=["candidates", "nearest1", "nearest_body"]).assign(**{f"mean_credit_{m}": v.mean(1) for m, v in Y.items()}).to_parquet(OUT / "rows.parquet", index=False)
    print("finished (dry)" if DRY else json.dumps(res["decision"]), flush=True)


if __name__ == "__main__":
    main()
