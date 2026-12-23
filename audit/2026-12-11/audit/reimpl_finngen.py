"""Independent re-derivation of the FinnGen headline numbers (audit).
Inputs (deposited intermediates, read-only): benchmark_scored.tsv, benchmark_with_abc.tsv,
benchmark_with_l2g_2025.tsv. Method spec taken from manuscript Methods: XGBClassifier
(n_estimators=50, max_depth=3, lr=0.1, random_state=42), 5-fold CV grouped by locus (LOLO) or by
positive gene (LOGO), top-1 precision, paired exact McNemar, Wilson CIs.
Writes <audit copy of the repository>/audit_out/reimpl_finngen.json
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
from scipy import stats
sys.path.insert(0, str(Path(__file__).parent))
from reimpl_lib import wilson, mcnemar_exact, paired_counts, top1, kfold_assign, connected_gene_components

D = Path("results/00_intermediates")
OUT = Path("<audit copy of the repository>/audit_out"); OUT.mkdir(exist_ok=True)
SEED = 42
t0 = time.time()

# ------------------------------------------------------------------ load (own merge)
s = pd.read_csv(D / "benchmark/tables/benchmark_scored.tsv", sep="\t")
a = pd.read_csv(D / "revision_v3/benchmark_with_abc.tsv", sep="\t", usecols=["locus_id", "gene_name", "ABC_score"])
l = pd.read_csv(D / "revision_v3/benchmark_with_l2g_2025.tsv", sep="\t", usecols=["locus_id", "gene_name", "l2g_2025_score"], low_memory=False)
for t in (s, a, l):
    assert not t.duplicated(["locus_id", "gene_name"]).any()
f = s.merge(a, on=["locus_id", "gene_name"], how="left", validate="1:1").merge(l, on=["locus_id", "gene_name"], how="left", validate="1:1")
assert len(f) == len(s)
f = f[f["label"].isin(["positive", "negative"])].copy()
f["y"] = (f["label"] == "positive").astype(int)
f = f.rename(columns={"locus_id": "locus", "gene_name": "gene"})
FEATS_ALL = ["distance_score", "PoPS_Score", "MAGMA_Z", "ABC_score", "l2g_2025_score"]
nan_frac = {c: float(pd.to_numeric(f[c], errors="coerce").isna().mean()) for c in FEATS_ALL}
for c in FEATS_ALL:
    f[c] = pd.to_numeric(f[c], errors="coerce").fillna(0.0)
pos_loci = sorted(f.loc[f.y == 1, "locus"].unique())
f = f[f["locus"].isin(pos_loci)].reset_index(drop=True)
L2G_FEATS = ["distance_score", "PoPS_Score", "MAGMA_Z", "l2g_2025_score"]
ABC_FEATS = ["distance_score", "PoPS_Score", "MAGMA_Z", "ABC_score"]
res = {"inputs": {"n_rows_eval": int(len(f)), "n_loci": len(pos_loci), "nan_fraction_before_zero_fill": nan_frac}}

# first positive gene per locus in file order (as the deposited code does) and union-find components
first_pos = f[f.y == 1].groupby("locus", sort=False)["gene"].first().to_dict()
gene_comp, locus_comp = connected_gene_components(f, "locus", "gene", "y")
npos = f[f.y == 1].groupby("locus")["gene"].nunique()
res["inputs"]["loci_with_ge2_positive_genes"] = int((npos >= 2).sum())
res["inputs"]["n_positive_genes"] = int(f.loc[f.y == 1, "gene"].nunique())
reuse_gene = f[f.y == 1].groupby("gene")["locus"].nunique()
res["inputs"]["pct_positive_genes_reused_ge2"] = round(100 * float((reuse_gene >= 2).mean()), 2)
res["inputs"]["n_gene_components"] = len(set(gene_comp.values()))
res["inputs"]["largest_component_n_genes"] = int(pd.Series(gene_comp).value_counts().max())


def model():
    return xgb.XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1, random_state=SEED, n_jobs=4, verbosity=0)


def cv_scores(frame, feats, scheme, seed=SEED):
    """Return out-of-fold scores (Series aligned to frame.index) for one partition scheme."""
    pred = pd.Series(np.nan, index=frame.index)
    if scheme == "LOLO":
        fold_of = kfold_assign(np.array(sorted(frame["locus"].unique())), 5, seed)
        folds = [(frame["locus"].map(fold_of) == k, None) for k in range(5)]
    elif scheme in ("LOGO_first", "LOGO_strict"):
        if scheme == "LOGO_first":
            key = {lid: g for lid, g in first_pos.items() if lid in set(frame["locus"])}
        else:
            key = {lid: c for lid, c in locus_comp.items() if lid in set(frame["locus"])}
        fold_of = kfold_assign(np.array(sorted(set(key.values()))), 5, seed)
        lf = frame["locus"].map(lambda x: fold_of[key[x]])
        folds = []
        for k in range(5):
            te = lf == k
            if scheme == "LOGO_first":
                held_genes = {g for g, fo in fold_of.items() if fo == k}
            else:
                held_genes = {g for g, c in gene_comp.items() if fold_of[c] == k}
            folds.append((te, held_genes))
    elif scheme == "LOCO":
        chroms = sorted(frame["chromosome"].unique())
        folds = [(frame["chromosome"] == ch, None) for ch in chroms]
    else:
        raise ValueError(scheme)
    for te, held in folds:
        tr = ~te
        if held is not None:
            tr = tr & ~frame["gene"].isin(held)
        if te.sum() == 0 or frame.loc[tr, "y"].sum() == 0:
            raise RuntimeError("empty fold")
        m = model().fit(frame.loc[tr, feats].to_numpy(), frame.loc[tr, "y"].to_numpy())
        pred[te] = m.predict_proba(frame.loc[te, feats].to_numpy())[:, 1]
    assert pred.notna().all()
    return pred


def evaluate(frame, pred):
    g = frame.assign(_s=pred.values)
    c, ties, _ = top1(g, "_s")
    return c, ties


def top1_ct(frame, col):
    c, t, _ = top1(frame, col)
    return c, t


def summ(c):
    k = sum(c.values()); n = len(c)
    lo, hi = wilson(round(k), n)
    return {"n": n, "correct": k, "prec": round(k / n, 4), "wilson95": [round(lo, 4), round(hi, 4)]}


dist_c, dist_t = top1_ct(f, "distance_score")
l2g_c, l2g_t = top1_ct(f, "l2g_2025_score")
res["untrained"] = {"distance": summ(dist_c), "distance_tied_loci": sum(v > 1 for v in dist_t.values()),
                    "L2G_raw": summ(l2g_c), "L2G_tied_loci": sum(v > 1 for v in l2g_t.values())}
per_locus = {"distance": dist_c, "L2G_raw": l2g_c}
for name, feats in [("L2G_int", L2G_FEATS), ("ABC_int", ABC_FEATS)]:
    for scheme in ["LOLO", "LOGO_first", "LOGO_strict", "LOCO"]:
        c, t = evaluate(f, cv_scores(f, feats, scheme))
        per_locus[f"{name}_{scheme}"] = c
        res.setdefault(name, {})[scheme] = {**summ(c), "tied_loci": sum(v > 1 for v in t.values())}
    for a_, b_ in [("LOLO", "LOGO_first"), ("LOLO", "LOGO_strict"), ("LOGO_first", "LOGO_strict")]:
        A = per_locus[f"{name}_{a_}"]; B = per_locus[f"{name}_{b_}"]
        b10, b01 = paired_counts(A, B, pos_loci)
        res[name][f"{a_}_vs_{b_}"] = {"delta_pp": round(100 * (sum(A.values()) - sum(B.values())) / len(pos_loci), 2),
                                      "b10": b10, "b01": b01, "mcnemar_exact_p": mcnemar_exact(b10, b01)}
    for scheme in ["LOGO_first", "LOGO_strict", "LOCO"]:
        for base in ["distance", "L2G_raw"]:
            A = per_locus[f"{name}_{scheme}"]; B = per_locus[base]
            b10, b01 = paired_counts(A, B, pos_loci)
            res[name][f"{scheme}_vs_{base}"] = {"delta_pp": round(100 * (sum(A.values()) - sum(B.values())) / len(pos_loci), 2),
                                                "b10": b10, "b01": b01, "mcnemar_exact_p": mcnemar_exact(b10, b01)}

# ------------------------------------------------------------------ fold-seed sensitivity (primary)
seeds = list(range(20))
sens = []
for sd in seeds:
    lolo = evaluate(f, cv_scores(f, L2G_FEATS, "LOLO", sd))[0]
    logo = evaluate(f, cv_scores(f, L2G_FEATS, "LOGO_first", sd))[0]
    logo_s = evaluate(f, cv_scores(f, L2G_FEATS, "LOGO_strict", sd))[0]
    n = len(pos_loci)
    sens.append({"seed": sd, "LOLO": sum(lolo.values()) / n, "LOGO_first": sum(logo.values()) / n,
                 "LOGO_strict": sum(logo_s.values()) / n})
S = pd.DataFrame(sens)
dn = sum(dist_c.values()) / len(pos_loci)
res["fold_seed_sensitivity_L2G_int"] = {
    "seeds": seeds,
    "LOLO_mean_sd": [round(S.LOLO.mean(), 4), round(S.LOLO.std(), 4)],
    "LOGO_first_mean_sd": [round(S.LOGO_first.mean(), 4), round(S.LOGO_first.std(), 4)],
    "LOGO_strict_mean_sd": [round(S.LOGO_strict.mean(), 4), round(S.LOGO_strict.std(), 4)],
    "LOLO_minus_LOGO_first_pp_range": [round(100 * (S.LOLO - S.LOGO_first).min(), 2), round(100 * (S.LOLO - S.LOGO_first).max(), 2)],
    "LOGO_first_minus_distance_pp_range": [round(100 * (S.LOGO_first - dn).min(), 2), round(100 * (S.LOGO_first - dn).max(), 2)],
    "LOGO_strict_minus_distance_pp_range": [round(100 * (S.LOGO_strict - dn).min(), 2), round(100 * (S.LOGO_strict - dn).max(), 2)],
    "per_seed": sens,
}

# ------------------------------------------------------------------ reuse-stratified inflation for the PRIMARY model (5-fold)
reuse_first = {lid: int(reuse_gene[g]) for lid, g in first_pos.items()}
def rbin(r): return "1" if r == 1 else "2" if r == 2 else "3-4" if r <= 4 else ">=5"
A = per_locus["L2G_int_LOLO"]; B = per_locus["L2G_int_LOGO_first"]
strat = {}
for b in ["1", "2", "3-4", ">=5"]:
    loci = [x for x in pos_loci if rbin(reuse_first[x]) == b]
    strat[b] = {"n": len(loci), "LOLO": round(np.mean([A[x] for x in loci]), 4), "LOGO": round(np.mean([B[x] for x in loci]), 4),
                "inflation_pp": round(100 * (np.mean([A[x] for x in loci]) - np.mean([B[x] for x in loci])), 2)}
adv = [A[x] - B[x] for x in pos_loci]
rho, p = stats.spearmanr([reuse_first[x] for x in pos_loci], adv)
res["primary_model_reuse_stratified_5fold"] = {"bins": strat, "per_locus_spearman": [round(float(rho), 4), float(p)]}

# ------------------------------------------------------------------ leave-overlap-out, both definitions
l2g_top = {lid: g.loc[g["l2g_2025_score"].idxmax(), "gene"] for lid, g in f.groupby("locus")}
posset = f[f.y == 1].groupby("locus")["gene"].apply(set).to_dict()
ov_first = {x for x in pos_loci if l2g_top[x] == first_pos[x]}
ov_any = {x for x in pos_loci if l2g_top[x] in posset[x]}
res["leave_overlap_out"] = {"n_overlap_first_positive_def": len(ov_first), "n_overlap_any_positive_def": len(ov_any),
                            "n_unique_genes_overlap_first": len({first_pos[x] for x in ov_first})}
full_adv = 100 * (sum(per_locus["L2G_int_LOGO_first"].values()) - sum(dist_c.values())) / len(pos_loci)
for lab, ov in [("first_positive_def", ov_first), ("any_positive_def", ov_any)]:
    sub = f[~f["locus"].isin(ov)].reset_index(drop=True)
    keep = sorted(sub["locus"].unique())
    # note: LOGO keys computed within the complement (as the deposited v76 does)

    c = evaluate(sub, cv_scores(sub, L2G_FEATS, "LOGO_first"))[0]
    dc = top1_ct(sub, "distance_score")[0]
    b10, b01 = paired_counts(c, dc, keep)
    a_ = sum(c.values()) / len(keep); d_ = sum(dc.values()) / len(keep)
    res["leave_overlap_out"][lab] = {"n": len(keep), "int": round(a_, 4), "dist": round(d_, 4), "adv_pp": round(100 * (a_ - d_), 2),
                                     "b10": b10, "b01": b01, "mcnemar_exact_p": mcnemar_exact(b10, b01),
                                     "implied_bound_pp": round(full_adv - 100 * (a_ - d_), 2)}
res["leave_overlap_out"]["full_adv_pp"] = round(full_adv, 2)
res["wall_s"] = round(time.time() - t0, 1)
json.dump(res, open(OUT / "reimpl_finngen.json", "w"), indent=2, default=float)
print(json.dumps({k: v for k, v in res.items() if k != "fold_seed_sensitivity_L2G_int"}, indent=1, default=float))
print("seed sensitivity:", json.dumps({k: v for k, v in res["fold_seed_sensitivity_L2G_int"].items() if k != "per_seed"}, default=float))
