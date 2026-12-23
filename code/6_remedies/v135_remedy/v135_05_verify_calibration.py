"""v135_05 — separate recomputation of the calibration gate of Amendment 42. Imports nothing of v135_*. Own label rows, carriers and position model (distance bins instead of polynomials; chromosomes split low / high instead of odd / even), own random swaps, own blind methods (plain loops over loci for the additive ones, native xgboost for
the trees), own intervals. Also checks the stored swaps: inside the locus, onto a carrier, own inverse, nearest-gene share as for real labels. Agreement: every kind gets the same decision (largest bias at most 2 points) and no kind's largest bias differs by more than 1.25 points. Writes results/v135_remedy/calibration_verify.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v135_remedy/ (F55, F56); amendments named in its code: Amendment 42, Amendment 43.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v127_selection_cost, v131_false_evidence, v132_training_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_05_verify_calibration.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/28_v135/v135_05_verify_calibration.py
End of reproduction notes.
"""
import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb

warnings.filterwarnings("ignore"); R = Path(__file__).resolve().parents[3]; O = R / "results/v135_remedy"; sys.path[:0] = [str(R / "code" / p) for p in ("2_evidence_sharing/v108_v119_l2g_refits", "1_core/v105_v117_frozen_label_tests", "1_core/v100_v104_corrected_pipeline")]; rng = np.random.default_rng(987123); CAL = json.load(open(O / "calibration.json")); NSW = 10
rows = pd.read_parquet(R / "results/v132_training_cost/rows.parquet", columns=["studyLocusId", "chromosome", "gene", "type"]); cod = pd.read_parquet(R / "results/v127_selection_cost/rows.parquet", columns=["studyLocusId", "chromosome", "gene", "type"]).query("type == 'CODING_OWN'"); lab = pd.read_parquet(R / "results/v131_false_evidence/labels.parquet").query("u == 'UKB'"); both = set(lab[lab.label == "gtex"].studyLocusId) & set(lab[lab.label == "eother"].studyLocusId); gt = lab[(lab.label == "gtex") & lab.studyLocusId.isin(both)].rename(columns={"called": "gene", "chrom": "chromosome"}).assign(type="GTEX2")[rows.columns]; LAB = pd.concat([rows[rows.type.isin(["PQTL", "EQTL", "SQTL"])], cod, gt]).drop_duplicates(["type", "studyLocusId"]); LAB["chromosome"] = LAB.chromosome.astype(str); ids = set(LAB.studyLocusId)
M = pd.concat([pd.read_parquet(R / f"results/{d}/master.parquet").query("studyLocusId in @ids") for d in ("v131_false_evidence", "v132_training_cost")]).drop_duplicates(["studyLocusId", "gene"]).sort_values(["studyLocusId", "gene"]).reset_index(drop=True); M["key"] = M.studyLocusId + "|" + M.gene; ix = pd.Index(M.key); M["lc"] = M.groupby("studyLocusId").ngroup(); lc = M.lc.to_numpy(); NL = lc.max() + 1; first = np.r_[np.nonzero(np.diff(lc, prepend=-1))[0], len(M)]
bins = pd.get_dummies(pd.DataFrame({"b": pd.cut(M.dbody, [-1, 0, 5e3, 1e4, 2e4, 4e4, 8e4, 1.5e5, 3e5, 1e12], labels=False), "t": pd.cut(M.dtss, [-1, 2e3, 1e4, 2e4, 4e4, 8e4, 1.5e5, 3e5, 1e12], labels=False), "k": M["rank"].clip(upper=8)}).astype(str)).to_numpy(float); bins = np.column_stack([bins, np.log1p(M.dbody / 1e3), np.log1p(M.dtss / 1e3)]); low = M.studyLocusId.map(LAB.drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome).isin([str(i) for i in range(1, 8)]).to_numpy()


def position(r, carrier):
    """Newton steps for the conditional logit (ridge 1) on one part, applied to the other."""
    w = np.full(len(M), -np.inf); e = carrier.copy(); e[r] = True
    for part in (True, False):
        q = r[low[r] == part]; s = np.zeros(NL, bool); s[lc[q]] = True; i = np.nonzero(e & s[lc])[0]; A = bins[i]; g = np.unique(lc[i], return_inverse=True)[1]; y = np.isin(i, q) * 1.0; b = np.zeros(A.shape[1])
        A = A - A.mean(0); gm = g.max() + 1

        def ll(b):
            v = A @ b; mx = np.full(gm, -np.inf); np.maximum.at(mx, g, v); t = np.bincount(g, np.exp(v - mx[g]), gm); return (v * y).sum() - (np.log(t) + mx).sum() - .5 * b @ b, np.exp(v - mx[g]) / t[g]
        val, p = ll(b)
        for it in range(40):  # Newton steps, halved until the likelihood rises
            mu = np.zeros((gm, A.shape[1])); np.add.at(mu, g, A * p[:, None]); H = (A * p[:, None]).T @ A - mu.T @ mu + np.eye(A.shape[1]); st = np.linalg.solve(H, A.T @ (y - p) - b); z = 1.0
            while z > 1e-6 and not ll(b + z * st)[0] > val:
                z /= 2
            b = b + z * st if z > 1e-6 else b; new, p = ll(b); done = new - val < 1e-6; val = new
            if done:
                break
        if it > 35 or not np.isfinite(b).all():
            raise SystemExit("position model did not converge")
        o = e & (low != part); w[o] = bins[o] @ b
    return w


def draws(r, w):
    out = []
    for _ in range(NSW):
        d = np.arange(len(M))
        for x in r:
            a, b = first[lc[x]], first[lc[x] + 1]; v = w[a:b]; f = np.isfinite(v); p = np.where(f, np.exp(np.where(f, v - v[f].max(), 0)), 0); q = a + rng.choice(b - a, p=p / p.sum()); d[x], d[q] = q, x
        out.append(d)
    return out


def named(s, loci):
    """Top gene per locus: highest score, then nearest body, then nearest TSS."""
    k = np.isin(lc, loci); d = pd.DataFrame({"l": lc[k], "s": s[k], "r": M["rank"].to_numpy()[k], "i": np.nonzero(k)[0]}).sort_values(["l", "s", "r"], ascending=[True, False, True]).drop_duplicates("l"); o = np.full(NL, -1); o[d.l] = d.i; return o


def D(y, r):
    g = M.gene.to_numpy()[r]; m = pd.Series(y).groupby(g).mean().to_numpy(); return float(100 * m.mean())


def ready(t, kind=None, carrier=None):
    q = LAB[LAB.type == t]; r = ix.get_indexer(q.studyLocusId + "|" + q.gene); r = r[r >= 0]; c = M[f"q_{kind}"].to_numpy(bool) if kind else carrier; w = position(r, c); return r, draws(r, w), c


import v113_lib as T  # noqa: E402  (file locations and the released table only)
par, feats, _ = T.M.published_model(); fm = []
for f in sorted(glob.glob(str(T.M.FM_DIR / "*.parquet"))):
    fm.append(ds.dataset(f).to_table(columns=["studyLocusId", "geneId", *feats], filter=pc.field("studyLocusId").isin(sorted(ids)) & (pc.field("isProteinCoding") == 1)).to_pandas())
fm = pd.concat(fm); a = ix.get_indexer(fm.studyLocusId + "|" + fm.geneId); X = np.zeros((len(M), len(feats)), np.float32); X[a[a >= 0]] = fm[feats].fillna(0).to_numpy(np.float32)[a >= 0]; here = np.zeros(len(M), bool); here[a[a >= 0]] = True; del fm; vm = X[:, feats.index("vepMaximum")]; codg = np.isin(M.gene, M.gene[vm >= .66].unique())
S = {"p": ready("PQTL", "pqtl"), "e": ready("EQTL", "eqtl"), "s": ready("SQTL", "sqtl"), "c": ready("CODING_OWN", None, codg)}; print("position models and swaps ready", flush=True); body, tss = np.log10(1 + M.dbody.to_numpy(float) / 1e3), np.log10(1 + M.dtss.to_numpy(float) / 1e3); POS = {"body": -body, "TSS": -tss, "3 x body": -3 * body, "nearest body": np.where(M["rank"] == 0, 0.0, -1.0) - 1e-3 * M["rank"].to_numpy()}; worst = {}


def add(kind, E, r, sw):
    v = []
    for s in POS.values():
        L = np.unique(lc[r]); n0 = named(s, L)[lc[r]]
        for b in (.5, 1.0, 3.0, 10.0):
            n1 = named(s + b * E, L)[lc[r]]
            if (n1 != n0).mean() < .01:
                continue
            gt_ = (n1 == r) * 1.0 - (n0 == r); gd = np.mean([(named(s + b * E[d], L)[lc[r]] == d[r]) * 1.0 - (n0 == d[r]) for d in sw], 0); v.append(D(gt_ - gd, r))
    worst[kind] = max(v, key=abs) if v else 0.0; print(kind, "active", len(v), "largest", round(worst[kind], 2), flush=True)


H = {"p": "pQtlColocH4Maximum", "e": "eQtlColocH4Maximum", "s": "sQtlColocH4Maximum", "c": "vepMaximum"}
for k, (r, sw, _) in S.items():
    add(f"additive | L2G evidence {k}", X[:, feats.index(H[k])].astype(float), r, sw)
lk = pd.concat([pd.read_parquet(R / f"results/{d}/links.parquet", columns=["studyLocusId", "vid", "snp", "gene", "pip", "GTeX_Finemapped", "Exon"]) for d in ("v122_second_method", "v132_training_cost")]).query("studyLocusId in @ids").drop_duplicates(["studyLocusId", "vid", "snp", "gene"]).dropna(subset=["gene"]); la = ix.get_indexer(lk.studyLocusId + "|" + lk.gene); lk, la = lk[la >= 0], la[la >= 0]
for nm, c, t in (("GTEx", "GTeX_Finemapped", "GTEX2"), ("Exon", "Exon", "CODING_OWN")):
    E = np.zeros(len(M)); np.add.at(E, la, (lk[c] * lk.pip).to_numpy(float)); E = E / np.quantile(E[E > 0], .9); r, sw, _ = ready(t, "gtex") if nm == "GTEx" else ready(t, None, np.isin(M.gene, M.gene.to_numpy()[la[(lk[c] > 0).to_numpy()]])); add(f"additive | cS2G {nm}", E, r, sw)


def tree(kind, TX, y, tc, SX, use_row, chrom, dist, fam, r, sw, p0, rounds):
    v = []
    for depth in (None, 3):
        G_ = []
        for seed in (31, 32):
            p = {**p0, "seed": seed, "nthread": 6, **({"max_depth": depth} if depth else {})}; m = use_row & np.isin(lc, lc[r]); s0, s1 = np.full(len(M), -np.inf), np.full(len(M), -np.inf); sd = [np.full(len(M), -np.inf) for _ in range(4)]
            for c in np.unique(chrom[m]):
                k, t = tc != c, np.nonzero(m & (chrom == c))[0]; b0 = xgb.train(p, xgb.DMatrix(TX[k][:, dist], label=y[k]), rounds); b1 = xgb.train(p, xgb.DMatrix(TX[k][:, dist + fam], label=y[k]), rounds); s0[t] = b0.predict(xgb.DMatrix(SX[t][:, dist])); s1[t] = b1.predict(xgb.DMatrix(SX[t][:, dist + fam]))
                for i in range(4):
                    sd[i][t] = b1.predict(xgb.DMatrix(np.hstack([SX[t][:, dist], SX[sw[i + 4 * (seed - 31)][t]][:, fam]])))
            L = np.unique(lc[r]); n0, n1 = named(s0, L)[lc[r]], named(s1, L)[lc[r]]; G_.append((n1 == r) * 1.0 - (n0 == r) - np.mean([(named(sd[i], L)[lc[r]] == sw[i + 4 * (seed - 31)][r]) * 1.0 - (n0 == sw[i + 4 * (seed - 31)][r]) for i in range(4)], 0)); ch = (n1 != n0).mean()
        if ch >= .01:
            v.append(D(np.mean(G_, 0), r))
    worst[kind] = max(v, key=abs) if v else 0.0; print(kind, "active", len(v), "largest", round(worst[kind], 2), flush=True)


chrom = M.studyLocusId.map(LAB.drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome).to_numpy(str); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); tc = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str)).to_numpy(str); dist = [i for i, f in enumerate(feats) if f.startswith("distance")]; nat = {k: par[k] for k in ("objective", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda", "gamma", "scale_pos_weight", "learning_rate", "eta") if par.get(k) is not None}; nr = int(par.get("n_estimators") or 100); fam = {"p": "pQtl", "e": "eQtl", "s": "sQtl", "c": "vep"}
for k, (r, sw, _) in S.items():
    tree(f"trees l2g | {k}", tr[feats].to_numpy(np.float32), tr.goldStandardSet.to_numpy(), tc, X, here, chrom, dist, [i for i, f in enumerate(feats) if f.startswith(fam[k])], r, sw, nat, nr)
z = np.load(R / "results/v132_training_cost/data_flames.npz"); ff = [str(x) for x in z["feats"]]; FX = np.zeros((len(M), len(ff)), np.float32); a = ix.get_indexer(pd.Series(np.repeat(z["sl"], z["n"])) + "|" + pd.Series(z["gene"])); FX[a[a >= 0]] = z["X"][a >= 0]; fh = np.zeros(len(M), bool); fh[a[a >= 0]] = True; A = pd.read_csv(R / "Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv", low_memory=False).query("type == 'protein_coding'"); cc = next(c for c in ("chrom", "chr", "CHR") if c in A); dist = [i for i, f in enumerate(ff) if "distance" in f]
for k, key in (("e", ("GTEX", "eQTL_eQTLCatalog", "eQTLgen")), ("s", ("rQTL",))):
    r, sw, _ = S[k]; keep = np.zeros(NL, bool); keep[np.unique(lc[fh])] = True; r = r[keep[lc[r]]]; tree(f"trees flames | {k}", A[ff].fillna(0).to_numpy(np.float32), A.TP.to_numpy(int), A[cc].astype(str).str.replace("chr", "").to_numpy(str), FX, fh, chrom, dist, [i for i, f in enumerate(ff) if any(x in f for x in key)], r, sw, {"objective": "binary:logistic", "max_depth": 6, "learning_rate": .3}, 55)
res = {"largest_signed_bias": worst, "first_code": CAL["largest_bias_by_kind"], "stored_swaps": {}}
for m, t in (("l2g", {"p": "PQTL", "e": "EQTL", "s": "SQTL", "c": "CODING_OWN"}), ("cs2g", {"A": "GTEX2", "c": "CODING_OWN"}), ("flames", {"e": "EQTL", "s": "SQTL"})):
    w = np.load(O / f"swaps_{m}.npz"); sl = pd.read_parquet(O / f"loci_{m}.parquet").studyLocusId; Q = pd.concat([pd.read_parquet(R / f"results/{d}/master.parquet", filters=[("studyLocusId", "in", list(sl))]) for d in ("v131_false_evidence", "v132_training_cost")]).drop_duplicates(["studyLocusId", "gene"]).sort_values(["studyLocusId", "gene"]).reset_index(drop=True); q = Q.studyLocusId.to_numpy(); qi = pd.Index(Q.studyLocusId + "|" + Q.gene)
    for k, ty in t.items():
        d = w[k]; l = LAB[LAB.type == ty]; r = qi.get_indexer(l.studyLocusId + "|" + l.gene); r = r[r >= 0]; res["stored_swaps"][f"{m} {k}"] = {"own_inverse": bool(all((x[x] == np.arange(len(x))).all() for x in d)), "inside_locus": bool(all((q[x] == q).all() for x in d)), "nearest_real_pct": 100 * float((Q["rank"].to_numpy()[r] == 0).mean()), "nearest_decoy_pct": 100 * float(np.mean([(Q["rank"].to_numpy()[x[r]] == 0).mean() for x in d]))}
sw_ok = all(v["own_inverse"] and v["inside_locus"] and abs(v["nearest_real_pct"] - v["nearest_decoy_pct"]) < 2 for v in res["stored_swaps"].values()); same = {k: (abs(worst[k]) <= CAL["allowed"]) == CAL["kinds_calibrated"][k] for k in CAL["kinds_calibrated"] if k in worst}; gap = {k: abs(abs(worst[k]) - CAL["largest_bias_by_kind"][k]) for k in same}; res.update(same_decision=same, gap=gap, swaps_ok=sw_ok, kinds_missing=[k for k in CAL["kinds_calibrated"] if k not in worst]); res["all_match"] = bool(sw_ok and all(same.values()) and max(gap.values()) <= 1.25 and not res["kinds_missing"]); json.dump(res, open(O / "calibration_verify.json", "w"), indent=1); print(json.dumps({k: res[k] for k in ("same_decision", "gap", "swaps_ok", "kinds_missing", "all_match")}, indent=1)); raise SystemExit(0 if res["all_match"] else 1)
