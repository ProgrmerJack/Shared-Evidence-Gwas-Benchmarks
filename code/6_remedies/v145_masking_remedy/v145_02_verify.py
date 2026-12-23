"""v145_02 — separate recomputation of Amendment 53's primary (k = 3: LITTLE, MIX3, R1_3, NOQ3; xgboost), written after the
registration and before any outcome of v145_01 was read. Shares with the main code only the data files (Amendment 39's
data_l2g.npz and units, v145_00's truth.npz) and gene positions. Own chromosome split (numeric order, i mod 7), own sampling
(LITTLE: 240 units of the other two little-shared types; QTL: 720 units; at most 5 loci per unit; no copying of size profiles),
own masking (NaN), xgboost's sklearn interface, own tie rule, own joint window bootstrap. Truth pass: truth genes left out of
training, LITTLE pool = all three types.
Usage: v145_02_verify.py <main|truth>. Writes results/v145_masking_remedy/verify_<pass>.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v145_masking_remedy/ (F73); amendments named in its code: Amendment 39, Amendment 53.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v132_training_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v145_masking_remedy/v145_02_verify.py main  (log logs/v145_verify_main.log; runtime not recorded)
  Run: .venv/bin/python code/6_remedies/v145_masking_remedy/v145_02_verify.py truth  (log logs/v145_verify_truth.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/35_v145/v145_02_verify.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v145_masking_remedy"; A39 = REPO / "results/v132_training_cost"
LIT = ["BURDEN", "CRISPRI", "METAB"]; NS, NBS = 5, 100


def win_of(genes):
    sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline")); from v100_10_b1_benchmarks import genes_pc
    g = genes_pc().drop_duplicates("gene"); w = dict(zip(g.gene, g.chrom.astype(str) + "/" + (g.start // 2_000_000).astype(str))); return np.array([w.get(x, x) for x in genes])


def main(pas):
    import xgboost as xgb
    z = np.load(A39 / "data_l2g.npz", allow_pickle=False); U = pd.read_parquet(A39 / "units_l2g.parquet"); X, st, nn, tb = z["X"], z["start"], z["n"], z["tb"]; feats = [str(f) for f in z["feats"]]
    fam = {"EQTL": [i for i, f in enumerate(feats) if f.startswith("eQtlColoc")], "SQTL": [i for i, f in enumerate(feats) if f.startswith("sQtlColoc")], "PQTL": [i for i, f in enumerate(feats) if f.startswith("pQtlColoc")]}; allq = sum(fam.values(), [])
    R = pd.DataFrame({"u": z["r_u"], "l": z["r_locus"], "h": z["r_hit"]}); R = R[R.h >= 0].reset_index(drop=True); R["type"] = U.type.to_numpy()[R.u]; R["gene"] = U.gene.to_numpy()[R.u]; R["chrom"] = U.chrom.astype(str).to_numpy()[R.u]
    chroms = sorted(set(R.chrom), key=lambda c: (not c.isdigit(), int(c) if c.isdigit() else 99, c)); grp = {c: i % 7 for i, c in enumerate(chroms)}; R["g"] = R.chrom.map(grp)
    if pas == "truth":
        t = np.load(OUT / "truth.npz", allow_pickle=False); TX, Tst, Tn, Ttb = t["X"], t["start"], t["n"], t["tb"]; Te = pd.DataFrame({"l": np.arange(len(Tst)), "h": t["hit"], "gene": t["tgene"], "chrom": t["chrom"]}); Te["g"] = Te.chrom.map(lambda c: grp.get(str(c), 0)); R = R[~R.gene.isin(set(Te.gene))].reset_index(drop=True); key = ["gene"]
    else:
        Te = R[R.type.isin(LIT)].reset_index(drop=True); TX, Tst, Tn, Ttb = X, st, nn, tb; key = ["type", "gene"]
    allg = np.r_[R.gene.to_numpy(), Te.gene.to_numpy()]; ug = np.unique(allg); wmap = dict(zip(ug, win_of(ug))); wu = np.unique(list(wmap.values())); wi = {w: i for i, w in enumerate(wu)}; R["w"] = R.gene.map(wmap).map(wi); Te["w"] = Te.gene.map(wmap).map(wi)
    prm = dict(n_estimators=100, learning_rate=.05, max_depth=5, min_child_weight=10, subsample=.8, colsample_bytree=.8, reg_alpha=1, reg_lambda=1, scale_pos_weight=.8, n_jobs=4, tree_method="hist")
    unit = Te.groupby(key).ngroup().to_numpy(); arms = ["LITTLE", "MIX3", "R1_3", "NOQ3"]; acc = {a: [] for a in arms}; rng = np.random.default_rng(5301)
    for r in range(NS + NBS):
        ww = np.ones(len(wu)) if r < NS else rng.multinomial(len(wu), np.full(len(wu), 1 / len(wu))).astype(float); rr = np.random.default_rng([5302, r]); hit = {a: np.full(len(Te), np.nan) for a in arms}
        tests = [(tt, g) for tt in (LIT if pas == "main" else ["TRUTH"]) for g in range(7)]
        for tt, g in tests:
            te = np.flatnonzero(((Te.type == tt) if pas == "main" else np.ones(len(Te), bool)) & (Te.g == g).to_numpy())
            if not len(te):
                continue
            lt = [x for x in LIT if x != tt] if pas == "main" else LIT; avail = R[(R.g != g) & (ww[R.w.to_numpy()] > 0)]
            def take(types, k):  # noqa: E306
                q = avail[avail.type.isin(types)]; us = q.groupby(["type", "gene"]).groups; keys = list(us); sel = [keys[i] for i in rr.permutation(len(keys))[:k]]; return [j for u in sel for j in rr.permutation(np.asarray(us[u]))[:5]]
            base, qtl = take(lt, 240), take(["EQTL", "SQTL", "PQTL"], 720)
            def mat(rows, mask):  # noqa: E306
                xs, ys, ws = [], [], []
                for j in rows:
                    l, h = R.l[j], R.h[j]; x = X[st[l]:st[l] + nn[l]].astype(float).copy()
                    if mask and R.type[j] in fam:
                        x[:, fam[R.type[j]]] = np.nan
                    y = np.zeros(nn[l]); y[h - st[l]] = 1; xs.append(x); ys.append(y); ws.append(np.full(nn[l], ww[R.w[j]]))
                return np.vstack(xs), np.concatenate(ys), np.concatenate(ws)
            Z = np.vstack([TX[Tst[l]:Tst[l] + Tn[l]] for l in Te.l.to_numpy()[te]]).astype(float)
            for a, rows, mask, drop in (("LITTLE", base, False, False), ("MIX3", base + qtl, False, False), ("R1_3", base + qtl, True, False), ("NOQ3", base + qtl, False, True)):
                Xa, ya, wa = mat(rows, mask); keep = [i for i in range(Xa.shape[1]) if not (drop and i in allq)]
                s = xgb.XGBClassifier(**prm, random_state=r).fit(Xa[:, keep], ya, sample_weight=wa).predict_proba(Z[:, keep])[:, 1]; o = 0
                for i in te:
                    l = Te.l[i]; v = s[o:o + Tn[l]]; o += Tn[l]; c = np.flatnonzero(v == v.max()); hit[a][i] = (Tst[l] + c[np.argmin(Ttb[Tst[l] + c])]) == Te.h[i]
        uw = pd.Series(ww[Te.w.to_numpy()]).groupby(unit).first().to_numpy()
        for a in arms:
            v = pd.Series(hit[a]).groupby(unit).mean().to_numpy(); acc[a].append(100 * float(np.nansum(uw * v) / np.sum(uw * ~np.isnan(v))))
        if r % 25 == 0:
            print("replicate", r, flush=True)
    A = {a: np.array(v) for a, v in acc.items()}; o = {"pass": pas, "accuracy": {a: float(v[:NS].mean()) for a, v in A.items()}, "contrasts": {}}
    for nm, d in (("cost of the unmasked mixture (LITTLE minus MIX3)", A["LITTLE"] - A["MIX3"]), ("masking gain (R1 minus MIX3)", A["R1_3"] - A["MIX3"]), ("(i) D1", A["R1_3"] - .5 * A["MIX3"] - .5 * A["LITTLE"]), ("(ii) LITTLE minus R1", A["LITTLE"] - A["R1_3"]), ("(iii) R1 minus NOQ", A["R1_3"] - A["NOQ3"])):
        o["contrasts"][nm] = {"est": float(d[:NS].mean()), "ci95": [float(x) for x in np.percentile(d[NS:], [2.5, 97.5])]}
    json.dump(o, open(OUT / f"verify_{pas}.json", "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
