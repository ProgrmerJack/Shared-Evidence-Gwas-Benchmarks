"""v135_01 — Amendment 42: picks of L2G 25.12 (published table and settings) and of FLAMES' framework (authors' training table, 37 features without MAGMA and CADD, released settings), leave-one-chromosome-out, seeds 101-120, seed j with move j. No label is compared with a pick.
Arms: PUB; without a block of evidence (no_*); D25-D100 = trained with the whole QTL block moved to another gene in that share of the training loci, labels unchanged; mix<l> = logit blend of PUB and noQ (l = weight of PUB).
Evidence at scoring: real; all = whole QTL block moved (kind 'any', bystander); p, e, s, c = one family moved; pw, ew, sw, cw = the labelled evidence of the family swapped with a carrier drawn by position (v135_lib.swap). L2G only: eA / pA = QTL features from GTEx / UKB-PPP alone (others published), blended with noE / noP over WIDE, evidence A true or moved.
Usage: v135_01_fit.py l2g | flames [--time]. Writes results/v135_remedy/picks_<m>.npz (row of the locus table per locus) and loci_<m>.parquet.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v117_swap/ (F33, F34, F35); amendments named in its code: Amendment 24, Amendment 25, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v131_false_evidence, v135_remedy.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_01_fit.py flames  (log logs/v135/fit_flames.log; runtime not recorded)
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_01_fit.py l2g  (log logs/v135/fit_l2g.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/28_v135/v135_01_fit.py
End of reproduction notes.
"""
import gc
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v135_lib as B  # noqa: E402

T, G = B.T, {}


def coloc(ids):
    """Source-specific colocalisation maxima: the v117 table, completed by its own builder for loci it does not hold."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import v117_01_features as F
    f = B.OUT / "coloc_extra.parquet"; C = pd.read_parquet(F.OUT / "coloc_max.parquet"); done = set()
    for u in ("UKB", "FinnGen"):
        done |= set(pd.read_parquet(B.RES / f"v102/loci_{u}.parquet", columns=["studyLocusId"]).studyLocusId)
    tr = set(pd.read_parquet(T.M.MODEL_DIR / "train.parquet", columns=["studyLocusId"]).studyLocusId); need = set(ids) - done - tr
    if not f.exists():
        pa.set_cpu_count(6); t = F.build(need); pq.write_table(t, f); del t; gc.collect()
    E = pd.read_parquet(f); print("loci completed", len(need), "with any colocalisation", E.studyLocusId.nunique(), flush=True); return pd.concat([C[C.studyLocusId.isin(set(ids) | tr)].astype({"kind": str, "source": str}), E.astype({"kind": str, "source": str})], ignore_index=True), F.features


def l2g():
    P = B.labels(); ids = set(P.studyLocusId); V = B.master(ids); P = P[P.studyLocusId.isin(set(V.sl))]; params, feats, _ = T.M.published_model(); fm = T.M.load_fm(set(V.sl), feats); r = V.row(fm.studyLocusId, fm.geneId); k = r >= 0; X = np.zeros((V.n, len(feats)), np.float32); X[r[k]] = fm.loc[k, feats].to_numpy(np.float32); here = np.zeros(V.n, bool); here[r[k]] = True; key = fm[["studyLocusId", "geneId"]].reset_index(drop=True); del fm; gc.collect(); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); C, features = coloc(set(V.sl)); trf = T.M.load_fm(set(tr.studyLocusId), [feats[0]])[["studyLocusId", "geneId"]]; col = lambda f: [feats.index(x) for x in T.FAMILIES[f]]; src = {}  # noqa: E731
    q = C[C.kind.isin(["eqtl", "sceqtl"])]; f = features(key, q, np.ones(len(q), bool), "eQtl"); d = float(np.abs(f[k].to_numpy(float) - X[r[k]][:, [feats.index(c) for c in f]].astype(float)).max()); print("gate: eQTL features rebuilt from sources, largest difference from the release", d, flush=True)
    if d > 1e-6:
        raise SystemExit("GATE FAILED: sources do not give the released eQTL features")
    for nm, mod, pre in (("eA", "eqtl", "eQtl"), ("pA", "pqtl", "pQtl")):
        q = C[(C.kind == mod) & (C.source == "A")]; f = features(key, q, np.ones(len(q), bool), pre); te = X.copy(); ci = [feats.index(c) for c in f]; te[np.ix_(r[k], ci)] = f[k].to_numpy(np.float32); t2 = tr[["studyLocusId", "geneId"]].merge(pd.concat([trf, features(trf, q, np.ones(len(q), bool), pre)], axis=1), on=["studyLocusId", "geneId"], how="left", validate="one_to_one")[list(f)].to_numpy(np.float32); Z = tr[feats].to_numpy(np.float32); Z[:, ci] = t2; src[nm] = (Z, te)
        if np.isnan(t2).any():
            raise SystemExit("missing training feature")
    Q = col("PQTL") + col("EQTL") + col("SQTL"); G.update(V=V, X=X, here=here, Xtr=tr[feats].to_numpy(np.float32), y=tr.goldStandardSet.to_numpy(), tc=pd.factorize(tr.studyLocusId)[0], ctr=tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str)).to_numpy(str), src=src, Q=Q, drop={"PUB": [], "noQ": Q, "noES": col("EQTL") + col("SQTL"), "noP": col("PQTL"), "noE": col("EQTL"), "noS": col("SQTL"), "noC": col("VEP")}, fam={"p": ("pqtl", col("PQTL")), "e": ("eqtl", col("EQTL")), "s": ("sqtl", col("SQTL")), "c": ("coding", col("VEP"))}, par=params, name="l2g"); return P


def flames():
    z = np.load(B.RES / "v132_training_cost/data_flames.npz"); feats = [str(x) for x in z["feats"]]; P = B.labels(); P = P[P.studyLocusId.isin(set(z["sl"])) & P.type.isin(B.LITTLE + B.EVU)]; use = set(P.studyLocusId); V = B.master(use); sl = np.repeat(z["sl"], z["n"]); u = np.isin(sl, sorted(use)); r = V.row(sl[u], z["gene"][u]); assert (r >= 0).all(); X = np.zeros((V.n, len(feats)), np.float32); X[r] = z["X"][u]; here = np.zeros(V.n, bool); here[r] = True; tr = pd.read_csv(B.REPO / "Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv", low_memory=False); tr = tr[tr.type == "protein_coding"].reset_index(drop=True); print("training", tr.filename.nunique(), "loci", len(tr), "rows; empty cells", int(tr[feats].isna().sum().sum()), flush=True); ch = next(c for c in ("chrom", "chr", "CHR") if c in tr) if any(c in tr for c in ("chrom", "chr", "CHR")) else None
    if ch is None:
        raise SystemExit("no chromosome column in the training table")
    ctr = tr[ch].astype(str).str.replace("chr", "").to_numpy(str)
    c = lambda *k: [i for i, f in enumerate(feats) if any(x in f for x in k)]; E, R = c("CLPP_GTEX", "CLPP_eQTL_eQTLCatalog", "CLPP_eQTLgen"), c("CLPP_rQTL"); G.update(V=V, X=X, here=here, Xtr=tr[feats].fillna(0).to_numpy(np.float32), y=tr.TP.to_numpy(int), tc=pd.factorize(tr.filename)[0], ctr=ctr, src={}, Q=E + R, drop={"PUB": [], "noQ": E + R, "noE": E, "noS": R}, fam={"e": ("eqtl", E), "s": ("sqtl", R)}, par=dict(n_estimators=55, max_depth=6, learning_rate=.3), name="flames"); print("QTL features", len(E), "+", len(R), "chromosomes", len(set(ctr)), "positives", int(G["y"].sum()), flush=True); return P


def job(j):
    V, X, here, Xtr, y, tc, ctr, Q = (G[k] for k in ("V", "X", "here", "Xtr", "y", "tc", "ctr", "Q")); seed = B.SEEDS[j]; nf = X.shape[1]; chrom = G["chrom"]; S = {}; arms = {**{a: (d, None) for a, d in G["drop"].items()}, **{f"D{p}": ([], B.decoy_rows(tc, p, seed)) for p in (25, 50, 75, 100)}}; ev = {"real": None, "all": (B.source(V, "bystander", "any", j), Q)}
    for f, (kind, c) in G["fam"].items():
        ev[f] = (B.source(V, "bystander", kind, j), c); ev[f + "w"] = (G["swaps"][f][j], c)  # a swap is its own inverse
    new = lambda: np.full(V.n, -np.inf)  # noqa: E731
    fit = lambda A, k: T.M.xgb.XGBClassifier(**dict(G["par"], random_state=seed), n_jobs=1).fit(A, y[k])  # noqa: E731
    for c in np.unique(chrom[here]):
        k = ctr != c; t = np.nonzero(here & (chrom == c))[0]; mv = {}
        for e, q in ev.items():
            mv[e] = X[t]
            if q is not None:
                mv[e] = mv[e].copy(); mv[e][:, q[1]] = X[q[0][t]][:, q[1]]
        for a, (d, s) in arms.items():
            fi = [i for i in range(nf) if i not in set(d)]; A = Xtr
            if s is not None:
                A = Xtr.copy(); A[:, Q] = Xtr[s][:, Q]
            m = fit(A[k][:, fi], k)
            for e in (ev if a == "PUB" else ("real", "all") if a[0] == "D" or a == "noES" else ("real",)):
                S.setdefault((a, e), new())[t] = m.predict_proba(mv[e][:, fi])[:, 1]
        for a, (Z, Xe) in G["src"].items():
            m = fit(Z[k], k); kind = {"eA": "gtex", "pA": "pqtl"}[a]; ci = G["fam"][a[0]][1]; s = ev[a[0]][0] if a == "pA" else G.setdefault(("gtex", j), B.source(V, "bystander", kind, j)); x = Xe[t]; S.setdefault((a, "real"), new())[t] = m.predict_proba(x)[:, 1]; x = x.copy(); x[:, ci] = Xe[s[t]][:, ci]; S.setdefault((a, "A"), new())[t] = m.predict_proba(x)[:, 1]
    o, tie = {}, {}; n = len(V.sl); L = {k: np.where(here, B.logit(np.where(here, s, .5)), -np.inf) for k, s in S.items()}; put = lambda nm, s: (o.__setitem__(f"{nm}|{j}", (r := B.one_top(V.code, n, s, here, V.rank))[0]), tie.__setitem__(nm, r[1]))  # noqa: E731
    for (a, e), s in S.items():
        if a not in G["src"]:
            put(f"{a}|{e}", s)
    bl = lambda x, z, l: np.where(here, z + l * (np.where(here, x, 0) - np.where(here, z, 0)), -np.inf)  # noqa: E731
    for l in B.LAM:
        for e in ("real", "all"):
            put(f"mix{l}|{e}", bl(L[("PUB", e)], L[("noQ", "real")], l))
    for a, z in (("eA", "noE"), ("pA", "noP")):
        if a in G["src"]:
            for l in B.WIDE:
                for e in ("real", "A"):
                    put(f"{a}{l}|{e}", bl(L[(a, e)], L[(z, "real")], l))
    return j, o, tie


def main():
    t0 = time.time(); m = sys.argv[1]; P = {"l2g": l2g, "flames": flames}[m](); V = G["V"]; ch = P.drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome; miss = [s for s in V.sl if s not in ch.index]
    if miss:
        raise SystemExit(f"{len(miss)} loci without chromosome")
    G["chrom"] = ch.loc[V.sl].to_numpy(str)[V.code]
    if "c" in G["fam"]:  # eligible for a move of coding evidence: genes with any VEP value of at least 0.66 (a coding consequence) at a locus of the table
        i = T.M.published_model()[1].index("vepMaximum"); g = set(V.gene[G["X"][:, i] >= .66]); V.elig["coding"] = np.isin(V.gene, list(g)); import v131_lib as Z; Z.KINDS = (*Z.KINDS, "coding"); print("genes eligible for moved coding evidence", len(g), flush=True)
    own = {"p": "PQTL", "e": "EQTL", "s": "SQTL", "c": "CODING_OWN"}; G["swaps"] = {f: B.weighted_swaps(V, B.label_rows(V, P, own[f]), k, ch.loc[V.sl].to_numpy(str)) for f, (k, _) in G["fam"].items()}; np.savez_compressed(B.OUT / f"swaps_{m}.npz", **{f: np.array(x, np.int32) for f, x in G["swaps"].items()})
    print(m, "loci", len(V.sl), "rows", V.n, "without features", int((~G["here"]).sum()), "training rows", len(G["y"]), round(time.time() - t0), "s", flush=True); res, ties = {}, []
    with mp.get_context("fork").Pool(1 if "--time" in sys.argv else 5) as p:
        for j, o, t in p.imap_unordered(job, [0] if "--time" in sys.argv else range(B.NS)):
            res.update(o); ties.append(t); print("seed", j, "done", round(time.time() - t0), "s", flush=True)
    if "--time" in sys.argv:
        return
    np.savez_compressed(B.OUT / f"picks_{m}.npz", **res); pd.DataFrame({"studyLocusId": V.sl, "chromosome": ch.loc[V.sl].to_numpy(str)}).to_parquet(B.OUT / f"loci_{m}.parquet", index=False); json.dump({k: float(np.mean([t[k] for t in ties])) for k in ties[0]}, open(B.OUT / f"ties_{m}.json", "w"), indent=1); print("stored", len(res), "pick sets; largest tied share %", max(np.mean([t[k] for t in ties]) for k in ties[0]), flush=True)


if __name__ == "__main__":
    main()
