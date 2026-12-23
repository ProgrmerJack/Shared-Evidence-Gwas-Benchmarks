"""v154_03 — separate recomputation of v154_02 (primary: silence filled by the nearest gene). Imports nothing from v154, v152, v138 or v136 code.
Own steps from the stage tables: single GTEx calls rebuilt from coloc.parquet (GTEx bulk eQTL, h4 >= 0.8, cis, gene among the signal's candidates); first set = loci of genes not seen before (1,568 expected);
replication = ARIC_EA, ARIC_AA, MESA_ALL, EPIC with own filters (called gene carrying a protein-altering variant with PIP >= 0.5 at a signal of the encoding gene whose own altering PIP <= 0.01, in either set's candidates;
assays standing for several genes from the EPIC target file and UKB-PPP trait names); picks read from the stored npz files by position in the candidate table sorted by signal and gene; nearest gene = rank 0 (checked against
smallest body distance, then TSS distance, then id); FLAMES without a pick -> nearest. Own gene weights, own 1 Mb blocks per set, own bootstrap (5,000 replicates, other seed; seeds of L2G resampled by multinomial weights).
Compares counts, point estimates (tolerance 0.05 points) and words with analysis.json. Writes results/v154_wrong_winner/verify.json; exit 1 if not verified.
Run: RUN_LOG_DIR=logs/v154 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v154_03_verify .venv/bin/python code/4_consequences/v154_wrong_winner/v154_03_verify.py
"""
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

R = Path(__file__).resolve().parents[3]; O = R / "results/v154_wrong_winner"; A1 = R / "results/v136_real_errors"; A2 = R / "results/v138_replication"; NEWBIO = Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis")))
NB = 5000; RNG = 9154; NSEED = 20; STUDIES = ("ARIC_EA", "ARIC_AA", "MESA_ALL", "EPIC"); SETN = ("first protein set (UKB-PPP, Sun 2018)", "replication (ARIC, MESA, EPIC)")


def gtex_single(folder, cand):
    c = pd.read_parquet(folder / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4"]); c = c[(c.kind == "eqtl") & (c.project == "GTEx") & c.cis & (c.h4 >= 0.8)]
    c = c.merge(cand[["studyLocusId", "gene"]].rename(columns={"gene": "geneId"}), on=["studyLocusId", "geneId"]); n = c.groupby("studyLocusId").geneId.nunique(); one = n[n == 1].index; return c[c.studyLocusId.isin(one)].drop_duplicates("studyLocusId").set_index("studyLocusId").geneId


def signals(which):
    if which == 0:
        L = pd.read_parquet(A1 / "loci.parquet"); L = L[~L.seen]; K = pd.read_parquet(A1 / "cand.parquet"); g = gtex_single(A1, K); X = L[L.studyLocusId.isin(g.index)][["studyLocusId", "gene", "chromosome", "position"]].copy(); X["call"] = X.studyLocusId.map(g); return X.reset_index(drop=True), K
    L = pd.read_parquet(A2 / "loci.parquet"); L = L[L.study.isin(STUDIES)]; K = pd.read_parquet(A2 / "cand.parquet"); g = gtex_single(A2, K); X = L[L.studyLocusId.isin(g.index)][["studyLocusId", "gene", "chromosome", "position", "assay"]].copy(); X["call"] = X.studyLocusId.map(g)
    bad_pairs = set()
    for f in (A2 / "cand.parquet", A1 / "cand.parquet"):
        c = pd.read_parquet(f, columns=["studyLocusId", "gene", "pip_alter", "truth"]); enc = c[c.truth].set_index("studyLocusId"); ok = set(enc.index[enc.pip_alter <= .01]); x = c[~c.truth & (c.pip_alter >= .5) & c.studyLocusId.isin(ok)]; bad_pairs |= set(zip(x.studyLocusId.map(enc.gene), x.gene))
    t = pd.read_csv(glob.glob(str(R / "Data/pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); many = set(t.groupby("OlinkID").ensembl_gene_id.nunique().loc[lambda s: s > 1].index)
    st = ds.dataset(sorted(glob.glob(str(NEWBIO / "data/external/ot_25_12_l2g_prediction/study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "projectId", "traitFromSource"], filter=pc.field("projectId") == "UKB_PPP_EUR").to_pandas()
    many |= {re.search(r"(OID\d+)", a).group(1) for a, b in zip(st.studyId, st.traitFromSource) if "_" in str(b).split(":")[0]}; bad = many | set(t.pheno[t.OlinkID.isin(many)])
    X = X[[(a, b) not in bad_pairs for a, b in zip(X.gene, X.call)]]; X = X[~X.assay.isin(bad)].drop(columns="assay"); return X.reset_index(drop=True), K


def picks(folder, K, X, which):
    kk = K.sort_values(["studyLocusId", "gene"]).reset_index(drop=True); gene = kk.gene.to_numpy(); n0 = kk[kk["rank"] == 0].set_index("studyLocusId").gene
    alt = kk.sort_values(["studyLocusId", "dbody", "dtss", "gene"]).drop_duplicates("studyLocusId").set_index("studyLocusId").gene; agree = float((n0.loc[X.studyLocusId].to_numpy() == alt.loc[X.studyLocusId].to_numpy()).mean())
    near = n0.loc[X.studyLocusId].to_numpy(object); P = {"nearest": np.repeat(near[:, None], NSEED, 1)}; z = np.load(folder / "picks_cs2g.npz"); ix = pd.Series(np.arange(len(z["sl"])), index=z["sl"]); li = ix.loc[X.studyLocusId].to_numpy()
    P["cS2G"] = np.repeat(gene[z["FULL"][li]][:, None], NSEED, 1); zl = np.load(folder / "picks_l2g.npz")
    if which == 0:
        P["L2G"] = np.stack([gene[zl[f"BASE|{j}"][li]] for j in range(NSEED)], 1); zf = np.load(folder / "picks_flames.npz"); f = zf["FULL"][li]; P["FLAMES"] = np.repeat(np.where(f >= 0, gene[np.maximum(f, 0)], near)[:, None], NSEED, 1); has = np.ones(len(X), bool)
    else:
        kl = pd.read_parquet(folder / "in_l2g/cand.parquet", columns=["studyLocusId", "gene"]).sort_values(["studyLocusId", "gene"]).reset_index(drop=True); il = pd.Series(np.arange(len(zl["sl"])), index=zl["sl"]); has = X.studyLocusId.isin(set(zl["sl"])).to_numpy(); L2 = np.full((len(X), NSEED), None, object)
        for j in range(NSEED):
            L2[has, j] = kl.gene.to_numpy()[zl[f"BASE|{j}"][il.loc[X.studyLocusId[has]].to_numpy()]]
        P["L2G"] = L2
    return P, has, agree


def blocks(X):
    q = X.assign(c=X.chromosome.astype(str)).sort_values(["c", "position"]); return ((q.c != q.c.shift()) | (q.position.diff() > 1_000_000)).cumsum().reindex(X.index).to_numpy()


def boot(X, vals, g):
    """vals: dict name -> rows x seeds. Gene-weighted mean in points, replicates over 1 Mb blocks and seeds."""
    w = 1.0 / X.gene.map(X.gene.value_counts()).to_numpy(); u, bi = np.unique(blocks(X), return_inverse=True); M = g.multinomial(len(u), np.full(len(u), 1 / len(u)), NB); S = g.multinomial(NSEED, np.full(NSEED, 1 / NSEED), NB) / NSEED; den = M @ np.bincount(bi, w, len(u)); o = {}
    for k, v in vals.items():
        T = np.zeros((len(u), NSEED)); np.add.at(T, bi, v * w[:, None]); o[k] = np.r_[100 * T.sum() / NSEED / w.sum(), 100 * ((M @ T) * S).sum(1) / den]
    return o


def word(a, b):
    la, ha = np.percentile(a[1:], [2.5, 97.5]); lb, hb = np.percentile(b[1:], [2.5, 97.5])
    if (la > 0 and hb < 0) or (ha < 0 and lb > 0):
        return "winner flips"
    if a[0] * b[0] < 0:
        return "ranking changes sign, undecided"
    return "same winner" if (la > 0 and lb > 0) or (ha < 0 and hb < 0) else "undecided"


def main():
    st = json.load(open(O / "analysis.json"))["PRIMARY: silence filled by the nearest gene"]; res = {"rows": {}}; ok = True; g = np.random.default_rng(RNG)
    for which in (0, 1):
        X, K = signals(which); P, has, agree = picks(A1 if which == 0 else A2, K, X, which); nm = SETN[which]; res["rows"][nm] = {"single GTEx calls (own)": len(X), "nearest = rank 0 agrees with own nearest, share": agree}
        for pr, s in st[nm].items():
            m1, m2 = pr.split(" vs "); k = has if "L2G" in (m1, m2) else np.ones(len(X), bool); Q = X[k].reset_index(drop=True); c = Q.call.to_numpy(object)[:, None]; t = Q.gene.to_numpy(object)[:, None]; p1, p2 = P[m1][k], P[m2][k]
            b = boot(Q, {"da": (p1 == c) * 1.0 - (p2 == c), "db": (p1 == t) * 1.0 - (p2 == t)}, g); did = b["da"] - b["db"]; wd = word(b["da"], b["db"])
            r = {"signals (own, stored)": [len(Q), s["signals"]], "d_a (own, stored)": [float(b["da"][0]), s["d_a: M1 - M2 judged by the call-built label"]["est"]], "d_b (own, stored)": [float(b["db"][0]), s["d_b: M1 - M2 judged by the encoding gene"]["est"]],
                 "DiD (own, stored)": [float(did[0]), s["DiD = d_a - d_b"]["est"]], "DiD interval (own, stored)": [[float(x) for x in np.percentile(did[1:], [2.5, 97.5])], s["DiD = d_a - d_b"]["ci95"]], "word (own, stored)": [wd, s["word"]]}
            r["match"] = bool(r["signals (own, stored)"][0] == r["signals (own, stored)"][1] and all(abs(r[x][0] - r[x][1]) <= .05 for x in ("d_a (own, stored)", "d_b (own, stored)", "DiD (own, stored)")) and wd == s["word"]); ok &= r["match"]; res["rows"][nm][pr] = r; print(nm, pr, json.dumps(r), flush=True)
    res["verified"] = bool(ok and res["rows"][SETN[0]]["single GTEx calls (own)"] == 1568 and res["rows"][SETN[1]]["single GTEx calls (own)"] == 2221); O.mkdir(exist_ok=True); json.dump(res, open(O / "verify.json", "w"), indent=1); print("VERIFIED" if res["verified"] else "NOT VERIFIED"); sys.exit(0 if res["verified"] else 1)


if __name__ == "__main__":
    main()
