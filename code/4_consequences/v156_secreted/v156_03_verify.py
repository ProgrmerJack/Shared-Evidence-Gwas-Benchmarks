"""v156_03 — separate recomputation of v156_02 (error rate, repeat rate, cS2G overstatement by secretion stratum and their differences; each set and pooled). Imports nothing from v156, v152, v138 or v136 code.
Own steps: single GTEx calls rebuilt from coloc.parquet (GTEx bulk eQTL, h4 >= 0.8, cis, candidate genes; first set = genes not seen before; replication = ARIC_EA, ARIC_AA, MESA_ALL, EPIC with own filters); other-cohort calls
rebuilt from coloc.parquet (bulk eQTL of all projects but GTEx); HPA 26.0 read with the csv module (secreted = 'Secretome location' starting with 'Secreted' or equal to 'Immunoglobulin genes'); cS2G picks with and without
the GTEx strategy read from the stored npz by position in the candidate table sorted by signal and gene; gains per signal; own gene weights, own 1 Mb blocks, own bootstrap (5,000 replicates, other seed).
Compares row counts exactly, point estimates (tolerance 0.05 points) and words with analysis.json. Writes results/v156_secreted/verify.json; exit 1 if not verified.
Run: RUN_LOG_DIR=logs/v156 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v156_03_verify .venv/bin/python code/4_consequences/v156_secreted/v156_03_verify.py
"""
import csv
import glob
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

R = Path(__file__).resolve().parents[3]; O = R / "results/v156_secreted"; A1 = R / "results/v136_real_errors"; A2 = R / "results/v138_replication"; NEWBIO = Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis")))
NB = 5000; RNG = 9156; SETN = ("first protein set (UKB-PPP, Sun 2018)", "replication (ARIC, MESA, EPIC)")


def secreted():
    s = {}
    with zipfile.ZipFile(R / "Data/hpa_v26/proteinatlas.tsv.zip") as z:
        for row in csv.DictReader(io.TextIOWrapper(z.open("proteinatlas.tsv"), encoding="utf-8"), delimiter="\t"):
            if row["Ensembl"] and row["Ensembl"] not in s:
                loc = row["Secretome location"] or ""; s[row["Ensembl"]] = loc.startswith("Secreted") or loc == "Immunoglobulin genes"
    return s


def gene_sets(folder, cand, gtex):
    c = pd.read_parquet(folder / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4"]); c = c[(c.kind == "eqtl") & c.cis & (c.h4 >= 0.8) & ((c.project == "GTEx") == gtex)]
    c = c.merge(cand[["studyLocusId", "gene"]].rename(columns={"gene": "geneId"}), on=["studyLocusId", "geneId"]); return c.groupby("studyLocusId").geneId.apply(lambda x: sorted(set(x)))


def single_calls(which):
    folder = A1 if which == 0 else A2; K = pd.read_parquet(folder / "cand.parquet"); L = pd.read_parquet(folder / "loci.parquet"); g = gene_sets(folder, K, True); g = g[g.str.len() == 1].str[0]
    L = L[~L.seen] if which == 0 else L[L.study.isin(["ARIC_EA", "ARIC_AA", "MESA_ALL", "EPIC"])]; X = L[L.studyLocusId.isin(g.index)].copy(); X["call"] = X.studyLocusId.map(g)
    if which == 1:
        bad = set()
        for f in (A2 / "cand.parquet", A1 / "cand.parquet"):
            c = pd.read_parquet(f, columns=["studyLocusId", "gene", "pip_alter", "truth"]); e = c[c.truth].set_index("studyLocusId"); ok = set(e.index[e.pip_alter <= .01]); x = c[~c.truth & (c.pip_alter >= .5) & c.studyLocusId.isin(ok)]; bad |= set(zip(x.studyLocusId.map(e.gene), x.gene))
        t = pd.read_csv(glob.glob(str(R / "Data/pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); many = set(t.groupby("OlinkID").ensembl_gene_id.nunique().loc[lambda s: s > 1].index)
        st = ds.dataset(sorted(glob.glob(str(NEWBIO / "data/external/ot_25_12_l2g_prediction/study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "projectId", "traitFromSource"], filter=pc.field("projectId") == "UKB_PPP_EUR").to_pandas()
        many |= {re.search(r"(OID\d+)", a).group(1) for a, b in zip(st.studyId, st.traitFromSource) if "_" in str(b).split(":")[0]}; assays = many | set(t.pheno[t.OlinkID.isin(many)])
        X = X[[(a, b) not in bad for a, b in zip(X.gene, X.call)]]; X = X[~X.assay.isin(assays)]
    X = X[["studyLocusId", "gene", "call", "chromosome", "position"]].reset_index(drop=True); o = gene_sets(folder, K, False); oth = [o.get(s, []) for s in X.studyLocusId]; X["one"] = [len(v) == 1 for v in oth]; X["same"] = [len(v) == 1 and v[0] == c for v, c in zip(oth, X.call)]
    z = np.load(folder / "picks_cs2g.npz"); kk = K.sort_values(["studyLocusId", "gene"]).reset_index(drop=True).gene.to_numpy(); ix = pd.Series(np.arange(len(z["sl"])), index=z["sl"]); li = ix.loc[X.studyLocusId].to_numpy(); p1, p0 = kk[z["FULL"][li]], kk[z["noGTEX"][li]]
    X["over"] = ((p1 == X.call) * 1.0 - (p0 == X.call)) - ((p1 == X.gene) * 1.0 - (p0 == X.gene)); X["wrong"] = X.call != X.gene; return X


def blocks(X):
    q = X.assign(c=X.chromosome.astype(str)).sort_values(["c", "position"]); return ((q.c != q.c.shift()) | (q.position.diff() > 1_000_000)).cumsum().reindex(X.index).to_numpy()


def mean(X, M, bi, nu, v, k):
    kk = X.key[k]; w = np.zeros(len(X)); w[k] = 1.0 / kk.map(kk.value_counts()).to_numpy(); num, den = np.bincount(bi, np.asarray(v, float) * w, nu), np.bincount(bi, w, nu); return np.r_[100 * num.sum() / den.sum(), 100 * (M @ num) / (M @ den)]


def main():
    sec = secreted(); P = []
    for w in (0, 1):
        X = single_calls(w); X["set"] = SETN[w]; X["key"] = SETN[w] + "|" + X.gene; X["st"] = [("secreted" if sec[g] else "not secreted") if g in sec else "none" for g in X.gene]; P.append(X)
    P = pd.concat(P, ignore_index=True); S = json.load(open(O / "analysis.json")); res = {"rows": {}}; ok = True; g = np.random.default_rng(RNG)
    for nm in (*SETN, "pooled"):
        X = P if nm == "pooled" else P[P.set == nm].reset_index(drop=True); u, bi = np.unique(blocks(X), return_inverse=True); M = g.multinomial(len(u), np.full(len(u), 1 / len(u)), NB); s1, s0 = (X.st == "secreted").to_numpy(), (X.st == "not secreted").to_numpy(); r = {}
        for q, v, k, m in (("error rate, %", X.wrong, np.ones(len(X), bool), 10), ("repeat rate where GTEx is wrong and the others name one gene, %", X.same, (X.wrong & X.one).to_numpy(), 10), ("cS2G overstatement, points", X.over, np.ones(len(X), bool), 3.3)):
            a, b = mean(X, M, bi, len(u), v, k & s1), mean(X, M, bi, len(u), v, k & s0); d = b - a; lo, hi = np.percentile(d[1:], [2.5, 97.5]); wd = "the strata differ" if lo > 0 or hi < 0 else f"no difference of {m:g} points or more between the strata" if lo >= -m and hi <= m else "undecided"; st = S[nm][q]
            e = {"rows (own, stored)": [[int((k & s1).sum()), int((k & s0).sum())], st["rows (secreted, not secreted)"]], "secreted (own, stored)": [float(a[0]), st["secreted"]["est"]], "not secreted (own, stored)": [float(b[0]), st["not secreted"]["est"]], "difference interval (own, stored)": [[float(lo), float(hi)], st["difference (not secreted - secreted)"]["ci95"]], "word (own, stored)": [wd, st["word for the difference"]]}
            e["match"] = bool(e["rows (own, stored)"][0] == e["rows (own, stored)"][1] and abs(a[0] - st["secreted"]["est"]) <= .05 and abs(b[0] - st["not secreted"]["est"]) <= .05 and wd == st["word for the difference"]); ok &= e["match"]; r[q] = e
        res["rows"][nm] = r; print(nm, json.dumps(r), flush=True)
    res["verified"] = bool(ok); json.dump(res, open(O / "verify.json", "w"), indent=1); print("VERIFIED" if ok else "NOT VERIFIED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
