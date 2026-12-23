"""v157_03 — separate recomputation of the pooled rows of v157_02 (error rate by size bin, large - small, middle - small, the restricted comparison, repeat rate large - small, single-cell - bulk, OneK1K - bulk) and of the bin counts
of v157_01. Imports nothing from v157, v152, v138 or v136 code. Own steps: Open Targets 25.12 study table -> dataset (QTS | biosample | condition | nSamples), tissue label and study type from the eQTL Catalogue r8 metadata
(match on study, tissue, condition, else study and tissue); blood/immune rule of the stage; dataset calls from coloc.parquet (kinds eqtl / sceqtl, h4 >= 0.8, cis, candidate genes); signals of both sets with own filters (first set:
genes not seen before; replication: ARIC_EA, ARIC_AA, MESA_ALL, EPIC without several-gene assays; named altering-variant pairs dropped); GTEx single calls from coloc for the repeat rate; tercile cut points; own gene weights,
own 1 Mb blocks over the pooled signals, own bootstrap (5,000 replicates, other seed). Tolerance 0.05 points for estimates; words must be equal. Writes results/v157_eqtl_scale/verify.json; exit 1 if not verified.
Run: RUN_LOG_DIR=logs/v157 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v157_03_verify .venv/bin/python code/4_consequences/v157_eqtl_scale/v157_03_verify.py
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

R = Path(__file__).resolve().parents[3]; O = R / "results/v157_eqtl_scale"; A1 = R / "results/v136_real_errors"; A2 = R / "results/v138_replication"; NEWBIO = Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis"))); OTX = NEWBIO / "data/external/ot_25_12_l2g_prediction"
NB = 5000; RNG = 9157; KW = ("monocyte", "neutrophil", "platelet", "b cell", "t cell", "nk cell", "treg", "th1", "th2", "th17", "tfh", "tcm", "tem", "dendritic", "mait", "ctl")


def study_table():
    st = ds.dataset(sorted(glob.glob(str(OTX / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "projectId", "studyType", "summarystatsLocation", "nSamples", "biosampleId", "condition"]).to_pandas(); st = st[st.studyType.isin(["eqtl", "sceqtl"])].copy()
    st["qts"] = [re.search(r"QTS\d+", x).group(0) if isinstance(x, str) and re.search(r"QTS\d+", x) else None for x in st.summarystatsLocation]; st["ds_key"] = [f"{q if q else p}|{b}|{c}|{int(n)}" for q, p, b, c, n in zip(st.qts, st.projectId, st.biosampleId.fillna("?"), st.condition.fillna("?"), st.nSamples)]
    m = pd.read_csv(R / "Data/eqtl_catalogue_r8_meta/dataset_metadata.tsv", sep="\t"); full = {}; part = {}
    for r in m.itertuples():
        full.setdefault((r.study_id, r.tissue_id, r.condition_label), (r.tissue_label, r.study_type)); part.setdefault((r.study_id, r.tissue_id), (r.tissue_label, r.study_type))
    lab = [full.get((q, b, c)) or part.get((q, b)) for q, b, c in zip(st.qts, st.biosampleId, st.condition)]; st["tissue"] = [x[0] if x else None for x in lab]; st["stype"] = [x[1] if x else None for x in lab]
    def bi(t):
        if not isinstance(t, str):
            return False
        t = t.lower(); return t == "blood" or (any(re.search(r"\b" + re.escape(k) + r"\b", t) for k in KW) and not re.search("lcl|macrophage|microglia", t))
    st["bi"] = st.tissue.map(bi); return st[["studyId", "projectId", "ds_key", "nSamples", "stype", "bi"]]


def signal_set(which):
    folder = A1 if which == 0 else A2; K = pd.read_parquet(folder / "cand.parquet", columns=["studyLocusId", "gene", "pip_alter", "truth"]); L = pd.read_parquet(folder / "loci.parquet"); bad = set()
    if which == 0:
        L = L[~L.seen]
    else:
        t = pd.read_csv(glob.glob(str(R / "Data/pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); many = set(t.groupby("OlinkID").ensembl_gene_id.nunique().loc[lambda s: s > 1].index)
        st = ds.dataset(sorted(glob.glob(str(OTX / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "projectId", "traitFromSource"], filter=pc.field("projectId") == "UKB_PPP_EUR").to_pandas()
        many |= {re.search(r"(OID\d+)", a).group(1) for a, b in zip(st.studyId, st.traitFromSource) if "_" in str(b).split(":")[0]}; assays = many | set(t.pheno[t.OlinkID.isin(many)]); L = L[L.study.isin(["ARIC_EA", "ARIC_AA", "MESA_ALL", "EPIC"]) & ~L.assay.isin(assays)]
        for f in (A2 / "cand.parquet", A1 / "cand.parquet"):
            c = pd.read_parquet(f, columns=["studyLocusId", "gene", "pip_alter", "truth"]); e = c[c.truth].set_index("studyLocusId"); ok = set(e.index[e.pip_alter <= .01]); x = c[~c.truth & (c.pip_alter >= .5) & c.studyLocusId.isin(ok)]; bad |= set(zip(x.studyLocusId.map(e.gene), x.gene))
    return folder, K, L[["studyLocusId", "gene", "chromosome", "position"]].reset_index(drop=True), bad


def rows(which, st):
    folder, K, L, bad = signal_set(which); C = pd.read_parquet(folder / "coloc.parquet", columns=["studyLocusId", "study", "geneId", "kind", "project", "cis", "h4"]); C = C[C.studyLocusId.isin(set(L.studyLocusId))]; present = set(C.study[C.kind.isin(["eqtl", "sceqtl"])])
    cand = set(zip(K.studyLocusId, K.gene)); C = C[C.cis & (C.h4 >= 0.8) & [(a, b) in cand for a, b in zip(C.studyLocusId, C.geneId)]]
    g = C[(C.kind == "eqtl") & (C.project == "GTEx")].groupby("studyLocusId").geneId.apply(lambda x: sorted(set(x))); g = g[g.str.len() == 1].str[0]
    E = C[C.kind.isin(["eqtl", "sceqtl"])].merge(st[["studyId", "ds_key"]], left_on="study", right_on="studyId"); X = E.groupby(["ds_key", "studyLocusId"]).geneId.apply(lambda x: sorted(set(x))).rename("genes").reset_index().merge(L, on="studyLocusId")
    X = X[X.genes.str.len() == 1].copy(); X["call"] = X.genes.str[0]; X = X[[(a, b) not in bad for a, b in zip(X.gene, X.call)]]; gtx = g.reindex(X.studyLocusId).to_numpy(object); enc = X.gene.to_numpy(object)
    if which == 1:  # the GTEx call of a signal enters the repeat rate only if it is not a named pair
        gtx = np.array([c if isinstance(c, str) and (e, c) not in bad else None for c, e in zip(gtx, enc)], object)
    X["gw"] = [isinstance(c, str) and c != e for c, e in zip(gtx, enc)]; X["same"] = X.gw & (X.call.to_numpy(object) == gtx); X["wrong"] = X.call != X.gene; X["setw"] = which; return X, present


def blocks(X):
    u = X.drop_duplicates(["setw", "studyLocusId"])[["setw", "studyLocusId", "chromosome", "position"]].assign(c=lambda d: d.chromosome.astype(str)).sort_values(["c", "position"]); u["b"] = ((u.c != u.c.shift()) | (u.position.diff() > 1_000_000)).cumsum()
    return pd.Series(u.b.to_numpy(), index=pd.MultiIndex.from_frame(u[["setw", "studyLocusId"]])).reindex(pd.MultiIndex.from_frame(X[["setw", "studyLocusId"]])).to_numpy()


def word(d, kind):
    lo, hi = np.percentile(d[1:], [2.5, 97.5]); less, more = {"err": ("larger maps err less", "larger maps err more"), "rep": ("larger maps repeat GTEx errors less", "larger maps repeat GTEx errors more"), "sc": ("single-cell maps err less", "single-cell maps err more")}[kind]
    return less if hi < 0 else more if lo > 0 else "no detectable change" if lo >= -10 and hi <= 10 else "undecided"


def main():
    st = study_table(); parts = []; present = set()
    for w in (0, 1):
        X, p = rows(w, st); parts.append(X); present |= p
    X = pd.concat(parts, ignore_index=True); meta = st.drop_duplicates("ds_key").set_index("ds_key"); X["n"] = X.ds_key.map(meta.nSamples).astype(float); X["stype"] = X.ds_key.map(meta.stype); X["bi"] = X.ds_key.map(meta.bi).fillna(False).astype(bool); X["proj"] = X.ds_key.map(meta.projectId)
    bb = st[st.bi & (st.stype == "bulk") & st.studyId.isin(present)].drop_duplicates("ds_key"); q = np.quantile(bb.nSamples.astype(float), [1 / 3, 2 / 3]); X["bin"] = np.where(X.bi & (X.stype == "bulk"), np.where(X.n <= q[0], "small", np.where(X.n <= q[1], "middle", "large")), "")
    X["key"] = X.setw.astype(str) + "|" + X.gene; u, bi = np.unique(blocks(X), return_inverse=True); M = np.random.default_rng(RNG).multinomial(len(u), np.full(len(u), 1 / len(u)), NB)
    def mean(v, k):
        kk = X.key[k]; w = np.zeros(len(X)); w[k] = 1.0 / kk.map(kk.value_counts()).to_numpy(); num, den = np.bincount(bi, np.asarray(v, float) * w, len(u)), np.bincount(bi, w, len(u)); return np.r_[100 * num.sum() / den.sum(), 100 * (M @ num) / (M @ den)]
    wr, bn = X.wrong.to_numpy(), X.bin.to_numpy(); e = {b: mean(wr, bn == b) for b in ("small", "middle", "large")}; per = X[bn != ""].groupby(["setw", "studyLocusId"]).bin.nunique(); allb = pd.MultiIndex.from_frame(X[["setw", "studyLocusId"]]).isin(per.index[per == 3])
    rs = {b: mean(wr, (bn == b) & allb) for b in ("small", "large")}; rk = X.gw.to_numpy() & (X.proj != "GTEx").to_numpy(); rp = {b: mean(X.same.to_numpy(), rk & (bn == b)) for b in ("small", "large")}
    bulk, sc, ok1 = X.bi.to_numpy() & (X.stype == "bulk").to_numpy(), X.bi.to_numpy() & (X.stype == "single-cell").to_numpy(), X.bi.to_numpy() & (X.proj == "OneK1K").to_numpy(); eb, es, eo = mean(wr, bulk), mean(wr, sc), mean(wr, ok1)
    S = json.load(open(O / "analysis.json"))["PRIMARY: both sets pooled"]; C = json.load(open(O / "counts.json")); own = {"cut points": [list(map(float, q)), C["tercile cut points (sample size)"]], "single calls per bin": [[int((bn == b).sum()) for b in ("small", "middle", "large")], [C["bins"][b]["single calls"] for b in ("small", "middle", "large")]]}
    cmp = {"error small": (e["small"], S["error rate, %"]["small"]["est"], None), "error middle": (e["middle"], S["error rate, %"]["middle"]["est"], None), "error large": (e["large"], S["error rate, %"]["large"]["est"], None),
           "large - small": (e["large"] - e["small"], S["PRIMARY: error rate, large - small"]["est"], (word(e["large"] - e["small"], "err"), S["PRIMARY: error rate, large - small"]["word"])), "middle - small": (e["middle"] - e["small"], S["error rate, middle - small"]["est"], (word(e["middle"] - e["small"], "err"), S["error rate, middle - small"]["word"])),
           "restricted large - small": (rs["large"] - rs["small"], S["restricted to signals with a single call in every bin"]["large - small"]["est"], (word(rs["large"] - rs["small"], "err"), S["restricted to signals with a single call in every bin"]["word"])),
           "repeat large - small": (rp["large"] - rp["small"], S["repeat rate, large - small"]["est"], (word(rp["large"] - rp["small"], "rep"), S["repeat rate, large - small"]["word"])), "single-cell - bulk": (es - eb, S["single-cell - bulk"]["est"], (word(es - eb, "sc"), S["single-cell - bulk"]["word"])), "OneK1K - bulk": (eo - eb, S["OneK1K - bulk"]["est"], (word(eo - eb, "sc"), S["OneK1K - bulk"]["word"]))}
    res = {"counts (own, stored)": own, "rows": {}}; ok = own["cut points"][0] == own["cut points"][1] and own["single calls per bin"][0] == own["single calls per bin"][1]
    for k, (a, b, w) in cmp.items():
        r = {"estimate (own, stored)": [float(a[0]), b], "interval (own)": [float(x) for x in np.percentile(a[1:], [2.5, 97.5])]}
        if w:
            r["word (own, stored)"] = list(w)
        r["match"] = bool(abs(a[0] - b) <= .05 and (not w or w[0] == w[1])); ok &= r["match"]; res["rows"][k] = r
    res["verified"] = bool(ok); json.dump(res, open(O / "verify.json", "w"), indent=1); print(json.dumps(res, indent=1)); print("VERIFIED" if ok else "NOT VERIFIED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
