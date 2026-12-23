"""v155_03 — separate recomputation of v155_01 / v155_02 (class counts, class shares, repeat rates per class and the two contrasts, per set and pooled). Imports nothing from v155, v152, v138 or v136 code.
Own steps: wrong single GTEx calls rebuilt from coloc.parquet (GTEx bulk eQTL, h4 >= 0.8, cis, candidate genes; first set = genes not seen before; replication = ARIC_EA, ARIC_AA, MESA_ALL, EPIC with own filters for named
altering-variant pairs and several-gene assays); other-cohort calls rebuilt from coloc.parquet (bulk eQTL of every project but GTEx, same rule); classes from coloc.parquet and the Open Targets 25.12 study and credible-set
tables read here (eQTL = kinds eqtl / sceqtl, not trans; window 1 Mb around the pQTL lead); own gene weights, own 1 Mb blocks (per set; pooled over both sets), own bootstrap (5,000 replicates, other seed).
Compares class counts exactly and shares / repeat rates (tolerance 0.05 points) and words with counts.json / analysis.json. Writes results/v155_error_classes/verify.json; exit 1 if not verified.
Run: RUN_LOG_DIR=logs/v155 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v155_03_verify .venv/bin/python code/4_consequences/v155_error_classes/v155_03_verify.py
"""
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

R = Path(__file__).resolve().parents[3]; O = R / "results/v155_error_classes"; A1 = R / "results/v136_real_errors"; A2 = R / "results/v138_replication"; NEWBIO = Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis"))); OTX = NEWBIO / "data/external/ot_25_12_l2g_prediction"
NB = 5000; RNG = 9155; SETN = ("first protein set (UKB-PPP, Sun 2018)", "replication (ARIC, MESA, EPIC)")


def calls(folder, cand, gtex):
    c = pd.read_parquet(folder / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4"]); c = c[(c.kind == "eqtl") & c.cis & (c.h4 >= 0.8) & ((c.project == "GTEx") == gtex)]
    c = c.merge(cand[["studyLocusId", "gene"]].rename(columns={"gene": "geneId"}), on=["studyLocusId", "geneId"]); return c.groupby("studyLocusId").geneId.apply(lambda x: sorted(set(x)))


def wrong_calls(which):
    folder = A1 if which == 0 else A2; K = pd.read_parquet(folder / "cand.parquet"); L = pd.read_parquet(folder / "loci.parquet"); g = calls(folder, K, True); g = g[g.str.len() == 1].str[0]
    if which == 0:
        L = L[~L.seen]
    else:
        L = L[L.study.isin(["ARIC_EA", "ARIC_AA", "MESA_ALL", "EPIC"])]
    X = L[L.studyLocusId.isin(g.index)].copy(); X["call"] = X.studyLocusId.map(g)
    if which == 1:
        bad = set()
        for f in (A2 / "cand.parquet", A1 / "cand.parquet"):
            c = pd.read_parquet(f, columns=["studyLocusId", "gene", "pip_alter", "truth"]); e = c[c.truth].set_index("studyLocusId"); ok = set(e.index[e.pip_alter <= .01]); x = c[~c.truth & (c.pip_alter >= .5) & c.studyLocusId.isin(ok)]; bad |= set(zip(x.studyLocusId.map(e.gene), x.gene))
        t = pd.read_csv(glob.glob(str(R / "Data/pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); many = set(t.groupby("OlinkID").ensembl_gene_id.nunique().loc[lambda s: s > 1].index)
        st = ds.dataset(sorted(glob.glob(str(OTX / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "projectId", "traitFromSource"], filter=pc.field("projectId") == "UKB_PPP_EUR").to_pandas()
        many |= {re.search(r"(OID\d+)", a).group(1) for a, b in zip(st.studyId, st.traitFromSource) if "_" in str(b).split(":")[0]}; assays = many | set(t.pheno[t.OlinkID.isin(many)])
        X = X[[(a, b) not in bad for a, b in zip(X.gene, X.call)]]; X = X[~X.assay.isin(assays)]
    o = calls(folder, K, False); X = X[X.call != X.gene][["studyLocusId", "gene", "call", "chromosome", "position"]].reset_index(drop=True); X["oth"] = [o.get(s, []) for s in X.studyLocusId]; return folder, X


def classes(folder, X):
    st = ds.dataset(sorted(glob.glob(str(OTX / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "geneId", "studyType"]).to_pandas(); st = st[st.studyType.isin(["eqtl", "sceqtl"]) & st.geneId.isin(set(X.gene))].drop_duplicates("studyId")
    cs = ds.dataset(sorted(glob.glob(str(OTX / "credible_set_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "chromosome", "position", "isTransQtl"], filter=pc.field("studyId").isin(pa.array(sorted(st.studyId)))).to_pandas()
    cs = cs[cs.isTransQtl != True].merge(st[["studyId", "geneId"]], on="studyId"); grp = dict(tuple(cs.groupby("geneId")))  # noqa: E712
    c = pd.read_parquet(folder / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "cis", "h4"]); c = c[c.kind.isin(["eqtl", "sceqtl"])]; key = set(zip(X.studyLocusId, X.gene)); c = c[[(a, b) in key for a, b in zip(c.studyLocusId, c.geneId)]]
    hc = c[c.cis].groupby("studyLocusId").h4.max(); only_trans = set(c.studyLocusId) - set(hc.index); out = []
    for s, t, ch, p in zip(X.studyLocusId, X.gene, X.chromosome.astype(str), X.position):
        if pd.isna(p) or s in only_trans:
            out.append("d"); continue
        if s in hc.index:
            out.append("e" if hc[s] >= 0.8 else "b"); continue
        x = grp.get(t); out.append("c" if x is not None and ((x.chromosome.astype(str) == ch) & ((x.position - p).abs() <= 1_000_000)).any() else "a")
    return out


def blocks(X):
    q = X.assign(c=X.chromosome.astype(str)).sort_values(["c", "position"]); return ((q.c != q.c.shift()) | (q.position.diff() > 1_000_000)).cumsum().reindex(X.index).to_numpy()


class Boot:
    def __init__(self, X):
        self.key = X.key.to_numpy(); u, self.bi = np.unique(blocks(X), return_inverse=True); self.nu = len(u); self.M = np.random.default_rng(RNG).multinomial(self.nu, np.full(self.nu, 1 / self.nu), NB)

    def mean(self, v, k):
        kk = pd.Series(self.key[k]); w = np.zeros(len(k)); w[k] = 1.0 / kk.map(kk.value_counts()).to_numpy(); v = np.asarray(v, float); num = np.bincount(self.bi, v * w, self.nu); den = np.bincount(self.bi, w, self.nu); return np.r_[100 * num.sum() / den.sum(), 100 * (self.M @ num) / (self.M @ den)]


def word(d):
    lo, hi = np.percentile(d[1:], [2.5, 97.5]); return "repeat rates differ between the classes" if lo > 0 or hi < 0 else "no difference of 20 points or more between the classes" if lo >= -20 and hi <= 20 else "undecided"


def main():
    parts = []
    for w in (0, 1):
        folder, X = wrong_calls(w); X["cls"] = classes(folder, X); X["set"] = SETN[w]; X["key"] = SETN[w] + "|" + X.gene; parts.append(X)
    P = pd.concat(parts, ignore_index=True); C = json.load(open(O / "counts.json"))["sets"]; S = json.load(open(O / "analysis.json")); res = {"rows": {}}; ok = True
    for nm in (*SETN, "pooled"):
        X = P if nm == "pooled" else P[P.set == nm].reset_index(drop=True); B = Boot(X); one = X.oth.map(len).eq(1).to_numpy(); same = np.array([len(o) == 1 and o[0] == c for o, c in zip(X.oth, X.call)]); has = np.array([c in o for o, c in zip(X.oth, X.call)]); r = {"wrong calls (own, stored)": [len(X), C[nm]["wrong calls"]]}
        for c in "abcde":
            k = (X.cls == c).to_numpy(); sc = C[nm]["classes"][c]; sa = S[nm]["classes"][c]; m = {"calls (own, stored)": [int(k.sum()), sc["calls"]], "share (own, stored)": [float(B.mean(k, np.ones(len(X), bool))[0]), sc["share, % (gene-weighted)"]["est"]]}
            if "(i) same wrong gene where the others name one gene, %" in sa:
                m["(i) (own, stored)"] = [float(B.mean(same, k & one)[0]), sa["(i) same wrong gene where the others name one gene, %"]["est"]]
            if "(ii) the others name the called gene, %" in sa:
                m["(ii) (own, stored)"] = [float(B.mean(has, k)[0]), sa["(ii) the others name the called gene, %"]["est"]]
            m["match"] = bool(m["calls (own, stored)"][0] == m["calls (own, stored)"][1] and all(abs(v[0] - v[1]) <= .05 for kk, v in m.items() if kk.startswith(("share", "(i)", "(ii)")))); ok &= m["match"]; r[c] = m
        for cn, g1, g2 in (("class c minus class e", "c", "e"), ("class c minus classes a and b", "c", "ab")):
            if cn in S[nm]:
                d = B.mean(same, X.cls.isin(list(g1)).to_numpy() & one) - B.mean(same, X.cls.isin(list(g2)).to_numpy() & one); m = {"difference (own, stored)": [float(d[0]), S[nm][cn]["difference of (i), points"]["est"]], "interval (own)": [float(x) for x in np.percentile(d[1:], [2.5, 97.5])], "word (own, stored)": [word(d), S[nm][cn]["word"]]}
                m["match"] = bool(abs(m["difference (own, stored)"][0] - m["difference (own, stored)"][1]) <= .05 and m["word (own, stored)"][0] == m["word (own, stored)"][1]); ok &= m["match"]; r[cn] = m
        ok &= r["wrong calls (own, stored)"][0] == r["wrong calls (own, stored)"][1]; res["rows"][nm] = r; print(nm, json.dumps(r), flush=True)
    res["verified"] = bool(ok); json.dump(res, open(O / "verify.json", "w"), indent=1); print("VERIFIED" if ok else "NOT VERIFIED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
