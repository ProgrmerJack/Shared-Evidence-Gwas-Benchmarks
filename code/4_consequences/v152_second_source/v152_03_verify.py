"""v152_03 — separate recomputation of the primary of v152_02 (pooled Delta_external, with Delta_GTEx and the share removed, per set and pooled). Imports nothing from v152, v136 or v138 code.
Own steps from the stage tables and raw files: signals (v136 loci of new genes; v138 loci of ARIC, MESA_ALL, EPIC with own filters for named cases and several-gene assays), colocalisation calls from coloc.parquet
(h4 >= 0.8, cis, candidate genes; GTEx bulk eQTL and other bulk eQTL projects without Lepik_2017 and Kasela_2017), own cS2G scorer on the raw cS2G_UKBB SGscore files (published weights, per-SNP normalisation,
3 decimals, PIP-weighted sum over the credible set; hg38 -> hg19 by pyliftover with 0-based coordinates; symbols -> Ensembl ids from the Open Targets target table), own picks (best score, ties and silence to the gene
nearest by body, then TSS, then id), own gene weights, own 1 Mb blocks over the pooled signals, own bootstrap (5,000 replicates, other seed). Compares counts, picks with the stored picks, point estimates and words with
analysis.json. Writes results/v152_second_source/verify.json; exit 1 if a word or a count differs or a point estimate differs by more than 0.05 points.
Run: RUN_LOG_DIR=logs/v152 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v152_03_verify .venv/bin/python code/4_consequences/v152_second_source/v152_03_verify.py
"""
import glob
import gzip
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from pyliftover import LiftOver

R = Path(__file__).resolve().parents[3]; O = R / "results/v152_second_source"; A1 = R / "results/v136_real_errors"; A2 = R / "results/v138_replication"; NEWBIO = Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis"))); CS = NEWBIO / "data/external/cs2g/cS2G_UKBB"
WT = {"Exon": 100.0, "Promoter": 100.0, "GTeX_Finemapped": 7.5, "eQTLGen_Finemapped": 25.0, "EpiMap": 1.9, "ABC": 1.0, "Cicero": 1.0}; DROP = {"Lepik_2017", "Kasela_2017"}; STUDIES = {"EPIC", "MESA_ALL", "ARIC_EA", "ARIC_AA"}; NB = 5000; RNG = 7150


def calls(folder, cand):
    """Per signal: the set of genes GTEx names and the set the other bulk cohorts name."""
    c = pd.read_parquet(folder / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4"]); c = c[(c.kind == "eqtl") & c.cis & (c.h4 >= 0.8) & c.geneId.notna()]
    ok = set(zip(cand.studyLocusId, cand.gene)); c = c[[(a, b) in ok for a, b in zip(c.studyLocusId, c.geneId)]]
    g = c[c.project == "GTEx"].groupby("studyLocusId").geneId.apply(lambda x: frozenset(x)); o = c[(c.project != "GTEx") & ~c.project.isin(DROP)].groupby("studyLocusId").geneId.apply(lambda x: frozenset(x)); return g, o


def symbols():
    """cS2G symbol -> Ensembl id by the gene names of GENCODE v38, the annotation of the candidate tables (protein-coding genes, autosomes and X; first line wins for a repeated name).
    The Open Targets 25.12 target table was tried first and is wrong for this: it renames genes the 2022 cS2G release still calls by older names (C7orf50, C10orf99) and moves CAST to a new id."""
    m = {}
    with gzip.open(NEWBIO / "data/external/ensembl/gencode.v38.annotation.gtf.gz", "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            p = line.split("\t", 8)
            if p[2] == "gene" and 'gene_type "protein_coding"' in p[8] and p[0].replace("chr", "") in {*map(str, range(1, 23)), "X"}:
                m.setdefault(re.search(r'gene_name "([^"]+)"', p[8]).group(1), re.search(r'gene_id "([^".]+)', p[8]).group(1))
    return m


def cs2g_scores(var):
    """var: studyLocusId, variantId (chr_pos_...), pip. Returns studyLocusId, gene, full, nog (PIP-weighted normalised cS2G score with all strategies / without GTEx)."""
    lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); pos = {}
    for v in var.variantId.unique():
        c, p = v.split("_")[:2]
        if p.isdigit():
            r = lo.convert_coordinate("chr" + c, int(p) - 1)
            if r and r[0][0] == "chr" + c:
                pos[v] = (c, r[0][1] + 1)
    want = {}
    for v, (c, p) in pos.items():
        want.setdefault(c, set()).add(p)
    rs = {}
    with gzip.open(CS / "allsnps.txt.gz", "rt") as fh:
        for line in fh:
            a = line.split()
            if len(a) >= 3 and ":" not in a[0] and a[1] in want and int(a[2]) in want[a[1]]:
                rs[a[0]] = int(a[2])
    sc = {}  # (chrom, hg19 pos) -> list of per-SNP dicts {symbol: (full, nog)}
    for c in sorted(want, key=int):
        cur, rows = None, []

        def flush(s, rows):
            if s is None or not rows:
                return
            p = int(s.split(":")[1].split("_")[0]) if ":" in s else rs.get(s, -1)
            if p not in want[c]:
                return
            f = {g: sum(WT[k] * x for k, x in d.items()) for g, d in rows}; n = {g: f[g] - WT["GTeX_Finemapped"] * d.get("GTeX_Finemapped", 0.0) for g, d in rows}; F, N = max(sum(f.values()), 1.0), max(sum(n.values()), 1.0)
            sc.setdefault((c, p), []).append({g: (round(f[g] / F, 3), round(n[g] / N, 3)) for g in f})
        with gzip.open(CS / f"cS2G.{c}.SGscore.gz", "rt") as fh:
            next(fh)
            for line in fh:
                s, g, _, info = line.rstrip("\n").split("\t")
                if s != cur:
                    flush(cur, rows); cur, rows = s, []
                p = int(s.split(":")[1].split("_")[0]) if ":" in s else rs.get(s, -1)
                if p in want[c]:
                    rows.append((g, {k: float(x) for k, x in (y.split("=") for y in info.strip("|").split("|"))}))
            flush(cur, rows)
    sym = symbols(); acc = {}
    for s, v, w in zip(var.studyLocusId, var.variantId, var.pip):
        if v not in pos:
            continue
        for d in sc.get(pos[v], []):
            for g, (a, b) in d.items():
                e = sym.get(g)
                if e is not None:
                    x = acc.setdefault((s, e), [0.0, 0.0]); x[0] += w * a; x[1] += w * b
    return pd.DataFrame([(s, e, a, b) for (s, e), (a, b) in acc.items()], columns=["studyLocusId", "gene", "full", "nog"])


def pick(cand, S, col):
    """Best-scored candidate per signal; ties (relative 1e-12) and silence go to the nearest gene (body distance, TSS distance, id)."""
    k = cand.merge(S[["studyLocusId", "gene", col]], on=["studyLocusId", "gene"], how="left").fillna({col: 0.0}); k["near"] = list(zip(k.dbody, k.dtss, k.gene)); best = k.groupby("studyLocusId")[col].transform("max")
    hit = k[(k[col] > 1e-12) & (k[col] >= best - 1e-12 * best.abs())].sort_values(["studyLocusId", "dbody", "dtss", "gene"]).drop_duplicates("studyLocusId").set_index("studyLocusId").gene
    near = k.sort_values(["studyLocusId", "dbody", "dtss", "gene"]).drop_duplicates("studyLocusId").set_index("studyLocusId").gene; return near.index.to_series().map(hit).fillna(near.index.to_series().map(near))


def set1():
    L = pd.read_parquet(A1 / "loci.parquet"); L = L[~L.seen]; K = pd.read_parquet(A1 / "cand.parquet"); g, o = calls(A1, K); X = L[["studyLocusId", "gene", "chromosome", "position"]].copy(); X["g"] = X.studyLocusId.map(g); X["o"] = X.studyLocusId.map(o)
    X = X[X.g.notna() & X.g.map(lambda x: isinstance(x, frozenset) and len(x) == 1)]; n_single = len(X); X = X[X.o.map(lambda x: isinstance(x, frozenset) and len(x) == 1)]; V = pd.read_parquet(A1 / "var.parquet"); return X, n_single, K, V[V.studyLocusId.isin(set(X.studyLocusId))]


def set2():
    L = pd.read_parquet(A2 / "loci.parquet"); L = L[L.study.isin(STUDIES)]; K = pd.read_parquet(A2 / "cand.parquet"); g, o = calls(A2, K)
    t = pd.read_csv(glob.glob(str(R / "Data/pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); many = set(t.groupby("OlinkID").ensembl_gene_id.nunique().loc[lambda s: s > 1].index)
    st = ds.dataset(sorted(glob.glob(str(NEWBIO / "data/external/ot_25_12_l2g_prediction/study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "projectId", "traitFromSource"], filter=pc.field("projectId") == "UKB_PPP_EUR").to_pandas()
    many |= {re.search(r"(OID\d+)", a).group(1) for a, b in zip(st.studyId, st.traitFromSource) if "_" in str(b).split(":")[0]}; bad = many | set(t.pheno[t.OlinkID.isin(many)])
    pairs = set()
    for cf in (A2 / "cand.parquet", A1 / "cand.parquet"):
        c = pd.read_parquet(cf, columns=["studyLocusId", "gene", "pip_alter", "truth"]); enc = c[c.truth].set_index("studyLocusId"); clean = set(enc.index[enc.pip_alter <= .01]); x = c[(~c.truth) & (c.pip_alter >= .5) & c.studyLocusId.isin(clean)]; pairs |= set(zip(x.studyLocusId.map(enc.gene), x.gene))
    X = L[["studyLocusId", "gene", "chromosome", "position", "assay"]].copy(); X["g"] = X.studyLocusId.map(g); X["o"] = X.studyLocusId.map(o); X = X[X.g.map(lambda x: isinstance(x, frozenset) and len(x) == 1)]; X["call"] = X.g.map(lambda x: next(iter(x)))
    X = X[[(a, b) not in pairs for a, b in zip(X.gene, X.call)]]; n_before = len(X); X = X[~X.assay.isin(bad)]; n_single = len(X); wrong = int((X.call != X.gene).sum()); X = X[X.o.map(lambda x: isinstance(x, frozenset) and len(x) == 1)].drop(columns=["call", "assay"])
    V = pd.read_parquet(A2 / "var_all.parquet").rename(columns={"set": "studyLocusId"}); return X, (n_before, n_single, wrong), K, V[V.studyLocusId.isin(set(X.studyLocusId))]


def blocks(X):
    q = X.assign(c=X.chromosome.astype(str)).sort_values(["c", "position"]); return ((q.c != q.c.shift()) | (q.position.diff() > 1_000_000)).cumsum().reindex(X.index).to_numpy()


def boot(X, cols):
    """Gene-weighted means (points) of the columns over X, with replicates over blocks."""
    w = 1.0 / X.key.map(X.key.value_counts()).to_numpy(); u, bi = np.unique(X.blk, return_inverse=True); M = np.random.default_rng(RNG).multinomial(len(u), np.full(len(u), 1 / len(u)), NB); den = M @ np.bincount(bi, w, len(u)); o = {}
    for c in cols:
        v = X[c].to_numpy(float); o[c] = np.r_[100 * (v * w).sum() / w.sum(), 100 * (M @ np.bincount(bi, v * w, len(u))) / den]
    return o


def word(lo, hi):
    return "second-source labels still overstate" if lo > 0 else "second-source labels do not overstate" if lo >= -1 and hi <= 1 else "undecided"


def main():
    X1, n1, K1, V1 = set1(); X2, n2, K2, V2 = set2(); res = {"counts": {"first set: single GTEx calls": n1, "replication: single GTEx calls before / after several-gene assays, wrong": list(n2), "eligible": [len(X1), len(X2)]}}; print(res, flush=True)
    stored = json.load(open(O / "analysis.json")); keys = [("first protein set (UKB-PPP, Sun 2018)", X1, K1, V1, A1), ("replication (ARIC, MESA, EPIC)", X2, K2, V2, A2)]; parts = []
    for nm, X, K, V, folder in keys:
        S = cs2g_scores(V); c = K[K.studyLocusId.isin(set(X.studyLocusId))]; X = X.copy(); X["p1"] = X.studyLocusId.map(pick(c, S, "full")); X["p0"] = X.studyLocusId.map(pick(c, S, "nog"))
        z = np.load(folder / "picks_cs2g.npz"); kk = pd.read_parquet(folder / "cand.parquet", columns=["studyLocusId", "gene"]).sort_values(["studyLocusId", "gene"]).reset_index(drop=True); ix = pd.Series(np.arange(len(z["sl"])), index=z["sl"])
        li = ix.loc[X.studyLocusId].to_numpy(); s1, s0 = kk.gene.to_numpy()[z["FULL"][li]], kk.gene.to_numpy()[z["noGTEX"][li]]; res.setdefault("picks equal to the stored picks, %", {})[nm] = [round(100 * float((X.p1.to_numpy() == s1).mean()), 2), round(100 * float((X.p0.to_numpy() == s0).mean()), 2)]
        X["G"] = X.g.map(lambda x: next(iter(x))); X["Oth"] = X.o.map(lambda x: next(iter(x)))
        for j, col in (("jG", "G"), ("jO", "Oth"), ("jT", "gene")):
            X[j] = (X.p1 == X[col]).astype(float) - (X.p0 == X[col]).astype(float)
        X["dE"], X["dG"], X["dd"] = X.jO - X.jT, X.jG - X.jT, X.jG - X.jO; X["key"] = nm + "|" + X.gene; parts.append(X)
    P = pd.concat(parts, ignore_index=True); P["blk"] = blocks(P); out = {}; ok = True
    for nm, X in (*[(n, P[P.key.str.startswith(n + "|")]) for n, *_ in keys], ("pooled", P)):
        X = X.copy(); X["blk"] = blocks(X) if nm != "pooled" else X.blk; b = boot(X, ["dE", "dG", "dd"]); e = b["dE"]; lo, hi = np.percentile(e[1:], [2.5, 97.5]); sh = b["dd"] / b["dG"]
        s = stored["PRIMARY: silence filled by the nearest gene"][nm]; m = {"signals": [len(X), s["signals"]], "Delta_external": [float(e[0]), s["Delta_external (other-cohort label - encoding gene)"]["est"]], "Delta_external interval (own bootstrap, stored)": [[float(lo), float(hi)], s["Delta_external (other-cohort label - encoding gene)"]["ci95"]],
             "Delta_GTEx": [float(b["dG"][0]), s["Delta_GTEx (GTEx label - encoding gene)"]["est"]], "share removed": [float(sh[0]), s["share of the GTEx-label inflation removed"]["est"]], "share removed interval (own)": [float(v) for v in np.percentile(sh[1:][np.isfinite(sh[1:])], [2.5, 97.5])], "word": [word(lo, hi), s["word"]]}
        m["match"] = bool(m["signals"][0] == m["signals"][1] and abs(m["Delta_external"][0] - m["Delta_external"][1]) <= .05 and abs(m["Delta_GTEx"][0] - m["Delta_GTEx"][1]) <= .05 and m["word"][0] == m["word"][1]); ok &= m["match"]; out[nm] = m; print(nm, json.dumps(m), flush=True)
    res["rows (own, stored)"] = out; res["verified"] = bool(ok and n1 == 1568 and n2[1] == 2221 and n2[2] == 626); json.dump(res, open(O / "verify.json", "w"), indent=1); print("VERIFIED" if res["verified"] else "NOT VERIFIED"); sys.exit(0 if res["verified"] else 1)


if __name__ == "__main__":
    main()
