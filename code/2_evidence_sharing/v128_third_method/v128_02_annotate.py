"""v128_02 — FLAMES inputs for every labelled locus in the traits that have MAGMA output (Amendment 35). Vectorised form of the authors' annotate.py (hg19 positions, GRCh38
variant ids), per gene instead of per locus. Steps: tissue (MAGMA tissue analysis per trait), variants, annotate, check (the authors' own functions on sample loci must give
the same values). No label is read except to choose which loci to annotate. Writes results/v128_third_method/{tissue.json, variants.parquet, genes.parquet, annotate_check.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v128_third_method/ (F44); amendments named in its code: Amendment 35.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v122_second_method, v124_crispr_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v128_third_method/v128_02_annotate.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v128/v128_02_annotate.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import gzip
import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

warnings.filterwarnings("ignore"); REPO = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
import v128_00_gate as G  # noqa: E402
from v101_01_coverage import OT, OTL  # noqa: E402

OUT, ANN, POPS = G.OUT, G.F / "Annotation_data", REPO / "results/v106/pops"; WIN = 750_000
TRAITS = sorted(Path(d).name for d in glob.glob(str(POPS / "*")) if (Path(d) / "magma.genes.out").exists())
IMPACT = {"HIGH": 1.0, "MODERATE": .6, "LOW": .4, "MODIFIER": .1}


def labelled():
    """Loci of the 15 traits that carry any label: frozen v122 rows and the new CRISPRi labels."""
    R = pd.read_parquet(REPO / "results/v122_second_method/rows.parquet", columns=["u", "i"]).drop_duplicates(); o = []
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["efo", "studyLocusId"]); x = L.iloc[R.i[R.u == u]]; o.append(x[x.efo.isin(TRAITS)])
    c = pd.read_parquet(REPO / "results/v124_crispr_labels/labels.parquet", columns=["efo", "studyLocusId"]); o.append(c[c.efo.isin(TRAITS)]); return pd.concat(o).drop_duplicates()


def step_tissue():
    magma = next(p for p in (REPO / "tools/magma_v1.10/extracted").rglob("magma") if p.is_file()); cov = ANN / "GTEx_v8_finemapping_CAVIAR/GTEx_tissue_type_analysis/gtex_v8_ts_avg_log2TPM.txt"; tmp = OUT / "tmp_tissue"; tmp.mkdir(parents=True, exist_ok=True); res = {}
    for t in TRAITS:
        raw = tmp / f"{t}.genes.raw"; src = POPS / t / "magma.genes.raw.gz"
        with (gzip.open(src, "rb") if src.exists() else open(POPS / t / "magma.genes.raw", "rb")) as a, open(raw, "wb") as b:
            shutil.copyfileobj(a, b)
        p = subprocess.run([str(magma), "--gene-results", str(raw), "--gene-covar", str(cov), "--out", str(tmp / t)], capture_output=True, text=True)
        g = pd.read_csv(tmp / f"{t}.gsa.out", sep=r"\s+", comment="#"); s = g.P.rank(ascending=False) / len(g); th = .05 / len(g); s = np.where(g.P > .05, s * .5, np.where(g.P <= th, s * 2, s)); res[t] = dict(zip(g.VARIABLE.str.slice(stop=27), map(float, s))); print(t, p.returncode, len(g), flush=True)
    json.dump(res, open(OUT / "tissue.json", "w"), indent=1)


def step_variants():
    from pyliftover import LiftOver
    lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); ids = sorted(set(labelled().studyLocusId)); V = []
    for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))):
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "locus"], filter=pc.field("studyLocusId").isin(ids)).to_pandas(); V += [(s, x["variantId"], float(x["posteriorProbability"] or 0)) for s, l in zip(t.studyLocusId, t.locus) for x in (l if l is not None else [])]
    V = pd.DataFrame(V, columns=["sl", "v", "pip"]); p = V.v.str.split("_", n=3, expand=True); V["chrom"], V["pos38"], V["a1"], V["a2"] = p[0], p[1].astype(int), p[2], p[3]; U = V.drop_duplicates(["chrom", "pos38"])
    m = {(c, q): (lambda r: r[0][1] if r else -1)(lo.convert_coordinate(f"chr{c}", int(q))) for c, q in zip(U.chrom, U.pos38)}; V["pos37"] = [m[k] for k in zip(V.chrom, V.pos38)]; n0 = len(V); V = V[V.pos37 > 0]
    o = []
    for s, g in V.groupby("sl", sort=False):  # the authors' 95% set: drop the lowest 5% of the probability mass; left as it is if the sum is below 0.95
        t = g.pip.sum(); g = g.sort_values("pip", kind="stable")
        if t >= .95:
            g = g.assign(pip=g.pip / t if t > 1 else g.pip); g = g[g.pip.cumsum() >= .05]
        o.append(g)
    V = pd.concat(o, ignore_index=True); want = sorted(set(V.v)); C = []
    for f in sorted(glob.glob(str(OTL / "variant/*.parquet"))):
        t = ds.dataset(f, format="parquet").to_table(columns=["variantId", "transcriptConsequences"], filter=pc.field("variantId").isin(want)).to_pylist(); C += [(r["variantId"], x["targetId"], IMPACT.get(x["impact"], 0.0)) for r in t for x in (r["transcriptConsequences"] or []) if x["distanceFromFootprint"] is not None and x["distanceFromFootprint"] <= 5000]
    C = pd.DataFrame(C, columns=["v", "ensg", "impact"]).groupby(["v", "ensg"], as_index=False).impact.max(); C.to_parquet(OUT / "impact.parquet", index=False); V.to_parquet(OUT / "variants.parquet", index=False)
    print("loci", V.sl.nunique(), "of", len(ids), "variants", len(V), "not lifted", n0 - int((np.array([m[k] for k in zip(p[0], p[1].astype(int))]) > 0).sum()), "with a consequence", C.v.nunique(), "of", len(want), flush=True)


def gene_table():
    g = pd.read_csv(ANN / "ENSG/ENSG.v102.genes.txt", sep="\t"); g = g[g.gene_biotype == "protein_coding"].rename(columns={"ensembl_gene_id": "ensg", "external_gene_name": "symbol", "chromosome_name": "chr", "start_position": "start", "end_position": "end"}); g["chr"] = g.chr.astype(str).replace({"X": "23", "x": "23"}); return g[g.chr.isin([str(i) for i in range(1, 23)])].drop_duplicates("ensg")


def pq(*a):
    p = ANN.joinpath(*a); return pd.read_parquet(p) if p.exists() else None


def elements(e):
    """{feature: (start, end, value, 'sum' | 'max')} of one gene, hg19."""
    o = {}; n = lambda x: x.astype(float).to_numpy()  # noqa: E731
    for f, d, c, how in (("ABC_CRISPR_sum", "ABC_CRISPR", "ABC_max", "sum"), ("ABC_EP_sum", "ABC_EP", "ABC.Score", "sum"), ("cicero_sum", "Cicero_whole_blood", "cor", "sum"), ("GeneHancer_sum", "GeneHancer", "score", "sum"), ("RoadmapEpi_sum", "RoadMapEpi", "max", "sum"), ("EpiMap_sum", "EpiMap", "corr", "sum")):
        x = pq(d, e + ".parquet")
        if x is not None:
            o[f] = (n(x.start), n(x.end), n(x[c]), how)
    x = pq("EP_correlation_F5", e + ".parquet")
    if x is not None:
        s = x.enhancer.str.split(r"[:|-]", expand=True, regex=True); o["F5_ep_sum"] = (n(s[1]), n(s[2]), n(x.correlation), "sum")
    x = pq("Jung_PCHiC", e + ".parquet")
    if x is not None:
        x = x[x.dist_pvalue < 1000]; s = x.target.str.split(".", expand=True, regex=False)
        if len(x):
            o["Jung_HiC_sum"] = (n(s[1]), n(s[2]), n(x.dist_pvalue), "sum")
    x = pq("Javierre_PCHiC", e + ".parquet")
    if x is not None:
        o["Javierre_HiC_sum"] = (n(x.oeStart), n(x.oeEnd), n(x[["Mon", "Mac0", "Mac1", "Mac2", "Neu", "MK", "EP", "Ery", "FoeT", "nCD4", "tCD4", "aCD4", "naCD4", "nCD8", "tCD8", "nB", "tB"]].sum(axis=1)), "sum")
    for f, m, how in (("HACER_CAGE_max", "CAGE", "max"), ("HACER_PRO-seq_GRO-seq_sum", "PRO-seq_GRO-seq", "sum")):
        x = [y for y in (pq("HACER", m, d, e + ".parquet") for d in ("F5", "closest", "4D")) if y is not None]
        if x:
            x = pd.concat(x); x["density"] = x["density"] if "density" in x else 1.0; o[f] = (n(x.start), n(x.end), n(x.density), how)
    return o


def step_annotate():
    V = pd.read_parquet(OUT / "variants.parquet"); L = labelled(); tis = json.load(open(OUT / "tissue.json")); g = gene_table(); C = V.assign(w=V.pip * V.pos37).groupby("sl").agg(w=("w", "sum"), p=("pip", "sum"), chrom=("chrom", "first")); C["centre"] = C.w / C.p; o = []
    for c, x in C.groupby("chrom"):  # genes within 750 kb of the probability-weighted centre
        h = g[g.chr == ("23" if c == "X" else c)]; s, e, z = h.start.to_numpy(float), h.end.to_numpy(float), x.centre.to_numpy()[:, None]; d = np.where((s < z) & (z < e), 0.0, np.minimum(np.abs(s - z), np.abs(e - z))); i, j = np.nonzero(d <= WIN)
        o.append(pd.DataFrame({"sl": x.index.to_numpy()[i], "ensg": h.ensg.to_numpy()[j], "chrom": c, "start": s[j], "end": e[j], "weighted_distance": d[i, j], "weighted_TSS_distance": np.abs(z[i, 0] - e[j])}))  # the authors' strand test ("+") never matches the file (1/-1), so their TSS distance is measured from the gene end; kept
    D = pd.concat(o, ignore_index=True).drop_duplicates(["sl", "ensg"]); I = pd.read_parquet(OUT / "impact.parquet").merge(V[["sl", "v", "pip"]], on="v"); I["x"] = I.impact * I.pip; I = I.groupby(["sl", "ensg"]).x.agg(["max", "sum"]).rename(columns={"max": "VEP_max", "sum": "VEP_sum"}).reset_index(); D = D.merge(I, on=["sl", "ensg"], how="left")
    efo = L.groupby("studyLocusId").efo.agg(lambda x: sorted(set(x))).to_dict(); V["k1"] = "chr" + V.chrom + "_" + V.pos38.astype(str) + "_" + V.a1 + "_" + V.a2; V["k2"] = "chr" + V.chrom + "_" + V.pos38.astype(str) + "_" + V.a2 + "_" + V.a1; V["k3"] = V.chrom + "_" + V.pos38.astype(str) + "_X_X_b38"
    by = {s: x for s, x in V.groupby("sl")}; prom = pd.read_parquet(ANN / "Promoter_regions/Proms_per_transcript_GRCH37.parquet"); prom = {a: b for a, b in prom.groupby("ensg")}; rows = []
    for n_, (e, x) in enumerate(D.groupby("ensg", sort=False)):
        W = pd.concat([by[s] for s in x.sl], ignore_index=True); code = np.repeat(np.arange(len(x)), [len(by[s]) for s in x.sl]); P, w = W.pos37.to_numpy(float), W.pip.to_numpy(); r = {"sl": x.sl.to_numpy(), "ensg": e}; el = elements(e)
        if e in prom:
            q = prom[e]; el["Promoter_sum"] = (q.start.to_numpy(float), q.end.to_numpy(float), np.ones(len(q)), "sum")
        for f, (s, t, v, how) in el.items():
            if len(s) == 0:
                continue
            m = (P[:, None] >= s[None]) & (P[:, None] <= t[None]); y = np.where(m, w[:, None] * v[None], 0.0); z = y.sum(1) if how == "sum" else y.max(1); a = np.zeros(len(x))
            (np.add if how == "sum" else np.maximum).at(a, code, z); r[f] = np.nan_to_num(a, nan=0.0)
        r["pip_in_gene"] = np.bincount(code, w * ((P >= x.start.iat[0]) & (P <= x.end.iat[0])), len(x))
        def qtl(t, key, val, ids):  # every (variant, QTL row) pair whose id matches in either allele order
            t = t[[key, *val]]; return pd.concat([pd.DataFrame({"c": code, "w": w, key: W[k].to_numpy() if suf is None else (W[k] + suf).to_numpy()}).merge(t, on=key) for k, suf in ids], ignore_index=True)
        t = pq("GTEx_v8_finemapping_CAVIAR", e + ".parquet")
        if t is not None:
            h = qtl(t, "eQTL", ["TISSUE", "Probability"], (("k1", "_b38"), ("k2", "_b38"))); h["tissue27"] = h.TISSUE.str.slice(stop=27)
            for tr in TRAITS:
                h["s"] = h.tissue27.map(tis[tr]) * h.Probability * h.w; r[f"GTEX|{tr}"] = np.nan_to_num(np.bincount(h.c, h.s, len(x)) if len(h) else np.zeros(len(x)))
        c = x.chrom.iat[0]; t = pq("eQTLGen", f"chr{c}", e + ".parquet")
        if t is not None:
            h = qtl(t, "hg38", ["Causal_Post._Prob."], (("k1", "_b38"), ("k2", "_b38"), ("k3", None))); r["CLPP_eQTLgen_sum"] = np.bincount(h.c, h["Causal_Post._Prob."] * h.w, len(x)) if len(h) else np.zeros(len(x))
        for f, d, col in (("mean_CLPP_eQTL_eQTLCatalog_max", "eQTL", "mean"), ("max_CLPP_rQTL_eQTLCatalog_max", "rQTL", "max")):
            t = pq("eQTL_catalog", d, e + ".parquet")
            if t is not None:
                h = qtl(t, "QTL_b38", [col], (("k1", None), ("k2", None))); a = np.zeros(len(x)); np.maximum.at(a, h.c.to_numpy(int), (h[col] * h.w).to_numpy()); r[f] = a
        rows.append(pd.DataFrame(r))
        if n_ % 3000 == 0:
            print("genes", n_, flush=True)
    A = D.merge(pd.concat(rows, ignore_index=True), on=["sl", "ensg"], how="left").fillna(0.0); gt = [f"GTEX|{t}" for t in TRAITS]
    for c in gt:
        if c not in A:
            A[c] = 0.0
    E = pd.DataFrame([(s, t) for s, v in efo.items() for t in v], columns=["sl", "efo"]); A = A.merge(E, on="sl"); A["CLPP_GTEX_tissue_weighted_eQTL_sum"] = A[gt].to_numpy()[np.arange(len(A)), A.efo.map({t: i for i, t in enumerate(TRAITS)}).to_numpy()]; A = A.drop(columns=gt)
    Z = pd.concat([pd.read_csv(POPS / t / "magma.genes.out", sep=r"\s+", usecols=["GENE", "ZSTAT"]).assign(efo=t) for t in TRAITS]).rename(columns={"GENE": "ensg", "ZSTAT": "MAGMA_Z"}); A = A.merge(Z, on=["ensg", "efo"], how="left"); A["magma_missing"] = A.MAGMA_Z.isna(); A["MAGMA_Z"] = A.MAGMA_Z.fillna(0.0)
    A.to_parquet(OUT / "genes.parquet", index=False); print("rows", len(A), "loci x trait", A[["sl", "efo"]].drop_duplicates().shape[0], "MAGMA missing %", round(100 * A.magma_missing.mean(), 1), flush=True)


def step_check(n=40):
    """The authors' own functions, unmodified, on n random loci (fastparquet is not installed, so their read_parquet calls go to pyarrow)."""
    import importlib.util
    real = pd.read_parquet; pd.read_parquet = lambda p, **k: real(p); sys.modules.setdefault("Query_api", type(sys)("Query_api")); sp = importlib.util.spec_from_file_location("flames_annotate", G.F / "annotate.py"); A = importlib.util.module_from_spec(sp); sp.loader.exec_module(A)
    V = real(OUT / "variants.parquet"); M = real(OUT / "genes.parquet"); tis = json.load(open(OUT / "tissue.json")); k = M[["sl", "efo"]].drop_duplicates().sample(n, random_state=7); g0 = gene_table(); worst = {}
    for s, t in zip(k.sl, k.efo):
        v = V[V.sl == s]; c = pd.DataFrame({"chr": v.chrom.astype(int), "pos": v.pos38, "a1": v.a1, "a2": v.a2, "pos_37": v.pos37, "prob1": v.pip}).reset_index(drop=True); m = M[(M.sl == s) & (M.efo == t)].set_index("ensg"); g = g0[g0.chr == v.chrom.iat[0]][["ensg", "symbol", "start", "end", "strand"]].reset_index(drop=True); g = A.get_TSS_distances(c, g, "prob1", "GRCH38"); g = g[g.weighted_distance <= WIN].reset_index(drop=True)
        g = A.get_eqtlgen_eQTLs(c, g, "prob1", str(ANN / "eQTLGen"), "GRCH38"); g = A.get_GTEX_eQTLs(c, g, "prob1", str(ANN / "GTEx_v8_finemapping_CAVIAR"), "GRCH38", tis[t]); g = A.get_QTL_catalog(c, g, "prob1", str(ANN / "eQTL_catalog"), "GRCH38")
        for f, d in ((A.get_HACER, "HACER"), (A.get_CICERO, "Cicero_whole_blood"), (A.get_jung_HiC, "Jung_PCHiC"), (A.get_javierre_HiC, "Javierre_PCHiC"), (A.get_ABC_EP, "ABC_EP"), (A.get_ABC_CRISPR, "ABC_CRISPR"), (A.get_F5, "EP_correlation_F5"), (A.get_Genehancer, "GeneHancer"), (A.get_RoadmapEpi, "RoadMapEpi"), (A.get_EpiMap, "EpiMap")):
            g = f(str(ANN / d), g, c, "prob1")
        g = A.get_Promoters(str(ANN / "Promoter_regions"), g, c, "prob1", "GRCH37").fillna(0).set_index("ensg")
        if set(g.index) != set(m.index):
            raise SystemExit(f"gene sets differ at {s}: {len(set(g.index) ^ set(m.index))}")
        for f in ["weighted_distance", "weighted_TSS_distance", "CLPP_GTEX_tissue_weighted_eQTL_sum", "CLPP_eQTLgen_sum", "mean_CLPP_eQTL_eQTLCatalog_max", "max_CLPP_rQTL_eQTLCatalog_max", "HACER_CAGE_max", "HACER_PRO-seq_GRO-seq_sum", "cicero_sum", "Jung_HiC_sum", "Javierre_HiC_sum", "ABC_EP_sum", "ABC_CRISPR_sum", "F5_ep_sum", "GeneHancer_sum", "RoadmapEpi_sum", "EpiMap_sum", "Promoter_sum"]:
            x, y = g[f].reindex(m.index).astype(float), m[f].astype(float); w = worst.setdefault(f, [0.0, 0, 0]); w[0] = max(w[0], float((x - y).abs().max())); w[1] += int(((x - y).abs() > 1e-6 * np.maximum(1, x.abs())).sum()); w[2] += int((x != 0).sum())
    r = {"loci": n, "features": {f: {"max_abs_diff": a, "genes_off": b, "nonzero": c} for f, (a, b, c) in worst.items()}}; r["passes"] = all(v["genes_off"] == 0 for v in r["features"].values()); json.dump(r, open(OUT / "annotate_check.json", "w"), indent=1); print(json.dumps(r["features"]), "CHECK", "PASS" if r["passes"] else "FAIL", flush=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"tissue": step_tissue, "variants": step_variants, "annotate": step_annotate, "check": step_check}[s]()
