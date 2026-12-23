"""Loaders for the corrected (v100) analyses. Each returns (frame, meta): frame has one row per
(locus, candidate gene[, trait]) with columns locus, gene, y, chrom, trait and the model features;
meta records input paths, sha256 and row/locus counts. Inputs are read only.

FinnGen:  results/00_intermediates (deposited 381-locus benchmark; L3-rebuilt identically in the audit)
E2G:      Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv
FLAMES:   Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv
cS2G:     $NEWBIO_ROOT/data/external/cs2g/cS2G_UKBB (official precomputed UKBB SNP->gene scores, hg19)

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_corrected/ (F17); amendments named in its code: Amendment 1, Amendment 3, Amendment 18, Amendment 4.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Imported by other steps; not run on its own.
  Former path: scripts/10_corrected/v100_data.py
End of reproduction notes.
"""
from __future__ import annotations

import gzip
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code"))
# Amendment 18: V100_CRISPRI_FIX=1 relabels the FinnGen benchmark with CRISPRi decreases only and writes to a separate folder.
# Unset, every v100 input, label and output path is as before. V100_OUT overrides the output folder (control runs).
CRISPRI_FIX = os.environ.get("V100_CRISPRI_FIX") == "1"
OUT = Path(os.environ["V100_OUT"]) if os.environ.get("V100_OUT") else REPO / "results" / ("v100_crispri_fix" if CRISPRI_FIX else "v100_corrected")
NEWBIO = Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis")))

FG_DIR = REPO / "results/00_intermediates"
FG_SCORED = FG_DIR / "benchmark/tables/benchmark_scored.tsv"
FG_CRISPR = FG_DIR / "benchmark/tables/crispr_ground_truth_k562.tsv"
FG_ABC = FG_DIR / "revision_v3/benchmark_with_abc.tsv"
FG_L2G = FG_DIR / "revision_v3/benchmark_with_l2g_2025.tsv"
E2G_FILE = REPO / "Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv"
FLAMES_FILE = REPO / "Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv"
CS2G_DIR = NEWBIO / "data/external/cs2g/cS2G_UKBB"

FG_FEATS = {
    "L2G_int": ["distance_score", "PoPS_Score", "MAGMA_Z", "l2g_2025_score"],
    "ABC_int": ["distance_score", "PoPS_Score", "MAGMA_Z", "ABC_score"],
    "cS2G_int": ["distance_score", "PoPS_Score", "MAGMA_Z", "cs2g_score"],
}
E2G_NUMERIC = ['DistanceToBestSNP', 'DistanceToGeneBody', 'nearestTSS', 'Distance', 'POPS.Score', 'POPS.P',
               'MaxABC', 'powerlaw', 'ABCPrediction', 'Rank', 'DistanceRank', 'CellTypeCountRank',
               'DistanceToGeneBodyRank', 'ConnectionStrengthRank', 'TotalNearbyGenes', 'TotalEnhancers',
               'AverageEnhancerDistance', 'CellTypesWithPrediction', 'Master_Regulator', 'pLI_genes',
               'powerlawGeneCS_Distance', 'GeneCS_MaxABC', 'GeneCS_FMOverlapEnriched', 'GeneCS_Distance']
E2G_BOOL = ['AnyCoding', 'AnySpliceSite', 'AnyPromoter', 'IsClosestGeneToBestSNP']
FLAMES_FEATS_FILE = REPO / "Data/flames/model/features.txt"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


# ----------------------------------------------------------------------------- FinnGen
def gene_labels(genes, crispr, positive):
    """The benchmark's own gene-level rule (archive/legacy_pipeline/src/benchmark/build_benchmark.py): 'positive' if the gene
    has >= 1 positive pair anywhere in the table, else 'negative' if it has >= 1 high-confidence negative pair, else 'unlabeled'."""
    if len(positive) != len(crispr):
        raise ValueError("positive mask length mismatch")
    pos = set(crispr.loc[positive, "gene_symbol"]); neg = set(crispr.loc[crispr.is_high_conf_negative.astype(bool), "gene_symbol"])
    return np.array(["positive" if g in pos else "negative" if g in neg else "unlabeled" for g in genes])


def crispri_decrease_labels(s: pd.DataFrame) -> np.ndarray:
    """Amendment 18 labels: positive pairs = significant expression decreases (471). Aborts unless the old definition
    (546 pairs, either direction) reproduces the deposited label column exactly."""
    c = pd.read_csv(FG_CRISPR, sep="\t")
    old = c.is_positive.astype(bool); new = old & (c.effect_size < 0)
    if not np.array_equal(gene_labels(s.gene_name, c, old), s.label.to_numpy(dtype=str)):
        raise RuntimeError("original label rule does not reproduce the deposited labels")
    if int(new.sum()) != 471:
        raise RuntimeError(f"expected the 471 published decreases, got {int(new.sum())}")
    return gene_labels(s.gene_name, c, new)


def load_finngen(with_cs2g: bool = False):
    s = pd.read_csv(FG_SCORED, sep="\t")
    if CRISPRI_FIX:
        s["label"] = crispri_decrease_labels(s)
    a = pd.read_csv(FG_ABC, sep="\t", usecols=["locus_id", "gene_name", "ABC_score"])
    l = pd.read_csv(FG_L2G, sep="\t", usecols=["locus_id", "gene_name", "l2g_2025_score"], low_memory=False)
    for t in (s, a, l):
        if t.duplicated(["locus_id", "gene_name"]).any():
            raise ValueError("duplicate (locus, gene) rows in an input table")
    f = s.merge(a, on=["locus_id", "gene_name"], how="left", validate="1:1") \
         .merge(l, on=["locus_id", "gene_name"], how="left", validate="1:1")
    if len(f) != len(s):
        raise RuntimeError("merge changed row count")
    meta = {"inputs": {_rel(p): sha256(p) for p in (FG_SCORED, FG_ABC, FG_L2G)},
            "n_rows_all_candidates": int(len(f)), "n_loci_all": int(f.locus_id.nunique())}
    meta["n_unlabelled_candidate_rows_excluded"] = int((~f["label"].isin(["positive", "negative"])).sum())
    f = f[f["label"].isin(["positive", "negative"])].copy()
    f["y"] = (f["label"] == "positive").astype(int)
    feats = ["distance_score", "PoPS_Score", "MAGMA_Z", "ABC_score", "l2g_2025_score"]
    meta["nan_fraction_before_zero_fill"] = {c: float(pd.to_numeric(f[c], errors="coerce").isna().mean()) for c in feats}
    for c in feats:
        f[c] = pd.to_numeric(f[c], errors="coerce").fillna(0.0)
    pos_loci = set(f.loc[f.y == 1, "locus_id"])
    f = f[f["locus_id"].isin(pos_loci)].reset_index(drop=True)
    sym2ens = f.groupby("gene_name")["gene_ensembl_id"].nunique()
    if (sym2ens > 1).any():
        raise ValueError("gene symbol maps to >1 Ensembl id")
    f["locus"] = f["locus_id"]; f["gene"] = f["gene_name"].astype(str)
    f["chrom"] = f["chromosome"].astype(str).str.replace("chr", "", regex=False)
    f["trait"] = f["trait_code"].astype(str)
    if with_cs2g:
        f["cs2g_score"] = finngen_cs2g(f)
    meta.update({"n_rows_eval": int(len(f)), "n_loci": int(f.locus.nunique()), "n_traits": int(f.trait.nunique())})
    return f, meta


def finngen_cs2g(f: pd.DataFrame) -> np.ndarray:
    """cS2G score of each (locus, gene) at the locus lead SNP (hg38 -> hg19 liftover), as v86 did;
    cached in results/v100_corrected/intermediates/finngen_cs2g.tsv."""
    cache = OUT / "intermediates" / "finngen_cs2g.tsv"
    if cache.exists():
        c = pd.read_csv(cache, sep="\t")
        m = f[["locus", "gene"]].merge(c, on=["locus", "gene"], how="left", validate="1:1")
        if m["cs2g_score"].isna().any():
            raise RuntimeError("cS2G cache does not cover the frame; delete it to rebuild")
        return m["cs2g_score"].to_numpy()
    from pyliftover import LiftOver
    chain = Path.home() / ".pyliftover" / "hg38ToHg19.over.chain.gz"
    if not chain.exists():
        raise FileNotFoundError(f"pre-seed {chain} (UCSC hg38ToHg19.over.chain.gz); pyliftover cannot download on Python 3.14")
    lo = LiftOver(str(chain))
    lead = f.groupby("locus")["lead_snp"].first()
    pos19 = {}
    for lid, snp in lead.items():
        p = str(snp).split(":")
        r = lo.convert_coordinate(f"chr{p[0].replace('chr', '')}", int(p[1]))
        pos19[lid] = (p[0].replace("chr", ""), int(r[0][1]) if r else None)
    need = {}
    for ch, ps in pos19.values():
        if ps is not None:
            need.setdefault(ch, set()).add(ps)
    look = {}
    for ch, posset in need.items():
        fp = CS2G_DIR / f"cS2G.{ch}.SGscore.gz"
        if not fp.exists():
            raise FileNotFoundError(fp)
        with gzip.open(fp, "rt") as fh:
            fh.readline()
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                try:
                    pos = int(parts[0].split(":")[1].split("_")[0]); sc = float(parts[2])
                except (IndexError, ValueError):
                    continue
                if pos in posset:
                    k = (ch, pos, parts[1])
                    if sc > look.get(k, -1):
                        look[k] = sc
    vals = []
    for lid, g in zip(f["locus"], f["gene"]):
        ch, ps = pos19[lid]
        vals.append(0.0 if ps is None else look.get((ch, ps, g), 0.0))
    out = f[["locus", "gene"]].copy(); out["cs2g_score"] = vals
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(cache, sep="\t", index=False)
    return np.asarray(vals)


# ----------------------------------------------------------------------------- ENCODE-rE2G
def load_e2g(min_candidates: int = 3):
    b = pd.read_csv(E2G_FILE, sep="\t", low_memory=False)
    meta = {"inputs": {_rel(E2G_FILE): sha256(E2G_FILE)}, "n_rows_file": int(len(b))}
    b["y"] = b["truth"].astype(str).str.upper().eq("TRUE").astype(int)
    feats = [c for c in E2G_NUMERIC if c in b.columns]
    meta["features_listed_but_absent"] = [c for c in E2G_NUMERIC if c not in b.columns]
    for c in E2G_BOOL:
        b[c] = b[c].astype(str).str.upper().eq("TRUE").astype(int); feats.append(c)
    X = b[feats].apply(pd.to_numeric, errors="coerce").astype(float)
    meta["nan_fraction_before_median_fill"] = {c: float(X[c].isna().mean()) for c in feats if X[c].isna().any()}
    b[feats] = X.fillna(X.median(numeric_only=True))
    truth_cs = set(b.loc[b.y == 1, "CredibleSet"])
    meta["n_CS_with_truth"] = len(truth_cs)
    meta["n_CS_trait_pairs_with_truth"] = int(b.loc[b.y == 1, ["CredibleSet", "Disease"]].drop_duplicates().shape[0])
    b = b[b["CredibleSet"].isin(truth_cs)]
    sizes = b.groupby("CredibleSet").size()
    keep = set(sizes.index[sizes >= min_candidates])
    meta[f"n_CS_dropped_lt_{min_candidates}_candidates"] = int(len(truth_cs) - len(keep))
    b = b[b["CredibleSet"].isin(keep)].reset_index(drop=True)
    b["locus"] = b["CredibleSet"]; b["gene"] = b["TargetGene"].astype(str)
    b["chrom"] = b["CredibleSet"].str.split(":").str[0].str.replace("chr", "", regex=False)
    b["trait"] = b["Disease"].astype(str)
    b["negdist"] = -pd.to_numeric(b["GeneBodyDistanceToBestSNP"], errors="coerce")
    if b["negdist"].isna().any():
        raise ValueError("missing GeneBodyDistanceToBestSNP")
    meta.update({"features": feats, "n_features": len(feats), "n_rows_eval": int(len(b)),
                 "n_loci": int(b.locus.nunique()), "n_traits": int(b.trait.nunique()),
                 "n_CS_in_2plus_traits": int((b.groupby("locus").trait.nunique() > 1).sum()),
                 "n_CS_with_2plus_truth_genes": int((b[b.y == 1].groupby("locus").gene.nunique() > 1).sum())})
    return b, feats, meta


# ----------------------------------------------------------------------------- FLAMES native
def load_flames():
    df = pd.read_csv(FLAMES_FILE, low_memory=False)
    feats = [l.strip() for l in open(FLAMES_FEATS_FILE) if l.strip()]
    meta = {"inputs": {_rel(FLAMES_FILE): sha256(FLAMES_FILE), _rel(FLAMES_FEATS_FILE): sha256(FLAMES_FEATS_FILE)}}
    df = df[df["type"] == "protein_coding"].copy()
    missing = [c for c in feats if c not in df.columns]
    if missing:
        raise ValueError(f"FLAMES features absent: {missing}")
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0)  # FLAMES does fillna(0)
    df["y"] = pd.to_numeric(df["TP"], errors="coerce").fillna(0).astype(int)
    df["locus"] = df["filename"].astype(str); df["gene"] = df["ensg"].astype(str)
    df["chrom"] = df["chr"].astype(str); df["trait"] = "NA"
    df = df.reset_index(drop=True)
    meta.update({"features": feats, "n_rows": int(len(df)), "n_loci": int(df.locus.nunique()),
                 "n_positive_rows": int(df.y.sum()), "n_positive_genes": int(df.loc[df.y == 1, "gene"].nunique())})
    return df, feats, meta


def reuse_density(frame) -> dict:
    """Share of positive genes positive at >= 2 loci; loci per positive gene; locus-level reuse."""
    p = frame[frame.y == 1].drop_duplicates(["locus", "gene"])
    per_gene = p.groupby("gene")["locus"].nunique()
    loc_reuse = p.assign(r=p["gene"].map(per_gene)).groupby("locus")["r"].max()
    return {"n_positive_genes": int(len(per_gene)), "pct_positive_genes_reused_ge2": float(100 * (per_gene >= 2).mean()),
            "loci_per_positive_gene": float(per_gene.sum() / len(per_gene)),
            "pct_loci_with_reused_positive": float(100 * (loc_reuse >= 2).mean())}
