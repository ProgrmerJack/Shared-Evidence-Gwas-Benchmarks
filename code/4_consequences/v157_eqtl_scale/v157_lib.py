"""v157 shared definitions: does a larger eQTL map make fewer wrong calls at the known-truth protein signals? (Definitions fixed before any error or repeat rate per dataset was computed.)
Dataset = one eQTL Catalogue sample group (QTS study x sample_group), its gene-expression, exon and microarray quantifications merged (the Open Targets kinds eqtl / sceqtl). Each Open Targets 25.12 QTL study is mapped to its
eQTL Catalogue dataset (QTD) through the study table's summarystatsLocation; sample size and tissue from the eQTL Catalogue r8 dataset metadata (Data/eqtl_catalogue_r8_meta/dataset_metadata.tsv), else the Open Targets nSamples.
BLOOD/IMMUNE = tissue label 'blood' or a primary immune cell type (label contains monocyte, neutrophil, platelet, B cell, T cell, NK cell, Treg, Th1, Th2, Th17, Tfh, TCM, TEM, dendritic, MAIT or CTL); cell lines (LCL),
in vitro differentiated macrophages and microglia are not counted. Bulk = study_type 'bulk'; single-cell = 'single-cell'.
Call of a dataset at a signal: the genes with h4 >= 0.8, cis, among the signal's candidates in any study of the dataset (rule of every QTL call of the project, at dataset level); a single call names exactly one gene;
wrong if it is not the encoding gene. Signals: all known-truth signals of the first set (v136, genes not seen before) and of the replication set (ARIC_EA, ARIC_AA, MESA_ALL, EPIC; several-gene assays left out; a dataset call
(encoding gene, called gene) that is a named altering-variant pair of v138 is left out). Size bins: terciles of sample size among the blood/immune bulk datasets that have any colocalisation row at these signals.
Repeat rate: at signals with a wrong single GTEx call (v152_lib.gtex_single), share of a dataset's single calls that name the same wrong gene; GTEx datasets left out (they make the GTEx call).
"""
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v157_eqtl_scale"; OTX = Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction"
sys.path.insert(0, str(REPO / "code/4_consequences/v152_second_source"))
import v152_lib as V  # noqa: E402

A = V.A; SETS = V.SETS; KW = ("monocyte", "neutrophil", "platelet", "b cell", "t cell", "nk cell", "treg", "th1", "th2", "th17", "tfh", "tcm", "tem", "dendritic", "mait", "ctl")


def datasets():
    """Open Targets QTL study -> dataset key (QTS study | biosample | condition | sample size), sample size, tissue label, study type, blood/immune flag.
    Sample size = the Open Targets nSamples (taken from the eQTL Catalogue; agreement with the r8 metadata at matching QTD ids is reported by v157_01); tissue label and study type from the r8 metadata matched on
    (QTS study, tissue id, condition), else on (QTS study, tissue id). Studies of the r8 metadata renumbered since (some QTD ids of OneK1K and Quach_2016) are matched in this way."""
    st = ds.dataset(sorted(glob.glob(str(OTX / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "projectId", "studyType", "summarystatsLocation", "nSamples", "biosampleId", "condition"], filter=pc.field("studyType").isin(["eqtl", "sceqtl"])).to_pandas()
    st["QTS"] = st.summarystatsLocation.str.extract(r"(QTS\d+)")[0]; st["QTD"] = st.summarystatsLocation.str.extract(r"(QTD\d+)")[0]; st["n"] = st.nSamples.astype(float); st["dataset"] = st.QTS.fillna(st.projectId) + "|" + st.biosampleId.fillna("?") + "|" + st.condition.fillna("?") + "|" + st.n.astype(int).astype(str)
    m = pd.read_csv(REPO / "Data/eqtl_catalogue_r8_meta/dataset_metadata.tsv", sep="\t"); a = m.drop_duplicates(["study_id", "tissue_id", "condition_label"]).set_index(["study_id", "tissue_id", "condition_label"]); b = m.drop_duplicates(["study_id", "tissue_id"]).set_index(["study_id", "tissue_id"])
    k1 = pd.MultiIndex.from_arrays([st.QTS, st.biosampleId, st.condition]); k2 = pd.MultiIndex.from_arrays([st.QTS, st.biosampleId])
    for c in ("tissue_label", "study_type"):
        st[c] = a[c].reindex(k1).to_numpy(); st[c] = st[c].fillna(pd.Series(b[c].reindex(k2).to_numpy(), index=st.index))
    q = m.set_index("dataset_id").sample_size; st["n_meta_same_QTD"] = st.QTD.map(q); st["in_meta"] = st.tissue_label.notna()
    t = st.tissue_label.fillna("").str.lower(); st["blood_immune"] = st.in_meta & ((t == "blood") | t.apply(lambda x: any(re.search(r"\b" + re.escape(k) + r"\b", x) for k in KW)) & ~t.str.contains("lcl|macrophage|microglia"))
    return st[["studyId", "projectId", "studyType", "QTS", "QTD", "dataset", "n", "n_meta_same_QTD", "tissue_label", "study_type", "blood_immune", "in_meta"]]


def signals(which):
    """All known-truth signals of the set (with lead position, block, gene) and the named pairs (replication only)."""
    out = V.S1 if which == 0 else V.S2; K = V.cand(out); L = pd.read_parquet(out / "loci.parquet")
    if which == 0:
        L = L[~L.seen]; pairs = set()
    else:
        L["multi"], pairs = V.multi_and_named(K, L); L = L[L.study.isin(V.ALL4) & ~L.multi]
    return out, K, L[["studyLocusId", "gene", "block", "chromosome", "position"]].reset_index(drop=True), pairs


def dataset_calls(which, S):
    """Rows = (dataset, signal) where the dataset names at least one gene: genes, single, called, wrong."""
    out, K, L, pairs = signals(which); C = pd.read_parquet(out / "coloc.parquet", columns=["studyLocusId", "study", "geneId", "kind", "cis", "h4"]); C = C[C.kind.isin(["eqtl", "sceqtl"]) & C.studyLocusId.isin(set(L.studyLocusId))]
    present = set(C.study); C = C[C.cis & (C.h4 >= .8)].merge(K.K[["studyLocusId", "gene"]].rename(columns={"gene": "geneId"}), on=["studyLocusId", "geneId"]); C = C.merge(S[["studyId", "dataset"]], left_on="study", right_on="studyId")
    D = C.groupby(["dataset", "studyLocusId"]).geneId.agg(lambda v: sorted(set(v))).rename("genes").reset_index().merge(L, on="studyLocusId"); D["single"] = D.genes.str.len() == 1; D["called"] = [x[0] if len(x) == 1 else None for x in D.genes]
    D = D[~(D.single & np.array([(g, c) in pairs for g, c in zip(D.gene, D.called)]))].reset_index(drop=True); D["wrong"] = D.single & (D.called != D.gene); D["set"] = SETS[which]
    g = V.gtex_single(which)[2]; gw = g[g.called != g.truth].set_index("studyLocusId").called; D["gtex_wrong"] = D.studyLocusId.isin(gw.index); D["same_as_gtex"] = D.gtex_wrong & (D.called == D.studyLocusId.map(gw)); return D, present


def both():
    S = datasets(); a, pa_ = dataset_calls(0, S); b, pb = dataset_calls(1, S); D = pd.concat([a, b], ignore_index=True); present = pa_ | pb
    D = D.merge(S.drop_duplicates("dataset")[["dataset", "n", "tissue_label", "study_type", "blood_immune", "projectId"]], on="dataset", how="left"); D["gene_set"], D["block_set"] = D.gene, D.block; D["gene"] = D.set + "|" + D.gene
    D["block"] = pooled_blocks(D); return D, S, present


def pooled_blocks(D):
    """Blocks over the distinct signals of both sets (1 Mb, hg38 leads; v152_lib.pooled_blocks), mapped back to the rows."""
    u = D.drop_duplicates(["set", "studyLocusId"])[["set", "studyLocusId", "chromosome", "position"]].reset_index(drop=True); u["block"] = V.pooled_blocks(u)
    m = pd.Series(u.block.to_numpy(), index=pd.MultiIndex.from_frame(u[["set", "studyLocusId"]])); return m.reindex(pd.MultiIndex.from_frame(D[["set", "studyLocusId"]])).to_numpy()


def bins(S, present):
    """Tercile cut points of sample size among blood/immune bulk datasets with any colocalisation row at the signals (dataset level)."""
    x = S[S.blood_immune & (S.study_type == "bulk") & S.studyId.isin(present)].drop_duplicates("dataset"); q = np.quantile(x.n, [1 / 3, 2 / 3]); return x[["dataset", "n", "tissue_label"]].reset_index(drop=True), [float(v) for v in q]


def size_bin(n, q):
    return np.where(n <= q[0], "small", np.where(n <= q[1], "middle", "large"))
