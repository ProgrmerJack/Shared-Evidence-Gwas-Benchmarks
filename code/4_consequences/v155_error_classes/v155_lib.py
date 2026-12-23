"""v155 shared definitions: why are the single GTEx calls wrong? Every wrong single GTEx call of the first set (v136 new genes, all signals: 578) and of the replication set (v138 corrected primary: 626) is put in ONE class,
by rules fixed before any repeat rate per class is computed. T = encoding gene; 'eQTL' = Open Targets 25.12 QTL credible sets of kind eqtl or sceqtl (GTEx and eQTL Catalogue datasets; gene expression, exon and microarray
quantifications), not flagged trans. Eo = rows of the stage's coloc.parquet at the signal for gene T, kind eqtl/sceqtl, cis (an eQTL credible set of T sharing at least one variant with the pQTL credible set; h4 as stored).
E = all cis eQTL credible sets of T in the release (credible-set table under the external root).
Rules, applied in this order:
  d  unclassifiable: no lead position for the signal, or T has coloc rows of kind eqtl/sceqtl at the signal flagged only as not cis;
  e  'encoding gene colocalises outside GTEx': max h4 over Eo >= 0.8 (cannot be a GTEx dataset, or GTEx would have named T as well);
  b  'encoding gene loses': Eo not empty, max h4 over Eo < 0.8 (subcount: an overlapping GTEx set exists or not);
  c  'distinct credible set': Eo empty, and E has a set whose lead lies within 1 Mb of the pQTL lead (same chromosome);
  a  'no eQTL credible set near the signal': Eo empty and no set of E within 1 Mb of the pQTL lead (subcount: T has no cis eQTL credible set anywhere in the release).
Repeat rates per class (the outcome; computed only in v155_02): other cohorts = all bulk eQTL projects other than GTEx (stored calls, source 'eother', the v136/v138 definition): (i) where the others name exactly one gene,
share naming the same wrong gene (F62: 71.5%); (ii) over all wrong calls, share where the others name the called gene alone or among several (F62: 46.1%).
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v155_error_classes"; OTX = Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction"
sys.path.insert(0, str(REPO / "code/4_consequences/v152_second_source"))
import v152_lib as V  # noqa: E402

A = V.A; EK = ("eqtl", "sceqtl"); WIN = 1_000_000; SETS = V.SETS
CLASSES = {"a": "no eQTL credible set of the encoding gene near the signal", "b": "encoding gene has an overlapping eQTL credible set but loses (h4 < 0.8)", "c": "encoding gene has an eQTL credible set near the signal that shares no variant with the pQTL set",
           "e": "encoding gene colocalises (h4 >= 0.8) outside GTEx only", "d": "unclassifiable"}


def wrong(which):
    """Wrong single GTEx calls of set `which`, with lead position and block."""
    out, K, D = V.gtex_single(which); D = D[D.called != D.truth].reset_index(drop=True); D["set"] = SETS[which]; return out, D


def eqtl_sets(genes):
    """All QTL credible sets of kind eqtl / sceqtl in the Open Targets 25.12 credible-set table whose study gene is in `genes`: geneId, studyId, project, chromosome, position, trans."""
    st = ds.dataset(sorted(glob.glob(str(OTX / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "geneId", "projectId", "studyType"], filter=pc.field("studyType").isin(list(EK))).to_pandas(); st = st[st.geneId.isin(genes)].drop_duplicates("studyId")
    ids = pa_array(st.studyId); t = ds.dataset(sorted(glob.glob(str(OTX / "credible_set_25.12/*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "studyId", "chromosome", "position", "isTransQtl"], filter=pc.field("studyId").isin(ids)).to_pandas()
    t = t.merge(st[["studyId", "geneId", "projectId"]], on="studyId"); t["trans"] = t.isTransQtl.eq(True); return t.drop(columns="isTransQtl")


def pa_array(x):
    import pyarrow as pa
    return pa.array(sorted(set(x)))


def classify(out, D, E):
    """One class per wrong call (rules in the module docstring); returns D with columns cls, max_h4_T, gtex_overlap, n_near, any_cis_set, d_near_kb."""
    C = pd.read_parquet(out / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4"]); C = C[C.kind.isin(EK)]; C = C.merge(D[["studyLocusId", "truth"]], left_on=["studyLocusId", "geneId"], right_on=["studyLocusId", "truth"])
    ci = C[C.cis]; mx = ci.groupby("studyLocusId").h4.max(); gx = set(ci.studyLocusId[ci.project == "GTEx"]); notcis = set(C.studyLocusId[~C.cis]) - set(ci.studyLocusId)
    Ec = E[~E.trans]; byg = {g: x for g, x in Ec.groupby("geneId")}; o = []
    for s, t, ch, pos in zip(D.studyLocusId, D.truth, D.chromosome.astype(str), D.position):
        x = byg.get(t); near = x[(x.chromosome.astype(str) == ch) & ((x.position - pos).abs() <= WIN)] if x is not None and pd.notna(pos) else None; nn = 0 if near is None else len(near); dk = float((near.position - pos).abs().min() / 1000) if nn else np.nan
        if pd.isna(pos) or s in notcis:
            c = "d"
        elif s in mx.index:
            c = "e" if mx[s] >= .8 else "b"
        else:
            c = "c" if nn else "a"
        o.append((c, float(mx.get(s, np.nan)), s in gx, nn, x is not None, dk))
    D = D.copy(); D[["cls", "max_h4_T", "gtex_overlap", "n_near", "any_cis_set", "d_near_kb"]] = pd.DataFrame(o, index=D.index); return D


def others(out, D):
    """Other-cohort calls at each wrong call (stored calls.parquet, source eother): one gene named, the same wrong gene named alone, the called gene named alone or among several."""
    e = pd.read_parquet(out / "calls.parquet", columns=["studyLocusId", "source_e", "genes"]); e = e[e.source_e == "eother"].set_index("studyLocusId").genes; g = [list(e.get(s, [])) for s in D.studyLocusId]
    D = D.copy(); D["o_one"] = [len(x) == 1 for x in g]; D["o_same_alone"] = [len(x) == 1 and x[0] == c for x, c in zip(g, D.called)]; D["o_has"] = [c in x for x, c in zip(g, D.called)]; D["o_silent"] = [len(x) == 0 for x in g]; return D


def pooled(Ds):
    P = pd.concat(Ds, ignore_index=True); P["gene"] = P.set + "|" + P.gene; P["block"] = V.pooled_blocks(P); return P
