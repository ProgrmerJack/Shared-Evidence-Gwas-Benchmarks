"""v152 shared loader: signals where GTEx names exactly one gene AND the other bulk eQTL cohorts name exactly one gene, in the first protein set (v136: UKB-PPP and Sun 2018, new genes, all signals)
and in the replication set (v138 corrected primary: ARIC European and African American, MESA, EPIC; named cases and several-gene assays left out). Three judges per signal: the GTEx call, the other-cohort call, the encoding gene.
Calls by the v138_01 rule (h4 >= 0.8, QTL lead within 1 Mb of the gene, gene among the candidates, union over tissues and studies). cS2G picks with and without the GTEx strategy are the stored ones (published weights,
ties to the nearest gene, silence filled by the nearest gene body); gains by v136_05.gains, bootstrap by v136_05.Boot.
Label source: other cohorts = bulk eQTL projects other than GTEx, WITHOUT the two Estonian Biobank cohorts (Lepik_2017, Kasela_2017), whose biobank also contributed EGCUT samples to eQTLGen, an input of cS2G
(set EXCL = () for the v136/v138 definition). No other eQTL Catalogue project is an input of cS2G (its eQTL strategies are GTEx and eQTLGen only).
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

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v152_second_source"; S1 = REPO / "results/v136_real_errors"; S2 = REPO / "results/v138_replication"
sys.path[:0] = [str(REPO / "code/4_consequences/v136_real_errors"), str(REPO / "code/4_consequences/v138_replication"), str(REPO / "code/2_evidence_sharing/v117_v118_swap"), str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
_argv = sys.argv; sys.argv = sys.argv[:1]
import v136_02_picks as P  # noqa: E402
import v136_05_analysis as A  # noqa: E402
from v138_01_build import calls as v138_calls  # noqa: E402
sys.argv = _argv

EXCL = ("Lepik_2017", "Kasela_2017"); ALL4 = ("EPIC", "MESA_ALL", "ARIC_EA", "ARIC_AA"); CELL = ("cs2g", "FULL", "noGTEX", "gtex"); SETS = ("first protein set (UKB-PPP, Sun 2018)", "replication (ARIC, MESA, EPIC)")


def cand(out):
    P.OUT = out; return P.Cand()


def picks(out):
    z = np.load(out / "picks_cs2g.npz"); return {"cs2g": {a: z[a] for a in z.files}}


def other_calls(out, K, excl):
    """Calls of every source at every signal of the set, with the projects in excl removed from the colocalisation table first."""
    C = pd.read_parquet(out / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4"]); C = C[~C.project.isin(excl)]; D = v138_calls(C, K.K)
    D["single"] = D.genes.str.len() == 1; D["called"] = [x[0] if len(x) == 1 else None for x in D.genes]; return D


def check_calls(out, K):
    """With nothing removed, the rebuilt calls equal the stored calls of the stage (all four sources)."""
    a = other_calls(out, K, ()); b = pd.read_parquet(out / "calls.parquet", columns=["studyLocusId", "source_e", "genes"]); m = a.merge(b, on=["studyLocusId", "source_e"], how="outer", indicator=True)
    same = [list(x) == list(y) for x, y in zip(m.genes_x, m.genes_y)] if (m._merge == "both").all() else [False]; return {"rows": len(m), "only one side": int((m._merge != "both").sum()), "all gene lists equal": bool(all(same))}


def multi_and_named(K, L):
    """Assays that stand for several genes, and (encoding gene, called gene) pairs whose called gene carries a protein-altering variant: the filters of the v138 corrected primary (Note 46a)."""
    t = pd.read_csv(glob.glob(str(REPO / "Data/pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); n = t.groupby("OlinkID").ensembl_gene_id.nunique(); multi = set(n.index[n > 1]); ph = set(t.pheno[t.OlinkID.isin(multi)])
    st = ds.dataset(sorted(glob.glob(str(Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction/study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "geneId", "projectId", "traitFromSource"], filter=pc.field("projectId") == "UKB_PPP_EUR").to_pandas()
    multi |= {re.search(r"(OID\d+)", s)[1] for s, tr in zip(st.studyId, st.traitFromSource) if "_" in str(tr).split(":")[0]}; ph |= {p for p, o in zip(t.pheno, t.OlinkID) if o in multi}; ml = L.assay.isin(multi | ph)
    alt = K.K[K.K.pip_alter >= .5]; enc = dict(zip(L.studyLocusId, L.gene)); tr_alt = set(K.K.studyLocusId[K.K.truth & (K.K.pip_alter > .01)]); pairs = {(enc[s], g) for s, g in zip(alt.studyLocusId, alt.gene) if g != enc[s] and s not in tr_alt}
    o = pd.read_parquet(S1 / "cand.parquet", columns=["studyLocusId", "gene", "pip_alter", "truth"]); oe = dict(zip(o.studyLocusId[o.truth], o.gene[o.truth])); ot = set(o.studyLocusId[o.truth & (o.pip_alter > .01)]); x = o[(o.pip_alter >= .5) & ~o.truth]; pairs |= {(oe[s], g) for s, g in zip(x.studyLocusId, x.gene) if s not in ot}
    return ml, pairs


def gtex_single(which):
    """The single GTEx calls of the published analysis of each set (F61: 1,568; F65 corrected: 2,221), with loci columns."""
    if which == 0:
        out = S1; K = cand(out); L = pd.read_parquet(out / "loci.parquet"); L = L[~L.seen]; D = pd.read_parquet(out / "calls.parquet"); D = D[(D.source_e == "gtex") & D.single].merge(L[["studyLocusId", "gene", "block", "chromosome", "position", "source"]], on="studyLocusId"); D = D.rename(columns={"source": "study"}); assert len(D) == 1568
    else:
        out = S2; K = cand(out); L = pd.read_parquet(out / "loci.parquet"); L["multi"], pairs = multi_and_named(K, L); D = pd.read_parquet(out / "calls.parquet"); D = D[(D.source_e == "gtex") & D.single].merge(L[["studyLocusId", "study", "gene", "block", "chromosome", "position", "multi"]], on="studyLocusId")
        D["named"] = [(a, b) in pairs for a, b in zip(D.gene, D.called)]; pr = D[D.study.isin(ALL4) & ~D.named]; assert len(pr) == 2224; D = pr[~pr.multi]; assert len(D) == 2221
    D = D.reset_index(drop=True); D["li"] = np.searchsorted(K.sl, D.studyLocusId.to_numpy(str)); assert (K.sl[D.li] == D.studyLocusId.to_numpy(str)).all(); D["rt"] = K.row(D.studyLocusId, D.truth); D["rc"] = K.row(D.studyLocusId, D.called); assert (D.rt >= 0).all() and (D.rc >= 0).all()
    return out, K, D


def eligible(which, excl=EXCL):
    """Signals of set `which` where GTEx and the other cohorts each name exactly one gene. Columns: rg / ro / rt = candidate row of the GTEx call, the other-cohort call, the encoding gene; f1 / f0 = picked row with / without GTEx."""
    out, K, D = gtex_single(which); O = other_calls(out, K, excl); O = O[(O.source_e == "eother") & O.single].set_index("studyLocusId").called; D = D[D.studyLocusId.isin(O.index)].reset_index(drop=True); D["other"] = D.studyLocusId.map(O)
    D["rg"] = D.rc; D["ro"] = K.row(D.studyLocusId, D.other); assert (D.ro >= 0).all(); Z = picks(out); assert len(Z["cs2g"]["sl"]) == len(K.sl) and (Z["cs2g"]["sl"] == K.sl).all()
    z = Z["cs2g"]; D["f1"], D["f0"] = z["FULL"][D.li], z["noGTEX"][D.li]; D["a1"], D["a0"] = z["FULL_answers"][D.li], z["noGTEX_answers"][D.li]; D["tie1"], D["tie0"] = z["FULL_tied"][D.li], z["noGTEX_tied"][D.li]; D["set"] = SETS[which]
    return D, Z


def pooled_blocks(D):
    """Blocks over the pooled signals of both sets: signals closer than 1 Mb (hg38 lead positions) form one block, so a gene measured in both sets is resampled as one."""
    q = D.assign(c=D.chromosome.astype(str)).sort_values(["c", "position"]); b = ((q.c != q.c.shift()) | (q.position - q.position.shift() > 1_000_000)).cumsum(); return b.reindex(D.index).to_numpy()


def judges(D, Z, fill=True):
    """Per signal, rows x seeds (cS2G has no seeds; v136_05.gains repeats it): gain of the GTEx strategy judged by the GTEx call, the other-cohort call and the encoding gene. fill False: a silent cS2G earns nothing."""
    o = {}
    for nm, col in (("G", "rg"), ("O", "ro"), ("T", "rt")):
        g = A.gains(Z, D.assign(rc=D[col]), CELL); c1, c0 = g["c1"], g["c0"]
        if not fill:
            c1, c0 = c1 * D.a1.to_numpy()[:, None], c0 * D.a0.to_numpy()[:, None]
        o[nm] = c1 - c0
    return o
