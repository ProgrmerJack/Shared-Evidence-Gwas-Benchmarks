"""v161 shared definitions: is error class c of v155 (the protein credible set shares no variant with any eQTL credible set of the encoding gene, though such sets lie within 1 Mb) a distinct signal, or the same signal fine-mapped
into disjoint credible sets? Everything below was fixed before any r^2 was computed.
Calls: every class c call of v155 (results/v155_error_classes/classes.parquet), both sets. ARIC_AA signals are EXCLUDED (no African reference on disk); MESA_ALL (multi-ethnic) and all other studies use the European reference
(UKB-PPP, Sun 2018 / INTERVAL, EPIC-Norfolk and ARIC_EA are European).
Protein lead: the lead variant of the error map (results/v158_error_map/error_map.tsv: v136 loci.variantId; v138 loci.lead, else the highest-PIP variant).
Encoding-gene eQTL leads: lead variant of every Open Targets 25.12 credible set of kind eqtl / sceqtl (GTEx and eQTL Catalogue), not trans, whose study gene is the encoding gene and whose lead lies within 1 Mb of the signal position
(the v155 'near' rule). Positive control: lead variants of the credible sets of the WRONGLY CALLED gene that colocalise with the protein set in GTEx (coloc.parquet: kind eqtl, project GTEx, cis, h4 >= 0.8) - the sets that made the call.
LD reference: 1000 Genomes Phase 3 European PLINK files (489 people; Data/reference/1000G_Phase3_plinkfiles.tgz, extracted by v149 to data_cache/v149_mr_protocol/ld, or here to data_cache/v161_class_c_ld/ld if absent);
hg38 -> hg19 by pyliftover (0-based); a variant matches when chromosome, hg19 position and the allele pair agree. r^2 = squared Pearson correlation of allele dosages over people genotyped at both variants.
Statistics: per call, PRIMARY max r^2 between the protein lead and any matched encoding-gene eQTL lead; secondary r^2 with the nearest matched one (smallest hg38 distance to the protein lead). Classes: 'same signal' max r^2 >= 0.8,
'ambiguous' 0.1 to < 0.8, 'distinct' < 0.1; sensitivity cut 0.5. Calls whose protein lead, or all of whose encoding-gene leads, have no reference match are counted and left out of the shares.
Words: 'same signal' share >= 50% -> 'class c is mostly one signal split by fine-mapping; the mechanism claim does not stand'; 'distinct' share >= 50% -> 'class c is mostly distinct signals'; otherwise 'mixed'.
Shares: each gene weight 1 (gene key = set | encoding gene), blocks of signals 1 Mb over both sets (v152_lib.pooled_blocks), v136_05.Boot (5,000 replicates), as v155 pooled.
"""
import glob
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v161_class_c_ld"; OTX = Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction"
sys.path.insert(0, str(REPO / "code/4_consequences/v152_second_source"))
import v152_lib as V  # noqa: E402

A = V.A; SETS = V.SETS; WIN = 1_000_000; LIVER = "UBERON_0001114"  # GTEx liver (right lobe of liver), as in the Open Targets study table and the eQTL Catalogue metadata


def ld_dir():
    for d in (REPO / "data_cache/v149_mr_protocol/ld/1000G_EUR_Phase3_plink", REPO / "data_cache/v161_class_c_ld/ld/1000G_EUR_Phase3_plink"):
        if (d / "1000G.EUR.QC.1.bed").exists():
            return d
    d = REPO / "data_cache/v161_class_c_ld/ld"; d.mkdir(parents=True, exist_ok=True)
    with tarfile.open(REPO / "Data/reference/1000G_Phase3_plinkfiles.tgz") as t:
        t.extractall(d, members=[m for m in t.getmembers() if m.name.startswith("1000G_EUR_Phase3_plink/") and not m.name.endswith("/")], filter="data")
    return d / "1000G_EUR_Phase3_plink"


def calls():
    """Class c calls (both sets, ARIC_AA left out) with protein lead and signal position."""
    C = pd.read_parquet(REPO / "results/v155_error_classes/classes.parquet"); C = C[C.cls == "c"][["set", "studyLocusId", "gene_set", "block", "chromosome", "position", "truth", "called"]].rename(columns={"gene_set": "enc"})
    M = pd.read_csv(REPO / "results/v158_error_map/error_map.tsv", sep="\t", usecols=["set", "studyLocusId", "lead variant"]); C = C.merge(M, on=["set", "studyLocusId"], how="left"); n0 = len(C)
    aa = C.studyLocusId.str.startswith("ARIC_AA|"); C = C[~aa].reset_index(drop=True); C["gene"] = C.set + "|" + C.enc; return C, {"class c calls": n0, "ARIC_AA calls left out": int(aa.sum())}


def study_table():
    return ds.dataset(sorted(glob.glob(str(OTX / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "geneId", "projectId", "studyType", "biosampleId"], filter=pc.field("studyType").isin(["eqtl", "sceqtl"])).to_pandas().drop_duplicates("studyId")


def credible_sets(studies=None, ids=None):
    """Open Targets 25.12 QTL credible sets (lead variant, position, trans flag), by study ids or by studyLocusId."""
    f = pc.field("studyId").isin(pa.array(sorted(studies))) if studies is not None else pc.field("studyLocusId").isin(pa.array(sorted(ids)))
    return ds.dataset(sorted(glob.glob(str(OTX / "credible_set_25.12/*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "studyId", "variantId", "chromosome", "position", "isTransQtl"], filter=f).to_pandas()


def encoding_leads(C, st):
    s = st[st.geneId.isin(set(C.truth))]; E = credible_sets(studies=set(s.studyId)); E = E[E.isTransQtl != True].merge(s[["studyId", "geneId", "projectId", "biosampleId"]], on="studyId")  # noqa: E712
    E = C[["set", "studyLocusId", "truth", "chromosome", "position"]].rename(columns={"chromosome": "c", "position": "p"}).merge(E.rename(columns={"studyLocusId": "eqtl_set", "geneId": "truth"}), on="truth")
    E = E[(E.chromosome.astype(str) == E.c.astype(str)) & ((E.position - E.p).abs() <= WIN)]; return E.drop(columns=["c", "p", "isTransQtl"]).reset_index(drop=True)


def control_leads(C):
    o = []
    for w, folder in ((0, V.S1), (1, V.S2)):
        c = pd.read_parquet(folder / "coloc.parquet", columns=["studyLocusId", "right", "geneId", "kind", "project", "cis", "h4"]); x = C[C.set == SETS[w]]
        c = c[(c.kind == "eqtl") & (c.project == "GTEx") & c.cis & (c.h4 >= .8)].merge(x[["set", "studyLocusId", "called"]], left_on=["studyLocusId", "geneId"], right_on=["studyLocusId", "called"]); o.append(c[["set", "studyLocusId", "right"]])
    o = pd.concat(o).drop_duplicates(); L = credible_sets(ids=set(o.right)); return o.merge(L[["studyLocusId", "variantId"]].rename(columns={"studyLocusId": "right"}), on="right")


def lift(ids):
    """hg38 Open Targets ids -> (chrom, hg19 pos, frozenset of alleles), or None."""
    from pyliftover import LiftOver
    lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); o = {}
    for v in ids:
        p = str(v).split("_")
        if len(p) != 4 or not p[1].isdigit():
            o[v] = None; continue
        r = lo.convert_coordinate("chr" + p[0], int(p[1]) - 1); o[v] = (p[0], r[0][1] + 1, frozenset((p[2], p[3]))) if r and r[0][0] == "chr" + p[0] else None
    return o


class Panel:
    """Allele dosages of matched variants from the PLINK .bed files (SNP-major)."""

    def __init__(self, d):
        self.d = d; self.bim = {}; self.n = sum(1 for _ in open(d / "1000G.EUR.QC.1.fam"))

    def index(self, ch):
        if ch not in self.bim:
            b = pd.read_csv(self.d / f"1000G.EUR.QC.{ch}.bim", sep="\t", header=None, usecols=[3, 4, 5], names=["pos", "a1", "a2"], dtype={"a1": str, "a2": str}); b["i"] = np.arange(len(b)); self.bim[ch] = {}
            for p, a, c, i in zip(b.pos, b.a1, b.a2, b.i):
                self.bim[ch].setdefault(int(p), []).append((frozenset((a, c)), i))
        return self.bim[ch]

    def find(self, key):
        if key is None or key[0] not in {str(c) for c in range(1, 23)}:
            return None
        for al, i in self.index(key[0]).get(key[1], []):
            if al == key[2]:
                return (key[0], i)
        return None

    def dosage(self, ch, rows):
        nb = (self.n + 3) // 4; out = {}
        with open(self.d / f"1000G.EUR.QC.{ch}.bed", "rb") as f:
            for i in sorted(set(rows)):
                f.seek(3 + i * nb); b = np.frombuffer(f.read(nb), np.uint8); g = np.stack([(b >> s) & 3 for s in (0, 2, 4, 6)], 1).ravel()[:self.n]
                out[i] = np.select([g == 0, g == 2, g == 3], [2.0, 1.0, 0.0], np.nan)
        return out


def r2(x, y):
    k = ~(np.isnan(x) | np.isnan(y))
    if k.sum() < 50 or x[k].std() == 0 or y[k].std() == 0:
        return np.nan
    return float(np.corrcoef(x[k], y[k])[0, 1] ** 2)


def ld_class(m):
    return np.where(np.isnan(m), "no match", np.where(m >= .8, "same signal", np.where(m >= .1, "ambiguous", "distinct")))


def word(same, dist):
    return "class c is mostly one signal split by fine-mapping; the mechanism claim does not stand" if same >= 50 else "class c is mostly distinct signals" if dist >= 50 else "mixed"
