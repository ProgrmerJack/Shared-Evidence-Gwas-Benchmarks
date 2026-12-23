"""v158 shared definitions: a resource table of every wrong single GTEx call at the known-truth protein signals, and its overlap with GWAS credible sets of Open Targets 25.12.
Rows: the wrong single GTEx calls of the first set (v136 new genes, all signals; 578) and of the replication set (v138 corrected primary; 626), with the error class of v155 (results/v155_error_classes/classes.parquet).
Lead variant: v136 loci.variantId; v138 loci.lead, else the highest-PIP variant of the set with an Open Targets id. pQTL credible-set variants: v136 var.parquet; v138 var.parquet (Open Targets ids only).
Other cohorts naming a gene: coloc.parquet rows of kind eqtl or sceqtl, project other than GTEx, cis, h4 >= 0.8, gene among the signal's candidates.
GWAS overlap (v158_02): Open Targets 25.12 credible sets of studyType gwas (credible-set table under the external root) whose 'locus' contains an error-map lead variant (primary) or any variant of its pQTL credible set (secondary);
L2G top gene of a GWAS credible set = highest L2G 25.12 score (ties to the gene id string).
NAMED EXAMPLES (rules fixed in v158_01 before any GWAS set was read): a GWAS credible set containing the lead variant of a wrong call, whose GWAS study maps to a disease that shares a therapeutic area with a disease for which the
ENCODING gene has non-QTL genetic evidence in Open Targets 26.12 (Data/ot_26_12_evidence: gene_burden, clingen, gene2phenotype, orphanet, genomics_england, uniprot_variants); generic areas do not count (measurement, phenotype,
biological process, 'genetic, familial or congenital disease', medical procedure, non-human animal disease). Evidence with score below 0.5, or ClinGen classifications 'Refuted', 'Disputed', 'No Known Disease Relationship' or
'Limited', does not count. Go/no-go: at least 3 distinct GWAS loci (distinct error-map signal and trait) -> named examples with their evidence rows; fewer -> table only.
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v158_error_map"; OTX = Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction"; EV = REPO / "Data/ot_26_12_evidence"
sys.path.insert(0, str(REPO / "code/4_consequences/v152_second_source"))
import v152_lib as V  # noqa: E402

SETS = V.SETS; GENERIC = {"EFO_0001444", "EFO_0000651", "GO_0008150", "OTAR_0000018", "EFO_0002571", "MONDO_0005583"}; SOURCES = ("evidence_gene_burden", "evidence_clingen", "evidence_gene2phenotype", "evidence_orphanet", "evidence_genomics_england", "evidence_uniprot_variants")
CLINGEN_DROP = {"Refuted", "Disputed", "No Known Disease Relationship", "Limited"}; MIN_SCORE = 0.5


def symbols():
    t = pd.concat([pd.read_parquet(f, columns=["id", "approvedSymbol"]) for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/target/*.parquet")))]); return t.drop_duplicates("id").set_index("id").approvedSymbol


def error_map():
    """One row per wrong single GTEx call, with variants of its pQTL credible set (list)."""
    sym = symbols(); cls = pd.read_parquet(REPO / "results/v155_error_classes/classes.parquet", columns=["set", "studyLocusId", "cls"]); rows = []
    for w in (0, 1):
        out, K, D = V.gtex_single(w); D = D[D.called != D.truth].reset_index(drop=True); L = pd.read_parquet(out / "loci.parquet").set_index("studyLocusId")
        if w == 0:
            var = pd.read_parquet(out / "var.parquet"); lead = D.studyLocusId.map(L.variantId); prot = D.studyLocusId.map(L.studyId) + " (" + D.studyLocusId.map(L.assay).astype(str) + ")"
        else:
            var = pd.read_parquet(out / "var.parquet").rename(columns={"set": "studyLocusId"}); top = var.sort_values("pip", ascending=False).drop_duplicates("studyLocusId").set_index("studyLocusId").variantId; lead = D.studyLocusId.map(L.lead).fillna(D.studyLocusId.map(top)); prot = D.study + " (" + D.studyLocusId.map(L.assay).astype(str) + ")"
        vs = var[var.studyLocusId.isin(set(D.studyLocusId))].groupby("studyLocusId").variantId.agg(lambda v: sorted(set(v)))
        C = pd.read_parquet(out / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "tissue", "cis", "h4"]); C = C[C.cis & (C.h4 >= .8) & C.kind.isin(["eqtl", "sceqtl"]) & C.studyLocusId.isin(set(D.studyLocusId))].merge(K.K[["studyLocusId", "gene"]].rename(columns={"gene": "geneId"}), on=["studyLocusId", "geneId"])
        oth = C[C.project != "GTEx"].groupby(["studyLocusId", "geneId"]).project.agg(lambda v: ";".join(sorted(set(v)))); gt = C[(C.project == "GTEx") & (C.kind == "eqtl")].groupby(["studyLocusId", "geneId"]).agg(t=("tissue", lambda v: len(set(v))), h=("h4", "max"))
        e = pd.read_parquet(out / "calls.parquet", columns=["studyLocusId", "source_e", "genes"]); e = e[e.source_e == "eother"].set_index("studyLocusId").genes
        X = pd.DataFrame({"set": SETS[w], "studyLocusId": D.studyLocusId, "protein study (assay)": prot, "lead variant": lead, "chromosome": D.chromosome.astype(str), "position": D.position, "encoding gene": D.truth, "encoding symbol": D.truth.map(sym), "called gene": D.called, "called symbol": D.called.map(sym)})
        X["GTEx tissues naming the called gene"] = [int(gt.t.get((s, g), 0)) for s, g in zip(X.studyLocusId, X["called gene"])]; X["GTEx max h4, called gene"] = [float(gt.h.get((s, g), np.nan)) for s, g in zip(X.studyLocusId, X["called gene"])]
        X["other cohorts naming the called gene"] = [oth.get((s, g), "") for s, g in zip(X.studyLocusId, X["called gene"])]; X["other cohorts naming the encoding gene"] = [oth.get((s, g), "") for s, g in zip(X.studyLocusId, X["encoding gene"])]
        g = [list(e.get(s, [])) for s in X.studyLocusId]; X["other bulk cohorts name one gene"] = [len(x) == 1 for x in g]; X["other bulk cohorts name the same wrong gene alone"] = [len(x) == 1 and x[0] == c for x, c in zip(g, X["called gene"])]
        X["pQTL credible-set variants"] = X.studyLocusId.map(vs).apply(lambda v: v if isinstance(v, list) else []); rows.append(X)
    X = pd.concat(rows, ignore_index=True); X = X.merge(cls, on=["set", "studyLocusId"], how="left").rename(columns={"cls": "error class (v155)"}); return X


def disease_areas():
    d = pd.read_parquet(glob.glob(str(EV / "disease/*.parquet"))[0], columns=["id", "name", "therapeuticAreas"]); return d.set_index("id")


def evidence(genes):
    """Non-QTL genetic evidence rows of Open Targets 26.12 for the genes, after the score / ClinGen rule."""
    o = []
    for s in SOURCES:
        for f in sorted(glob.glob(str(EV / s / "*.parquet"))):
            t = pd.read_parquet(f); t = t[t.targetId.isin(genes)]
            if len(t):
                o.append(t.assign(source_folder=s))
    E = pd.concat(o, ignore_index=True) if o else pd.DataFrame(); E = E[E.score.fillna(0) >= MIN_SCORE]
    if "confidence" in E:
        E = E[~((E.datasourceId == "clingen") & E.confidence.isin(CLINGEN_DROP))]
    return E.reset_index(drop=True)
