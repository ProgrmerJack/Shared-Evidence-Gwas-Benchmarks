"""v138_00 — Amendment 46: cis-pQTL credible sets of independent studies, fine-mapped by their authors on individual-level data, in one table. Nothing is compared with a pick.
EPIC: EPIC-Norfolk, Olink Explore, 1,180 (Koprulu 2023; hg19, lifted). MESA_<ancestry>: TOPMed MESA, Olink Explore, tensorQTL SuSiE (Krueger 2026; hg38). ARIC_EA / ARIC_AA: ARIC, SomaScan, 7,213 / 1,871 (Zhang 2022; hg38); ONLY variants with
PIP above 0.5 are released, so a set is one variant and the rest of its probability is unknown. UKB_INSAMPLE: UKB-PPP once more, the authors' own in-sample fine-mapping (same people as F61, not a replication; it tests the reference-LD problem).
Variant ids are brought to the form chr_pos_ref_alt of the Open Targets variant table. Writes results/v138_replication/{signals,var,var_all}.parquet, counts_signals.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v138_replication/ (F65); amendments named in its code: Amendment 46, Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v136_real_errors.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v138_replication/v138_00_signals.py  (logged runtime 15 s, logs/v138/v138_00_signals.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v138/v138_00_signals.py
End of reproduction notes.
"""
import os
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v138_replication"; D = REPO / "Data"; sys.path[:0] = [str(REPO / "code/1_core/v100_v104_corrected_pipeline"), str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/4_consequences/v136_real_errors")]
from v100_10_b1_benchmarks import genes_pc  # noqa: E402


def lifter():
    from pyliftover import LiftOver
    lo = LiftOver(str(Path.home() / ".pyliftover/hg19ToHg38.over.chain.gz")) if (Path.home() / ".pyliftover/hg19ToHg38.over.chain.gz").exists() else LiftOver(next(iter(glob.glob(str(D / "ucsc_chain_hg19_hg38/*19*38*.gz"))))); return lambda c, p: (lambda r: (r[0][0][3:], r[0][1]) if r else (None, -1))(lo.convert_coordinate(f"chr{c}", int(p)))


def epic(g):
    f = glob.glob(str(D / "pqtl_epic_norfolk_zenodo_7576293/*20230125.txt.gz"))[0]; o = []
    for x in pd.read_csv(f, sep="\t", usecols=["pheno", "chr", "pos", "Allele1", "Allele2", "Pvalue", "pip", "cs"], dtype={"chr": str}, chunksize=1_000_000):
        o.append(x[x.cs.notna()])
    x = pd.concat(o); t = pd.read_csv(glob.glob(str(D / "pqtl_epic_norfolk_zenodo_7576293/*targets*"))[0], sep="\t", dtype=str); x["gene"] = x.pheno.map(dict(zip(t.pheno, t.ensembl_gene_id))); lf = lifter(); m = {k: lf(*k) for k in set(zip(x.chr, x.pos))}; q = [m[k] for k in zip(x.chr, x.pos)]; x["chrom"], x["p38"] = [a for a, _ in q], [b for _, b in q]; x["a"], x["b"] = x.Allele1.str.upper(), x.Allele2.str.upper()
    return pd.DataFrame({"study": "EPIC", "assay": x.pheno, "gene": x.gene, "cs": x.cs.astype(int).astype(str), "chrom": x.chrom, "pos": x.p38, "a": x.a, "b": x.b, "rs": None, "pip": x.pip})


def mesa(g, anc):
    x = pd.read_csv(D / f"pqtl_mesa_zenodo_15483845/cis_finemap_{anc}.tsv", sep="\t"); t = pd.read_csv(glob.glob(str(D / "pqtl_epic_norfolk_zenodo_7576293/*targets*"))[0], sep="\t", dtype=str); m = dict(zip(t.OlinkID, t.ensembl_gene_id)); st = ds.dataset(sorted(glob.glob(str(Path(os.environ.get("NEWBIO_ROOT", str(D.parent.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction/study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "geneId", "projectId"], filter=pc.field("projectId") == "UKB_PPP_EUR").to_pandas()
    for s, e in zip(st.studyId, st.geneId):  # Olink ids not in the EPIC list: gene of the same assay in UKB-PPP
        m.setdefault(re.search(r"(OID\d+)", s)[1], e)
    v = x.variant_id.str.split(":", expand=True); return pd.DataFrame({"study": f"MESA_{anc}", "assay": x.gene_id, "gene": x.gene_id.map(m), "cs": x.cs_label.astype(str), "chrom": v[0].str[3:], "pos": v[1].astype(int), "a": v[2], "b": v[3], "rs": None, "pip": x.pip})


def aric(g, anc):
    f = D / "pqtl_aric_zhang2022/MOESM4_ESM.xlsx"; x = pd.read_excel(f, sheet_name="ST10.1-- fine mapping (EA)" if anc == "EA" else "ST10.2-- fine mapping (AA)", header=None).iloc[2:, :7]; x.columns = ["assay", "symbol", "chrom", "rs", "pos", "pip", "p"]; s = pd.read_excel(f, sheet_name="ST3.1--significant SOMAmer (EA)" if anc == "EA" else "ST3.2--significant SOMAmer (AA)", header=None).iloc[2:, :7]; s.columns = ["assay", "target", "name", "uni", "symbol", "chrom", "tss"]; u = {}
    for f2 in sorted(glob.glob(str(D / "ot_25_12/target/*.parquet"))):
        for r in ds.dataset(f2, format="parquet").to_table(columns=["id", "proteinIds"], filter=pc.field("biotype") == "protein_coding").to_pylist():
            for q in r["proteinIds"] or []:
                if q["source"] == "uniprot_swissprot":
                    u.setdefault(q["id"], set()).add(r["id"])
    sy = genes_pc().drop_duplicates("symbol").set_index("symbol").gene.to_dict(); un = s.drop_duplicates("assay").set_index("assay").uni.astype(str).to_dict(); gene = {}
    for a, k in zip(x.assay, x.symbol.astype(str)):  # one UniProt entry, one gene; the symbol must agree when it is known. Complexes are left out.
        q = [z for z in re.split(r"[ ,;|]+", un.get(a, "")) if z and z != "nan"]; h = u.get(q[0], set()) if len(q) == 1 else set(); gene[a] = next(iter(h)) if len(h) == 1 and (k not in sy or sy[k] in h) else None
    x = x[x.pip.notna() & x.pos.notna()]; return pd.DataFrame({"study": f"ARIC_{anc}", "assay": x.assay, "gene": x.assay.map(gene), "cs": x.rs.astype(str), "chrom": x.chrom.astype(str), "pos": x.pos.astype(int), "a": None, "b": None, "rs": x.rs.astype(str), "pip": x.pip.astype(float)})


def ukb_in_sample():
    """UKB-PPP again, NOT independent: the authors' own SuSiE credible sets on individual-level data (Sun 2023, Supplementary Table 16; cis signals; GRCh37)."""
    import openpyxl
    w = openpyxl.load_workbook(D / "pqtl_ukbppp_sun2023/MOESM3_ESM.xlsx", read_only=True, data_only=True)["ST16"]; rows = [q for q in w.iter_rows(values_only=True)]; h = next(i for i, q in enumerate(rows) if q and "CS PIPs" in q); ix = {str(k): i for i, k in enumerate(rows[h]) if k}; st = ds.dataset(sorted(glob.glob(str(Path(os.environ.get("NEWBIO_ROOT", str(D.parent.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction/study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "geneId", "projectId"], filter=pc.field("projectId") == "UKB_PPP_EUR").to_pandas(); m = {re.search(r"(OID\d+)", s)[1]: e for s, e in zip(st.studyId, st.geneId)}; lf = lifter(); memo = {}; o = []
    for n, q in enumerate(rows[h + 1:]):
        if not q or not q[0] or str(q[ix["Cis/trans"]]).strip().lower() != "cis":
            continue
        a = str(q[0]); e = m.get(re.search(r"(OID\d+)", a)[1])
        for v, y in zip(str(q[ix["CS variant IDs"]]).split(","), str(q[ix["CS PIPs"]]).split(",")):
            c, b, x, z = v.strip().split(":")[:4]; k = (c, int(b)); memo.setdefault(k, lf(*k)); o.append(("UKB_INSAMPLE", a, e, str(n), memo[k][0], memo[k][1], x, z, None, float(y)))
    return pd.DataFrame(o, columns=["study", "assay", "gene", "cs", "chrom", "pos", "a", "b", "rs", "pip"])


def ids(X):
    """Open Targets id of every variant: by position and alleles (either order), or by position and rs number."""
    want = pa.array(sorted(set(X.pos.astype(int)))); T = []
    for f in sorted(glob.glob(str(D / "ot_25_12/variant/*.parquet"))):
        T.append(ds.dataset(f, format="parquet").to_table(columns=["variantId", "chromosome", "position", "referenceAllele", "alternateAllele", "rsIds"], filter=pc.field("position").isin(want)).to_pandas())
    T = pd.concat(T); k = {(c, p, r, a): v for v, c, p, r, a in zip(T.variantId, T.chromosome.astype(str), T.position, T.referenceAllele, T.alternateAllele)}; rs = {}
    for v, c, p, q in zip(T.variantId, T.chromosome.astype(str), T.position, T.rsIds):
        for y in q if q is not None else ():
            rs.setdefault((c, p, y), v)
    o = []
    for c, p, a, b, r in zip(X.chrom, X.pos, X.a, X.b, X.rs):
        o.append(k.get((c, p, a, b)) or k.get((c, p, b, a)) if a else rs.get((c, p, r)))
    return o


def main():
    OUT.mkdir(exist_ok=True); g = genes_pc().drop_duplicates("gene").set_index("gene"); X = pd.concat([epic(g), *[mesa(g, a) for a in ("EUR", "AFR", "HIS", "CHN", "ALL")], aric(g, "EA"), aric(g, "AA"), ukb_in_sample()], ignore_index=True); X["variantId"] = ids(X); X["set"] = X.study + "|" + X.assay.astype(str) + "|" + X.cs.astype(str); C = {}
    X["gene_ok"] = X.gene.isin(g.index); B = X.copy(); X = X[X.gene_ok].copy(); X["known"] = X.variantId.notna(); q = X.groupby("set"); S = q.agg(study=("study", "first"), assay=("assay", "first"), gene=("gene", "first"), n=("pip", "size"), pip_sum=("pip", "sum"), pip_top=("pip", "max")).reset_index(); S["pip_known"] = S["set"].map(X[X.known].groupby("set").pip.sum()).fillna(0)
    lead = X.sort_values(["set", "pip", "variantId"], ascending=[True, False, True]).drop_duplicates("set").set_index("set"); S["chromosome"], S["position"], S["lead"] = S["set"].map(lead.chrom), S["set"].map(lead.pos).astype(int), S["set"].map(lead.variantId); S["cis"] = (S.chromosome.astype(str) == S.gene.map(g.chrom).astype(str)) & ((S.position - S.gene.map(g.tss)).abs() <= 1_000_000) & (S.chromosome.astype(str) != "X"); old = pd.read_parquet(REPO / "results/v136_real_errors/loci.parquet"); S["gene_in_A44"] = S.gene.isin(set(old.gene)); S["gene_in_UKB"] = S.gene.isin(set(old.gene[old.source == "UKB_PPP_EUR"]))
    for s, d in S.groupby("study"):
        C[s] = {"sets": len(d), "genes": int(d.gene.nunique()), "assays without a single protein-coding gene": int(B[(B.study == s) & ~B.gene_ok].assay.nunique()), "cis_autosomes": int(d.cis.sum()), "genes_cis": int(d.gene[d.cis].nunique()), "lead variant in the OT table_pct": round(100 * float(d.lead.notna()[d.cis].mean()), 1), "probability on known variants, mean": round(float((d.pip_known / d.pip_sum)[d.cis].mean()), 3), "sum of PIP, median": round(float(d.pip_sum[d.cis].median()), 3), "variants, median": float(d.n[d.cis].median()), "genes new against UKB-PPP": int(d.gene[d.cis & ~d.gene_in_UKB].nunique()), "genes new against Amendment 44": int(d.gene[d.cis & ~d.gene_in_A44].nunique())}
        print(s, json.dumps(C[s]), flush=True)
    S = S[S.cis].reset_index(drop=True); S.to_parquet(OUT / "signals.parquet", index=False); X = X[X["set"].isin(set(S["set"]))]; A = X.copy(); A["variantId"] = [v if isinstance(v, str) else f"{c}_{p}_{a or r}_{b or 'x'}" for v, c, p, a, b, r in zip(A.variantId, A.chrom, A.pos, A.a, A.b, A.rs)]; A.groupby(["set", "variantId"], as_index=False).pip.max().to_parquet(OUT / "var_all.parquet", index=False)  # every variant, for methods that match by position
    X = X[X.known]; X[["set", "variantId", "pip"]].groupby(["set", "variantId"], as_index=False).pip.max().to_parquet(OUT / "var.parquet", index=False); json.dump(C, open(OUT / "counts_signals.json", "w"), indent=1)


if __name__ == "__main__":
    main()
