"""v149_00 — Amendment 57: inputs of the eQTL Mendelian-randomisation protocol (SMR/HEIDI) at cis-pQTL signals whose gene is known. Nothing is compared with a truth gene.
Reuses the signal and truth tables of v136 (Sun 2018, SomaScan, INTERVAL 3,301) and v138 (EPIC-Norfolk, Olink Explore, 1,180); they are not rebuilt.
Protein summary statistics in the cis windows: Sun 2018 from the eQTL Catalogue (QTD000584, +-1 Mb of the aptamer gene, hg38, rsIDs); EPIC from the authors' Zenodo file
(+-500 kb of the protein-coding gene, GRCh37, mapped to rsIDs of the 1000 Genomes EUR reference by position and alleles). UKB-PPP, ARIC and MESA have no open summary statistics (analysis notes, Amendment 57).
Writes data_cache/v149_mr_protocol/ma/<study>/<assay>.ma (SMR/GCTA-COJO format: SNP A1 A2 freq b se p n), results/v149_mr_protocol/{assays,signals,cand}.parquet, counts_inputs.json.
Olink assays that stand for several genes are left out (as Note 46a). An rsID repeated within an assay (multi-allelic) is dropped in all its copies.
Index signal of an assay = strongest lead (-log10 p); ties go to the smallest studyLocusId. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v149_mr_protocol/ (F74); amendments named in its code: Amendment 57, Amendment 44, Amendment 46.
  Inputs from earlier results (paths written in this file or its imports): v136_real_errors, v138_replication.
  Raw inputs named in this file or its imports: Data/smr_mr_protocol/sun2018_eqtl_catalogue/QTD000584.all.tsv.gz, Data/pqtl_epic_norfolk_zenodo_7576293,
  Data/reference/1000G_Phase3_plinkfiles.tgz (extracted to data_cache/v149_mr_protocol/ld by run_build.sh).
  Run: code/4_consequences/v149_mr_protocol/run_build.sh (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v149_mr_protocol"; CACHE = REPO / "data_cache/v149_mr_protocol"; D = REPO / "Data"
LD = CACHE / "ld/1000G_EUR_Phase3_plink"; MA = CACHE / "ma"; SUN = D / "smr_mr_protocol/sun2018_eqtl_catalogue/QTD000584.all.tsv.gz"


def bim(ch):
    b = pd.read_csv(LD / f"1000G.EUR.QC.{ch}.bim", sep="\t", header=None, names=["chr", "snp", "cm", "pos", "a1", "a2"], dtype={"chr": str, "snp": str, "a1": str, "a2": str})
    return b[b.snp.str.startswith("rs")]


def signals():
    """One row per cis-pQTL signal of Sun 2018 (v136) and EPIC (v138); truth = encoding gene; lead p for the index signal; block over both studies."""
    a = pd.read_parquet(REPO / "results/v136_real_errors/loci.parquet").query("source == 'Sun_2018'")
    a = pd.DataFrame({"studyLocusId": a.studyLocusId, "study": "Sun_2018", "assay": a.assay, "gene": a.gene, "chromosome": a.chromosome.astype(str), "position": a.position.astype(int), "lead_mlog10p": -(np.log10(a.pValueMantissa.astype(float)) + a.pValueExponent), "cod_true": a.cod_true, "rank_true": a.rank_true, "seen_F57": a.seen})
    b = pd.read_parquet(REPO / "results/v138_replication/loci.parquet").query("study == 'EPIC'")
    t = pd.read_csv(glob.glob(str(D / "pqtl_epic_norfolk_zenodo_7576293/*targets*"))[0], sep="\t", dtype=str); n = t.groupby("OlinkID").ensembl_gene_id.nunique(); multi = set(t.pheno[t.OlinkID.isin(set(n.index[n > 1]))])
    e = pd.read_csv(glob.glob(str(D / "pqtl_epic_norfolk_zenodo_7576293/*20230125.txt.gz"))[0], sep="\t", usecols=["pheno", "Pvalue", "cs"], dtype={"pheno": str, "cs": str}).dropna(subset=["cs"])
    e["k"] = e.pheno + "|" + e.cs.astype(float).astype(int).astype(str); lp = e.groupby("k").Pvalue.min()
    b = pd.DataFrame({"studyLocusId": b.studyLocusId, "study": "EPIC", "assay": b.assay, "gene": b.gene, "chromosome": b.chromosome.astype(str), "position": b.position.astype(int), "lead_mlog10p": -np.log10(b.studyLocusId.str.split("|", n=1).str[1].map(lp).astype(float)), "cod_true": b.cod_true, "rank_true": b.rank_true, "seen_F57": False, "multi": b.assay.isin(multi)})
    S = pd.concat([a.assign(multi=False), b], ignore_index=True); c = {"signals_sun": int((S.study == "Sun_2018").sum()), "signals_epic": int((S.study == "EPIC").sum()), "epic_signals_several_gene_assays_left_out": int(S.multi.sum())}
    S = S[~S.multi].drop(columns="multi").reset_index(drop=True)
    p = S.sort_values(["chromosome", "position"]); blk = ((p.chromosome != p.chromosome.shift()) | (p.position - p.position.shift() > 1_000_000)).cumsum(); S["block0"] = blk.reindex(S.index)
    par = {}  # union of blocks that share an encoding gene: each gene sits in one resampling cluster

    def f(x):
        while par.get(x, x) != x:
            x = par[x]
        return x
    for _, g in S.groupby("gene").block0:
        u = sorted({f(x) for x in g})
        for x in u[1:]:
            par[x] = u[0]
    S["cluster"] = S.block0.map(f); c["clusters"] = int(S.cluster.nunique()); return S, c


def cand(S):
    """Candidates of every signal from the v136 / v138 tables (protein-coding, TSS within 500 kb of the lead); rank 0 = nearest gene body."""
    k = pd.concat([pd.read_parquet(REPO / "results/v136_real_errors/cand.parquet"), pd.read_parquet(REPO / "results/v138_replication/cand.parquet")], ignore_index=True)
    k = k[k.studyLocusId.isin(set(S.studyLocusId))].merge(S[["studyLocusId", "study", "assay"]], on="studyLocusId"); return k[["studyLocusId", "study", "assay", "gene", "dbody", "dtss", "rank", "pip_alter", "truth", "para"]]


def ma_sun(assays):
    keep = set(assays); o = []
    for ch in pd.read_csv(SUN, sep="\t", usecols=["molecular_trait_id", "chromosome", "ref", "alt", "pvalue", "beta", "se", "ac", "an", "rsid"], dtype={"molecular_trait_id": str, "chromosome": str, "rsid": str, "ref": str, "alt": str}, chunksize=2_000_000):
        ch = ch[ch.molecular_trait_id.isin(keep) & ch.rsid.notna() & ch.rsid.str.startswith("rs")]
        if len(ch):
            o.append(pd.DataFrame({"assay": ch.molecular_trait_id, "SNP": ch.rsid, "A1": ch.alt, "A2": ch.ref, "freq": ch.ac / ch.an, "b": ch.beta, "se": ch.se, "p": ch.pvalue, "n": (ch.an / 2).round().astype(int)}))
    return pd.concat(o, ignore_index=True)


def ma_epic(assays, chroms):
    e = pd.read_csv(glob.glob(str(D / "pqtl_epic_norfolk_zenodo_7576293/*20230125.txt.gz"))[0], sep="\t", usecols=["pheno", "chr", "pos", "rsid", "Allele1", "Allele2", "Freq1", "Effect", "StdErr", "Pvalue", "TotalSampleSize"], dtype={"pheno": str, "chr": str, "rsid": str})
    e = e[e.pheno.isin(set(assays))].copy(); e["A1"] = e.Allele1.str.upper(); e["A2"] = e.Allele2.str.upper(); o = []
    for c in sorted(set(e.chr) & set(chroms)):
        r = bim(c)[["pos", "snp", "a1", "a2"]]; x = e[e.chr == c].merge(r, on="pos", how="left")
        ok = ((x.A1 == x.a1) & (x.A2 == x.a2)) | ((x.A1 == x.a2) & (x.A2 == x.a1)); x = x[ok]; o.append(pd.DataFrame({"assay": x.pheno, "SNP": x.snp, "A1": x.A1, "A2": x.A2, "freq": x.Freq1, "b": x.Effect, "se": x.StdErr, "p": x.Pvalue, "n": x.TotalSampleSize.astype(int)}))
    return pd.concat(o, ignore_index=True), int(len(e))


def main():
    OUT.mkdir(parents=True, exist_ok=True); S, C = signals(); K = cand(S)
    A = S.sort_values(["assay", "lead_mlog10p", "studyLocusId"], ascending=[True, False, True]).drop_duplicates(["study", "assay"])[["study", "assay", "gene", "chromosome", "studyLocusId", "position", "cluster"]].rename(columns={"studyLocusId": "index_signal", "position": "index_position"})
    near = K[K["rank"] == 0].set_index("studyLocusId").gene; A["nearest_index"] = A.index_signal.map(near); A = A.reset_index(drop=True)
    C.update({"assays_sun": int((A.study == "Sun_2018").sum()), "assays_epic": int((A.study == "EPIC").sum()), "genes": int(A.gene.nunique()), "genes_in_both_studies": int(A.groupby("gene").study.nunique().gt(1).sum())})
    for st, M in (("Sun_2018", ma_sun(A.assay[A.study == "Sun_2018"])), ("EPIC", None)):
        if M is None:
            M, C["epic_rows_read"] = ma_epic(A.assay[A.study == "EPIC"], set(A.chromosome))
        k0 = len(M); M = M.drop_duplicates(["assay", "SNP"], keep=False); C[f"ma_rows_dropped_repeated_rsid_{st}"] = k0 - len(M); (MA / st).mkdir(parents=True, exist_ok=True); n = M.groupby("assay").size()
        for a, g in M.groupby("assay"):
            g.drop(columns="assay").to_csv(MA / st / f"{a}.ma", sep=" ", index=False, float_format="%.6g")
        A.loc[A.study == st, "ma_snps"] = A.assay[A.study == st].map(n).fillna(0).astype(int).to_numpy(); C[f"ma_rows_{st}"] = int(len(M)); C[f"assays_without_ma_{st}"] = int((A[A.study == st].ma_snps == 0).sum())
    S.to_parquet(OUT / "signals.parquet", index=False); K.to_parquet(OUT / "cand.parquet", index=False); A.to_parquet(OUT / "assays.parquet", index=False)
    json.dump(C, open(OUT / "counts_inputs.json", "w"), indent=1); print(json.dumps(C, indent=1))


if __name__ == "__main__":
    main()
