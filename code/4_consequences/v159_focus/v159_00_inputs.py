"""v159_00 — inputs of FOCUS (Mancuso et al. 2019, Nat Genet 51:675; pyfocus 0.803, github.com/mancusolab/ma-focus commit f3a38fd) at the
cis-pQTL assays of v149. Nothing here is compared with a truth gene and no FOCUS output is read.

Choices fixed before any FOCUS output was seen:
  Outcome ("GWAS") = the assay's cis summary statistics already built by v149 (data_cache/v149_mr_protocol/ma/<study>/<assay>.ma: SNP A1 A2 freq b se p n;
    Sun 2018 from the eQTL Catalogue, EPIC-Norfolk from the authors' file). CHR and BP (GRCh37) come from the 1000 Genomes EUR reference (LDSC files, the
    LD reference the FOCUS wiki recommends) by rsID. Z = b / se. The filters of `focus munge` are applied here (MAF > 0.01, single-base non-strand-ambiguous
    alleles, finite se > 0, one row per rsID, N >= 90th percentile of N / 1.5), but Z is not rebuilt from P as `focus munge` does: munge drops P = 0 and caps
    |Z| near 37.5 (P floor 1e-308), and 3,194 Sun 2018 and 410 EPIC rows have P = 0 or P < 1e-300 (strong cis-pQTLs).
  Region = the LDetect EUR block (GRCh37, the file FOCUS ships as --locations 37:EUR) that contains the assay's strongest SNP (largest |Z| after filtering),
    cut to the span of the assay's outcome SNPs (outcome data cover +-1 Mb or +-500 kb of the gene; outside that span FOCUS has no outcome data).
  Prior = FOCUS's default rule (--prior-prob gencode38: 1 / number of GENCODE v38 genes overlapping the region). The packaged map is GRCh38, so the region's
    ends are lifted to GRCh38 (UCSC hg19ToHg38 chain on disk) and the count is made there; the value is passed to FOCUS as a number.
Writes data_cache/v159_focus/gwas/<study>/<assay>.tsv.gz and region/<study>/<assay>.bed, results/v159_focus/regions.parquet and inputs.json.
Runs in tools/focus_env (Python 3.8; pyliftover). Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v159_focus/.
  Inputs from earlier results: v149_mr_protocol (assays.parquet; the .ma files in data_cache/v149_mr_protocol/ma from v149_00, the LD reference unpacked there by
  code/4_consequences/v149_mr_protocol/run_build.sh unpack). Raw inputs: Data/ucsc_chain_hg19_hg38/hg19ToHg38.over.chain.gz; FOCUS's packaged files.
  Run: code/4_consequences/v159_focus/run_build.sh inputs (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pkg_resources
from pyliftover import LiftOver

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v159_focus"; CACHE = REPO / "data_cache/v159_focus"
MA = REPO / "data_cache/v149_mr_protocol/ma"; LD = REPO / "data_cache/v149_mr_protocol/ld/1000G_EUR_Phase3_plink"
CHAIN = REPO / "Data/ucsc_chain_hg19_hg38/hg19ToHg38.over.chain.gz"
BLOCKS = Path(pkg_resources.resource_filename("pyfocus", "data/ld_blocks/grch37.eur.loci.bed"))
GENCODE38 = Path(pkg_resources.resource_filename("pyfocus", "data/gencode/gencode_map_v38.tsv"))
OK = {("A", "C"), ("A", "G"), ("C", "A"), ("C", "T"), ("G", "A"), ("G", "T"), ("T", "C"), ("T", "G")}  # single-base, not strand-ambiguous (as pyfocus.check_valid_snp)


def bim(ch):
    b = pd.read_csv(LD / f"1000G.EUR.QC.{ch}.bim", sep="\t", header=None, names=["CHR", "SNP", "cm", "BP", "r1", "r2"], usecols=["CHR", "SNP", "BP"], dtype={"CHR": str, "SNP": str})
    return b.drop_duplicates("SNP", keep=False)


def munge(m):
    """The filters of `focus munge` (LDSC munge_sumstats) with Z = b / se."""
    n0 = len(m); m = m.copy(); m["A1"] = m.A1.str.upper(); m["A2"] = m.A2.str.upper()
    maf = np.minimum(m.freq, 1 - m.freq); keep = (maf > 0.01) & np.isfinite(m.b) & np.isfinite(m.se) & (m.se > 0)
    keep &= np.array([(a, b) in OK for a, b in zip(m.A1, m.A2)]); m = m[keep].drop_duplicates("SNP", keep="first")
    m = m[m.n >= m.n.quantile(0.9) / 1.5]; m["Z"] = m.b / m.se
    return m, n0 - len(m)


def lift(lo, ch, pos, step):
    """GRCh37 -> GRCh38 position; if the base does not lift, move inward by 1 kb up to 200 times."""
    for k in range(200):
        r = lo.convert_coordinate(f"chr{ch}", int(pos + k * step))
        if r and r[0][0] == f"chr{ch}":
            return int(r[0][1])
    return None


def main():
    (CACHE / "gwas").mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
    A = pd.read_parquet(REPO / "results/v149_mr_protocol/assays.parquet"); A = A[A.ma_snps > 0].reset_index(drop=True)
    B = pd.read_csv(BLOCKS, sep=r"\s+", dtype={"chrom": str}); G = pd.read_csv(GENCODE38, sep="\t", dtype={"chrom": str}); lo = LiftOver(str(CHAIN))
    rows = []; C = {"assays": len(A)}
    for ch, Ac in A.groupby("chromosome", sort=False):
        b = bim(ch); Bc = B[B.chrom == ch]; Gc = G[G.chrom == ch]
        for r in Ac.itertuples(index=False):
            m = pd.read_csv(MA / r.study / f"{r.assay}.ma", sep=" ", dtype={"SNP": str, "A1": str, "A2": str})
            m, dropped = munge(m); m = m.merge(b, on="SNP", how="inner"); o = {"study": r.study, "assay": r.assay, "chromosome": ch, "snps_ma": int(r.ma_snps), "snps_filtered_out": int(dropped), "snps_written": len(m)}
            if len(m) == 0:
                rows.append(o); continue
            top = m.loc[m.Z.abs().idxmax()]; blk = Bc[(Bc.start <= top.BP) & (Bc.stop > top.BP)]
            lo_, hi_ = int(m.BP.min()), int(m.BP.max())
            if len(blk):
                s, e = max(int(blk.start.iloc[0]), lo_), min(int(blk.stop.iloc[0]), hi_)
            else:  # strongest SNP outside every block (block gaps): the data span
                s, e = lo_, hi_
            s38, e38 = lift(lo, ch, s, 1000), lift(lo, ch, e, -1000)
            n = int(Gc[(np.minimum(Gc.stop, e38) - np.maximum(Gc.start, s38)) > 0].gene_name.nunique()) if s38 is not None and e38 is not None and e38 > s38 else 0
            o.update({"top_snp": top.SNP, "top_bp": int(top.BP), "top_abs_z": float(abs(top.Z)), "block_found": bool(len(blk)), "block_start": int(blk.start.iloc[0]) if len(blk) else None, "block_stop": int(blk.stop.iloc[0]) if len(blk) else None,
                      "start": s, "stop": e, "snps_in_region": int(((m.BP >= s) & (m.BP <= e)).sum()), "start38": s38, "stop38": e38, "genes_gencode38": n, "prior": 1 / n if n else 0.001})  # FOCUS uses 0.001 when no gene overlaps
            (CACHE / "gwas" / r.study).mkdir(parents=True, exist_ok=True); (CACHE / "region" / r.study).mkdir(parents=True, exist_ok=True)
            m[["CHR", "SNP", "BP", "A1", "A2", "Z", "n"]].rename(columns={"n": "N"}).to_csv(CACHE / "gwas" / r.study / f"{r.assay}.tsv.gz", sep="\t", index=False, float_format="%.6g")
            (CACHE / "region" / r.study / f"{r.assay}.bed").write_text(f"chrom start stop\n{ch} {s} {e}\n")
            rows.append(o)
    R = pd.DataFrame(rows); R.to_parquet(OUT / "regions.parquet", index=False)
    C.update({"assays_with_outcome_snps_in_reference": int((R.snps_written > 0).sum()), "strongest_snp_in_no_block": int((~R.block_found.fillna(True)).sum()), "region_kb_median": float(((R.stop - R.start) / 1e3).median()),
              "snps_in_region_median": float(R.snps_in_region.median()), "genes_gencode38_median": float(R.genes_gencode38.median()), "lift_failed": int(R.start38.isna().sum() + R.stop38.isna().sum())})
    json.dump(C, open(OUT / "inputs.json", "w"), indent=1); print(json.dumps(C, indent=1))


if __name__ == "__main__":
    sys.exit(main())
