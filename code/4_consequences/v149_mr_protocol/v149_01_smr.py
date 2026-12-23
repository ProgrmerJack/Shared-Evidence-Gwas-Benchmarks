"""v149_01 — Amendment 57: runs SMR 1.4.3 (Zhu 2016; HEIDI as in the SMR documentation) with each protein assay of v149_00 as the outcome. Nothing is compared with a truth gene.
Modes: eqtlgen  = exposure eQTLGen cis-eQTL (BESD of the eQTLGen site, 2019-12-12), every eQTLGen probe on the assay's chromosome offered; SMR keeps the probes whose top cis-eQTL
                  (P < 5e-8) is in the outcome data and the LD reference. Defaults of the documentation: --peqtl-smr 5e-8 --peqtl-heidi 1.57e-3 --heidi-min-m 3 --heidi-max-m 20
                  --ld-lower-limit 0.05 --ld-upper-limit 0.9 --cis-wind 2000 --diff-freq 0.2 --diff-freq-prop 0.05; LD from 1000 Genomes phase 3 EUR (489 people).
       gtex     = exposure GTEx v8 lite BESD (49 tissues, SNPs with P < 1e-5; SMR site), --heidi-off, only the genes that a registered rule nominates (the loose rule excepted: no replication for it).
       genomewide = the number of eQTLGen probes a genome-wide run would test (top cis-eQTL P < 5e-8 and in the LD reference): the Bonferroni denominator.
Writes results/v149_mr_protocol/smr_eqtlgen.parquet, smr_gtex.parquet, smr_runs_<mode>.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v149_mr_protocol/ (F74); amendments named in its code: Amendment 57.
  Inputs from earlier results: v149_00 outputs. Raw inputs: Data/smr_mr_protocol (eQTLGen BESD, GTEx v8 lite BESD, SMR 1.4.3 binary; unpacked to data_cache/v149_mr_protocol by run_build.sh).
  Run: code/4_consequences/v149_mr_protocol/run_build.sh (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v149_mr_protocol"; CACHE = REPO / "data_cache/v149_mr_protocol"
SMR = CACHE / "smr_bin/smr-1.4.3-linux-x86_64/smr"; LD = CACHE / "ld/1000G_EUR_Phase3_plink"; EQTLGEN = CACHE / "eqtlgen/cis-eQTLs-full_eQTLGen_AF_incl_nr_formatted_20191212.new.txt_besd-dense"
GTEX = CACHE / "gtex/GTEx_V8_cis_eqtl_summary_lite/eQTL_besd_lite"; WORKERS = {"eqtlgen": 2, "gtex": 10}  # eQTLGen runs read the full 8.9M-SNP index (peak 2.2 GB each, measured); GTEx lite runs are small


def run(ma, besd, chrom, probes, heidi, tag, keep):
    """One SMR run; its .smr (or a .fail note) is kept under data_cache/v149_mr_protocol/smr_out, so an interrupted step resumes where it stopped."""
    keep.parent.mkdir(parents=True, exist_ok=True); ks, kf = Path(str(keep) + ".smr"), Path(str(keep) + ".fail")
    if not ks.exists() and not kf.exists():
        with tempfile.TemporaryDirectory(dir=CACHE / "tmp") as d:
            pf = Path(d) / "probes.txt"; pf.write_text("\n".join(probes) + "\n"); out = Path(d) / "o"
            cmd = [str(SMR), "--bfile", str(LD / f"1000G.EUR.QC.{chrom}"), "--gwas-summary", str(ma), "--beqtl-summary", str(besd), "--extract-probe", str(pf), "--out", str(out), "--thread-num", "1"] + ([] if heidi else ["--heidi-off"])
            r = subprocess.run(cmd, capture_output=True, text=True); f = Path(str(out) + ".smr")
            if r.returncode != 0 or not f.exists():
                kf.write_text(" | ".join([x for x in (r.stdout + r.stderr).splitlines() if x.strip()][-3:]))
            else:
                tmp = Path(str(ks) + ".part"); tmp.write_bytes(f.read_bytes()); tmp.rename(ks)
    if kf.exists():
        return tag, None, kf.read_text()
    return tag, pd.read_csv(ks, sep="\t", dtype={"probeID": str, "Gene": str, "topSNP": str}), ""


def epi(besd):
    return pd.read_csv(str(besd) + ".epi", sep=r"\s+", header=None, names=["chr", "probe", "cm", "bp", "gene", "strand"], dtype={"chr": str, "probe": str, "gene": str})


def eqtlgen():
    A = pd.read_parquet(OUT / "assays.parquet"); A = A[A.ma_snps > 0]; E = epi(EQTLGEN); byc = E.groupby("chr").probe.apply(list).to_dict(); jobs = []; t0 = time.time()
    with ThreadPoolExecutor(WORKERS["eqtlgen"]) as ex:
        for r in A.itertuples(index=False):
            jobs.append(ex.submit(run, CACHE / "ma" / r.study / f"{r.assay}.ma", EQTLGEN, r.chromosome, byc[r.chromosome], True, (r.study, r.assay), CACHE / "smr_out/eqtlgen" / r.study / r.assay))
        res = [j.result() for j in jobs]
    o = [x.assign(study=t[0], assay=t[1]) for t, x, _ in res if x is not None]; fail = {f"{t[0]}|{t[1]}": m for t, x, m in res if x is None}
    T = pd.concat(o, ignore_index=True); T.to_parquet(OUT / "smr_eqtlgen.parquet", index=False)
    c = {"assays_run": len(A), "assays_with_output": len(o), "assays_failed_or_no_probe": len(fail), "messages_failed": dict(list(fail.items())[:2000]), "rows": len(T), "runtime_s": round(time.time() - t0)}
    json.dump(c, open(OUT / "smr_runs_eqtlgen.json", "w"), indent=1); print(json.dumps({k: v for k, v in c.items() if k != "messages_failed"}, indent=1))


def gtex():
    T = pd.read_parquet(OUT / "smr_eqtlgen.parquet"); A = pd.read_parquet(OUT / "assays.parquet").set_index(["study", "assay"]); m = json.load(open(OUT / "smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]
    n = T.groupby(["study", "assay"]).probeID.transform("size"); q = T[((T.p_SMR < 0.05 / m) | (T.p_SMR < 0.05 / n)) & (T.p_HEIDI.isna() | (T.p_HEIDI >= 0.01))]  # every gene nominated by a registered rule except the loose one
    tissues = sorted({p.name.split(".lite.")[0] for p in GTEX.glob("*.lite.epi")}); jobs = []; t0 = time.time()
    with ThreadPoolExecutor(WORKERS["gtex"]) as ex:
        for (st, a), g in q.groupby(["study", "assay"]):
            genes = sorted({p.split(".")[0] for p in g.probeID}); ch = A.loc[(st, a), "chromosome"]
            for ts in tissues:
                jobs.append(ex.submit(run, CACHE / "ma" / st / f"{a}.ma", GTEX / f"{ts}.lite", ch, genes, False, (st, a, ts), CACHE / "smr_out/gtex" / st / a / ts))
        res = [j.result() for j in jobs]
    o = [x.assign(study=t[0], assay=t[1], tissue=t[2]) for t, x, _ in res if x is not None]; fail = [m for t, x, m in res if x is None]
    G = pd.concat(o, ignore_index=True) if o else pd.DataFrame(); G.to_parquet(OUT / "smr_gtex.parquet", index=False)
    c = {"assay_tissue_runs": len(jobs), "with_output": len(o), "without_output": len(fail), "messages_without_output_examples": sorted(set(fail))[:20], "rows": len(G), "tissues": len(tissues), "runtime_s": round(time.time() - t0)}
    json.dump(c, open(OUT / "smr_runs_gtex.json", "w"), indent=1); print(json.dumps(c, indent=1))


def genomewide():
    """Probes with a cis SNP at P < 5e-8 (SMR --query on the eQTLGen BESD), restricted to SNPs of the LD reference: the m of P < 0.05 / m in a genome-wide run."""
    with tempfile.TemporaryDirectory(dir=CACHE / "tmp") as d:
        o = Path(d) / "q"; r = subprocess.run([str(SMR), "--beqtl-summary", str(EQTLGEN), "--query", "5e-8", "--out", str(o)], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stdout[-2000:] + r.stderr[-2000:])
        ref = set()
        for c in range(1, 23):
            ref |= set(pd.read_csv(LD / f"1000G.EUR.QC.{c}.bim", sep="\t", header=None, usecols=[1])[1])
        n_all = n_ref = 0; probes_all = set(); probes_ref = set()
        for ch in pd.read_csv(str(o) + ".txt", sep="\t", usecols=["SNP", "Probe"], chunksize=2_000_000):
            probes_all |= set(ch.Probe); probes_ref |= set(ch.Probe[ch.SNP.isin(ref)])
    c = {"probes_with_cis_snp_p_below_5e-8": len(probes_all), "of_which_with_such_a_snp_in_ld_reference": len(probes_ref), "bonferroni_threshold": 0.05 / len(probes_ref)}
    json.dump(c, open(OUT / "smr_genomewide_m.json", "w"), indent=1); print(json.dumps(c, indent=1))


if __name__ == "__main__":
    (CACHE / "tmp").mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True); {"eqtlgen": eqtlgen, "gtex": gtex, "genomewide": genomewide}[sys.argv[1]]()
