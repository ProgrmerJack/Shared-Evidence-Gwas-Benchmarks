"""v153_03 — SMR 1.4.3 at disease and trait GWAS loci (v129 label panel), eQTLGen as exposure, the GWAS of the locus as outcome. Nothing is compared with a label here.
Modes: probes   = the eQTLGen probes with a cis SNP at P < 5e-8 that is in the LD reference (the set v149 counted for m = 15,693); written as a list, used by the label-free counts.
       eqtlgen  = one SMR run per (study, chromosome) of the loci to run (loci.parquet, run == True): outcome = the study's .ma file of that chromosome (v153_02), probes = the candidate
                  genes of those loci that have an eQTLGen probe. Same settings as v149 (documented defaults: --peqtl-smr 5e-8 --peqtl-heidi 1.57e-3 --heidi-min-m 3 --heidi-max-m 20
                  --ld-lower-limit 0.05 --ld-upper-limit 0.9 --cis-wind 2000 --diff-freq 0.2 --diff-freq-prop 0.05); LD from 1000 Genomes phase 3 EUR.
       gtex     = GTEx v8 lite BESD (49 tissues), --heidi-off, only the genes nominated by the primary rule (P_SMR < 0.05/m, P_HEIDI >= 0.01, candidate) at some locus of the run.
The exposure and LD files are the unpacked copies of v149 (data_cache/v149_mr_protocol; run_build.sh of v149 'unpack' makes them), read only. One output per run is kept in
data_cache/v153_disease_mr/smr_out, so an interrupted step resumes. Writes results/v153_disease_mr/{smr_eqtlgen,smr_gtex}.parquet, smr_runs_<mode>.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v153_disease_mr/.
  Inputs: results/v153_disease_mr/{loci,runs}.parquet (v153_02_ma), data_cache/v153_disease_mr/ma; data_cache/v149_mr_protocol/{eqtlgen,gtex,ld,smr_bin} (from Data/smr_mr_protocol, Data/reference).
  Run: code/4_consequences/v153_disease_mr/run_build.sh (memory cap 5 GB, swap 1 GB; eqtlgen and gtex as detached user services).
End of reproduction notes.
"""
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v153_disease_mr"; CACHE = REPO / "data_cache/v153_disease_mr"; V149 = REPO / "data_cache/v149_mr_protocol"
SMR = V149 / "smr_bin/smr-1.4.3-linux-x86_64/smr"; LD = V149 / "ld/1000G_EUR_Phase3_plink"; EQTLGEN = V149 / "eqtlgen/cis-eQTLs-full_eQTLGen_AF_incl_nr_formatted_20191212.new.txt_besd-dense"
GTEX = V149 / "gtex/GTEx_V8_cis_eqtl_summary_lite/eQTL_besd_lite"; WORKERS = {"eqtlgen": 2, "gtex": 2}  # eQTLGen runs read the full 8.9M-SNP index (2.2 GB each, FAILURES 2026-12-18)
M_FILE = REPO / "results/v149_mr_protocol/smr_genomewide_m.json"


def run(ma, besd, chrom, probes, heidi, keep):
    """One SMR run; its .smr (or a .fail note with SMR's last lines) is kept, so a rerun skips it."""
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
        return None, kf.read_text()
    return pd.read_csv(ks, sep="\t", dtype={"probeID": str, "Gene": str, "topSNP": str}), ""


def probes():
    """Probes with a cis SNP at P < 5e-8 in eQTLGen (SMR --query) and that SNP in the LD reference; v149's genome-wide m is the size of this set."""
    with tempfile.TemporaryDirectory(dir=CACHE / "tmp") as d:
        o = Path(d) / "q"; r = subprocess.run([str(SMR), "--beqtl-summary", str(EQTLGEN), "--query", "5e-8", "--out", str(o)], capture_output=True, text=True)
        if r.returncode:
            sys.exit(r.stdout[-2000:] + r.stderr[-2000:])
        ref = set()
        for c in range(1, 23):
            ref |= set(pd.read_csv(LD / f"1000G.EUR.QC.{c}.bim", sep="\t", header=None, usecols=[1])[1])
        keep = set()
        for ch in pd.read_csv(str(o) + ".txt", sep="\t", usecols=["SNP", "Probe"], chunksize=2_000_000):
            keep |= set(ch.Probe[ch.SNP.isin(ref)])
    (CACHE / "eqtlgen_probes_p5e8_in_ld.txt").write_text("\n".join(sorted(keep)) + "\n"); m = json.load(open(M_FILE))["of_which_with_such_a_snp_in_ld_reference"]
    c = {"probes": len(keep), "v149_m": m, "equal": len(keep) == m}; json.dump(c, open(OUT / "smr_probes.json", "w"), indent=1); print(json.dumps(c, indent=1))
    if len(keep) != m:
        sys.exit("probe count differs from v149's m")


def eqtlgen():
    R = pd.read_parquet(OUT / "runs.parquet"); jobs = []; t0 = time.time()
    with ThreadPoolExecutor(WORKERS["eqtlgen"]) as ex:
        for r in R.itertuples(index=False):
            jobs.append(((r.studyId, r.chromosome), ex.submit(run, CACHE / "ma" / r.studyId / f"{r.chromosome}.ma", EQTLGEN, r.chromosome, list(r.probes), True, CACHE / "smr_out/eqtlgen" / r.studyId / r.chromosome)))
        res = [(t, j.result()) for t, j in jobs]
    o = [x.assign(studyId=t[0], chromosome=t[1]) for t, (x, _) in res if x is not None]; fail = {f"{t[0]}|{t[1]}": m for t, (x, m) in res if x is None}
    T = pd.concat([x for x in o if len(x)], ignore_index=True); T.to_parquet(OUT / "smr_eqtlgen.parquet", index=False)
    from collections import Counter
    c = {"runs": len(R), "runs_with_output": len(o), "runs_without_output": len(fail), "without_output_by_last_message": dict(Counter(m.split("|")[-1].strip() for m in fail.values()).most_common()),
         "rows": len(T), "runtime_s": round(time.time() - t0)}
    json.dump(c, open(OUT / "smr_runs_eqtlgen.json", "w"), indent=1); print(json.dumps(c, indent=1))


def gtex():
    T = pd.read_parquet(OUT / "smr_eqtlgen.parquet"); L = pd.read_parquet(OUT / "loci.parquet"); m = json.load(open(M_FILE))["of_which_with_such_a_snp_in_ld_reference"]
    T["probe"] = T.probeID.str.split(".").str[0]; cs = {(s, g) for s, cand in zip(L.studyId, L.cand) for g in cand}
    q = T[(T.p_SMR < 0.05 / m) & (T.p_HEIDI >= 0.01) & np.array([(s, g) in cs for s, g in zip(T.studyId, T.probe)], bool)]
    tissues = sorted({p.name.split(".lite.")[0] for p in GTEX.glob("*.lite.epi")}); jobs = []; t0 = time.time()
    with ThreadPoolExecutor(WORKERS["gtex"]) as ex:
        for (st, ch), g in q.groupby(["studyId", "chromosome"]):
            genes = sorted(set(g.probe))
            for ts in tissues:
                jobs.append(((st, ch, ts), ex.submit(run, CACHE / "ma" / st / f"{ch}.ma", GTEX / f"{ts}.lite", ch, genes, False, CACHE / "smr_out/gtex" / st / ch / ts)))
        res = [(t, j.result()) for t, j in jobs]
    o = [x.assign(studyId=t[0], chromosome=t[1], tissue=t[2]) for t, (x, _) in res if x is not None]; fail = [m for t, (x, m) in res if x is None]
    G = pd.concat(o, ignore_index=True) if o else pd.DataFrame(); G.to_parquet(OUT / "smr_gtex.parquet", index=False)
    from collections import Counter
    c = {"runs": len(jobs), "with_output": len(o), "without_output": len(fail), "without_output_by_last_message": dict(Counter(m.split("|")[-1].strip() for m in fail).most_common()), "rows": len(G), "tissues": len(tissues), "runtime_s": round(time.time() - t0)}
    json.dump(c, open(OUT / "smr_runs_gtex.json", "w"), indent=1); print(json.dumps(c, indent=1))


if __name__ == "__main__":
    (CACHE / "tmp").mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True); {"probes": probes, "eqtlgen": eqtlgen, "gtex": gtex}[sys.argv[1]]()
