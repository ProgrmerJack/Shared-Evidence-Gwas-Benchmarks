"""v106_04 — P1 per-trait MAGMA + PoPS (Amendments 9-10). For each selected EFO (results/v106/p1_selection.tsv):
stream the GWAS Catalog harmonised file (sha256 of the compressed bytes recorded), keep SNPs whose rsID is in the 1000G
EUR reference, write SNP/P/N to a temporary file, run MAGMA v1.10 (SNP-wise mean, 0 kb window, PoPS gene_annot_jun10
gene bodies), delete the temporary file after MAGMA's genes.out is verified, run PoPS (commit 76eb86cb, defaults, Weeks
control features), gzip the .genes.raw. Disk is checked before each trait (stop if < 12 GB would remain).
Usage: v106_04_pops_run.py <n_parallel> <blas_threads> <efo> [<efo> ...]   (or 'validation' / 'rank:A-B')
Outputs: results/v106/pops/<EFO>/ {magma.genes.out, magma.genes.raw.gz, magma.log, pops.preds, pops.coefs, pops.marginals,
run.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v106/ (F22, F24); amendments named in its code: Amendment 10, Amendment 13, Amendment 9, Amendment 11.
  Raw inputs named in this file or its imports: Data/pops_zenodo_19986368.
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v106_04_pops_run.py 1 8 EFO_0004612  (logged runtime 49 min, logs/v100/v106_04_test_EFO_0004612.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v106_04_pops_run.py
End of reproduction notes.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v106/pops"
REF = REPO / "Data/pops_zenodo_19986368"
MAGMA = REPO / "tools/magma_v1.10/extracted/magma"
POPS = REPO / "tools/pops/pops.py"
ANNOT_SRC = REPO / "tools/pops/example/data/utils/gene_annot_jun10.txt"
TMP = REPO / "results/v106/tmp_p1"  # temporary MAGMA inputs on /home (tmpfs too small); deleted after MAGMA is verified
FLOOR = 12 * 1024 ** 3
PER_TRAIT_RESERVE = 300 * 1024 ** 2
MIN_SNPS = 1_000_000
P_FLOOR = 1e-300  # MAGMA reads doubles; floor for underflowed p (Amendment 13)


def mem_avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1024 ** 2
    return 0.0


def disk_ok():
    return shutil.disk_usage("/home").free - PER_TRAIT_RESERVE > FLOOR


def ensure_annot():
    d = REPO / "results/v106/magma_annot"
    d.mkdir(parents=True, exist_ok=True)
    loc = d / "gene_annot_jun10.genes.loc"
    if not loc.exists():
        with open(ANNOT_SRC) as fh, open(loc, "w") as out:
            next(fh)
            for line in fh:
                g, name, ch, s, e, tss = line.rstrip("\n").split("\t")
                out.write(f"{g}\t{ch}\t{s}\t{e}\n")
    if not (d / "annot.genes.annot").exists():
        subprocess.run([str(MAGMA), "--annotate", "--snp-loc", str(REF / "1000G.EUR.bim"), "--gene-loc", str(loc), "--out", str(d / "annot")],
                       check=True, stdout=subprocess.DEVNULL)
    return d / "annot.genes.annot"


def bim_rsids():
    s = set()
    with open(REF / "1000G.EUR.bim") as fh:
        for line in fh:
            s.add(line.split("\t", 2)[1])
    return s


def stream_sumstats(url, n_study, rsids, out_path):
    h = hashlib.sha256(); dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf, header, idx, n_in, n_out, nbytes = b"", None, None, 0, 0, 0
    with urllib.request.urlopen(url, timeout=600) as r, open(out_path, "w") as out:
        out.write("SNP\tP\tN\n")
        while True:
            chunk = r.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk); nbytes += len(chunk)
            data = chunk
            while data:  # harmonised files are bgzipped (many gzip members): restart the decompressor at each member end
                buf += dec.decompress(data)
                if dec.eof:
                    data = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                else:
                    data = b""
            lines = buf.split(b"\n"); buf = lines.pop()
            for ln in lines:
                f = ln.decode(errors="ignore").rstrip("\r").split("\t")
                if header is None:
                    header = [x.strip().lower() for x in f]
                    col = {c: i for i, c in enumerate(header)}
                    rs = next((col[c] for c in ("rsid", "hm_rsid", "rs_id", "variant_id") if c in col), None)
                    pv = next((col[c] for c in ("p_value", "pvalue", "p") if c in col), None)
                    lp = col.get("neg_log_10_p_value")  # GWAS Catalog new format: p_value underflows to 0 for strong SNPs
                    nn = next((col[c] for c in ("n", "sample_size", "n_total") if c in col), None)
                    if rs is None or pv is None:
                        raise ValueError(f"columns not found: {header}")
                    idx = (rs, pv, nn, lp); continue
                n_in += 1
                try:
                    snp, p = f[idx[0]], float(f[idx[1]])
                    if idx[3] is not None and f[idx[3]] not in ("", "NA"):
                        p = 10.0 ** (-float(f[idx[3]]))  # exact where p_value has underflowed
                except (IndexError, ValueError):
                    continue
                if p == 0.0:
                    p = P_FLOOR  # Amendment 13: underflowed p kept at the floor instead of being dropped
                if rsids is not None and snp not in rsids:
                    continue
                if not snp.startswith("rs") or not (0 < p <= 1):
                    continue
                n = f[idx[2]] if idx[2] is not None and idx[2] < len(f) else ""
                try:
                    n = int(float(n))
                except ValueError:
                    n = int(n_study)
                out.write(f"{snp}\t{max(p, P_FLOOR):.6g}\t{n}\n"); n_out += 1
    if buf.strip():
        raise ValueError("stream ended inside a line (truncated download?)")
    return {"sha256_compressed": h.hexdigest(), "bytes": nbytes, "rows_in": n_in, "rows_kept": n_out, "header": header}


def run_trait(args):
    efo, study, url, n_study, blas = args
    d = OUT / efo; d.mkdir(parents=True, exist_ok=True)
    rec = {"efo": efo, "study": study, "url": url, "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if (d / "run.json").exists() and json.load(open(d / "run.json")).get("status") == "ok":
        return json.load(open(d / "run.json"))
    if not disk_ok():
        rec["status"] = "stopped_disk_floor"; return rec
    while mem_avail_gb() < 6:  # memory rule: wait (do not start a trait) while MemAvailable < 6 GB
        time.sleep(60)
    if os.environ.get("P1_MAGMA_ONLY") == "1" and (d / "magma.genes.out").exists():
        rec["status"] = "magma_ok"; return rec
    if (d / "run.json").exists() and json.load(open(d / "run.json")).get("status") == "skipped_not_genomewide":
        return json.load(open(d / "run.json"))
    env = dict(os.environ, OMP_NUM_THREADS=str(blas), OPENBLAS_NUM_THREADS=str(blas), MKL_NUM_THREADS=str(blas))
    try:
        TMP.mkdir(parents=True, exist_ok=True)
        tmp = TMP / f"{efo}.pval"
        if not (d / "magma.genes.out").exists():
            for attempt in range(6):  # EBI refuses connection bursts and sometimes truncates: retry the whole stream with backoff
                try:
                    rec["stream"] = stream_sumstats(url, n_study, None, tmp)
                    rec["stream_attempts"] = attempt + 1
                    break
                except Exception as e:
                    if attempt == 5:
                        raise
                    time.sleep(30 * (attempt + 1) + 7 * (hash(efo) % 5))
            subprocess.run([str(MAGMA), "--bfile", str(REF / "1000G.EUR"), "--gene-annot", str(ANNOT), "--pval", str(tmp), "ncol=N",
                            "--gene-model", "snp-wise=mean", "--out", str(d / "magma")], check=True, stdout=subprocess.DEVNULL, env=env)
            import re as _re
            m = _re.search(r"valid SNP p-values for (\d+) SNPs in data", open(d / "magma.log").read())
            rec["snps_matched_1000G"] = int(m.group(1)) if m else 0
            if rec["snps_matched_1000G"] < MIN_SNPS:  # Amendment 12: not genome-wide enough for MAGMA gene-body scores
                tmp.unlink()
                for f in ("magma.genes.out", "magma.genes.raw"):
                    if (d / f).exists():
                        (d / f).rename(d / (f + ".not_genomewide"))
                rec["status"] = "skipped_not_genomewide"
                json.dump(rec, open(d / "run.json", "w"), indent=1)
                return rec
            ng = sum(1 for _ in open(d / "magma.genes.out")) - 1
            if ng < 10000:
                raise RuntimeError(f"MAGMA produced only {ng} genes")
            rec["magma_genes"] = ng
            tmp.unlink()  # own temporary intermediate, deleted after genes.out verified
        if os.environ.get("P1_MAGMA_ONLY") == "1":  # stage A only (stream + MAGMA); PoPS run later with lower parallelism
            rec["status"] = "magma_ok"
            rec["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            json.dump(rec, open(d / "run_magma.json", "w"), indent=1)
            return rec
        t0 = time.time()
        raw = d / "magma.genes.raw"
        if not raw.exists() and (d / "magma.genes.raw.gz").exists():
            with gzip.open(d / "magma.genes.raw.gz", "rb") as src, open(raw, "wb") as dst:
                shutil.copyfileobj(src, dst)
        nchunks = len(list((REF / "full_pops/full_pops_features_munged").glob("pops_features.mat.*.npy")))
        subprocess.run([sys.executable, str(POPS), "--gene_annot_path", str(ANNOT_SRC),
                        "--feature_mat_prefix", str(REF / "full_pops/full_pops_features_munged/pops_features"),
                        "--num_feature_chunks", str(nchunks), "--magma_prefix", str(d / "magma"),
                        "--control_features_path", str(REF / "full_pops/control.features"), "--out_prefix", str(d / "pops")],
                       check=True, stdout=subprocess.DEVNULL, stderr=open(d / "pops.stderr", "w"), env=env)
        rec["pops_seconds"] = round(time.time() - t0, 1)
        with open(raw, "rb") as src, gzip.open(d / "magma.genes.raw.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        raw.unlink()  # gzipped copy kept
        rec["status"] = "ok"
    except Exception as e:
        rec["status"] = f"error: {e}"
    rec["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["free_gb_after"] = round(shutil.disk_usage("/home").free / 1e9, 2)
    json.dump(rec, open(d / "run.json", "w"), indent=1)
    return rec


RSIDS, ANNOT = None, None


def _init():
    global RSIDS, ANNOT
    RSIDS = None; ANNOT = REPO / "results/v106/magma_annot/annot.genes.annot"  # rsID filtering left to MAGMA (memory)


def main():
    import pandas as pd
    npar, blas = int(sys.argv[1]), int(sys.argv[2])
    S = pd.read_csv(REPO / "results/v106/p1_selection_v2.tsv", sep="\t")
    S = S[S.url.notna()]
    sel = sys.argv[3:]
    if sel == ["validation"]:
        vm = pd.read_csv(REPO / "results/v106/p1_validation_map.tsv", sep="\t")
        S = S[S.efo.isin(set(vm.efo.dropna()))]
    elif len(sel) == 1 and sel[0].startswith("rank:"):
        a, b = map(int, sel[0][5:].split("-")); S = S[(S["rank"] >= a) & (S["rank"] <= b)]
    else:
        S = S[S.efo.isin(sel)]
    ensure_annot()
    jobs = [(r.efo, r.studyId, r.url, r.nSamples, blas) for r in S.itertuples(index=False)]
    print(f"{len(jobs)} traits, free {shutil.disk_usage('/home').free / 1e9:.2f} GB", flush=True)
    with ProcessPoolExecutor(max_workers=npar, initializer=_init) as ex:
        for rec in ex.map(run_trait, jobs):
            print(json.dumps({k: rec.get(k) for k in ("efo", "status", "magma_genes", "pops_seconds", "free_gb_after")}), flush=True)
            if rec.get("status") == "stopped_disk_floor":
                print("disk floor reached; stopping", flush=True)


if __name__ == "__main__":
    main()
