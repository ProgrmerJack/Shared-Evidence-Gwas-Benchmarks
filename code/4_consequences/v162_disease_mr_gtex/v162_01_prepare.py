"""v162_01 — label-free preparation: the number of tests m of a GTEx-wide run, and per-chromosome copies of the exposure and LD files so that SMR reads less per run. No label is read.
m = gene-tissue probes (all genes, 49 GTEx v8 tissues, lite BESD) with a cis SNP at P < 5e-8 that is in the LD reference (SMR --query 5e-8, then the rs id in 1000G EUR .bim), as v149 counted
  m = 15,693 for eQTLGen; also per tissue. Probes of X are not counted (the LD reference has chromosomes 1-22 only).
Per-chromosome files (data_cache/v162_disease_mr_gtex): GTEx <tissue>/<chromosome>.{esi,epi,besd} = the unchanged lines and values of that chromosome, SNP indices renumbered, SNPs of another chromosome than their probe left out (two
  non-coding genes whose coordinates disagree with their SNPs; SMR uses cis SNPs only) (the sparse BESD is
  cut here; smr --make-besd took 20 s per file and rewrites missing frequencies); ld/<chromosome>.{bed,bim,fam} = the reference SNPs whose rs id occurs in any of the 49 .esi files. SMR
  analyses the SNPs common to outcome, exposure and reference, so neither cut changes a result; v162_02 selfcheck compares both ways on a random sample of runs.
Writes results/v162_disease_mr_gtex/{m.json, instruments.parquet}. Stops if less than 25 GB is free. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v162_disease_mr_gtex/.
  Inputs: data_cache/v149_mr_protocol/{gtex,ld,smr_bin} (unpacked by code/4_consequences/v149_mr_protocol/run_build.sh unpack from Data/smr_mr_protocol and Data/reference).
  Run: code/4_consequences/v162_disease_mr_gtex/run_build.sh prepare (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v162_disease_mr_gtex"; CACHE = REPO / "data_cache/v162_disease_mr_gtex"; V149 = REPO / "data_cache/v149_mr_protocol"
SMR = V149 / "smr_bin/smr-1.4.3-linux-x86_64/smr"; LD = V149 / "ld/1000G_EUR_Phase3_plink"; GTEX = V149 / "gtex/GTEx_V8_cis_eqtl_summary_lite/eQTL_besd_lite"
OTHER = {}  # probes with SNPs of another chromosome, per tissue
AUTO = [str(i) for i in range(1, 23)]; TISSUES = sorted(p.name.split(".lite.")[0] for p in GTEX.glob("*.lite.epi"))


def room():
    f = shutil.disk_usage(REPO).free
    if f < 25e9:
        sys.exit(f"stopped: {f / 1e9:.1f} GB free, less than 25 GB")


def query(t, ref, d):
    """Probes of the tissue with a cis SNP at P < 5e-8 in the LD reference; and the number of such probes whether or not in the reference."""
    o = Path(d) / t; r = subprocess.run([str(SMR), "--beqtl-summary", str(GTEX / f"{t}.lite"), "--query", "5e-8", "--out", str(o)], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-2000:] + r.stderr[-2000:])
    f = Path(str(o) + ".txt"); allp, keep = set(), {}
    for ch in pd.read_csv(f, sep="\t", usecols=["SNP", "Chr", "Probe", "Probe_Chr"], dtype=str, chunksize=2_000_000):
        ch = ch[ch.Chr == ch.Probe_Chr]; allp |= set(ch.Probe); q = ch[ch.SNP.isin(ref)]; keep.update(zip(q.Probe, q.Probe_Chr))
    f.unlink(); return pd.DataFrame({"tissue": t, "gene": list(keep), "chromosome": list(keep.values())}), len(allp)


def cut_besd(t):
    """Per-chromosome sparse BESD of one tissue: header (16 int32; type 3), value count (uint64), 2 x probes + 1 offsets (uint64), SNP indices (uint32), values (float32: b block, then se block, per probe)."""
    src = str(GTEX / f"{t}.lite"); esi = open(src + ".esi").read().splitlines(); epi = open(src + ".epi").read().splitlines(); b = np.fromfile(src + ".besd", np.uint8); h = b[:64].view(np.int32).copy()
    n = int(b[64:72].view(np.uint64)[0]); ne = len(epi); o = 72 + 8 * (2 * ne + 1); assert h[0] == 3 and h[2] == len(esi) and h[3] == ne and len(b) == o + 8 * n
    off = b[72:o].view(np.uint64).astype(np.int64); row = b[o:o + 4 * n].view(np.uint32); val = b[o + 4 * n:].view(np.float32); sc = np.array([x.split(None, 1)[0] for x in esi]); pc = np.array([x.split(None, 1)[0] for x in epi])
    (CACHE / "gtex" / t).mkdir(parents=True, exist_ok=True)
    for c in AUTO:
        s = np.flatnonzero(sc == c); p = np.flatnonzero(pc == c); new = np.full(len(esi), -1, np.int64); new[s] = np.arange(len(s))
        idx = np.concatenate([np.arange(off[2 * i], off[2 * i + 2]) for i in p]); r = new[row[idx]]; blk = np.repeat(np.arange(2 * len(p)), np.column_stack([off[2 * p + 1] - off[2 * p], off[2 * p + 2] - off[2 * p + 1]]).ravel())
        cis = r >= 0; far = np.unique(blk[~cis] // 2); OTHER.setdefault(t, []).extend(epi[p[i]].split()[1] for i in far); idx, r = idx[cis], r[cis]; ln = np.bincount(blk[cis], minlength=2 * len(p)); hh = h.copy(); hh[2], hh[3] = len(s), len(p); f = str(CACHE / "gtex" / t / c)
        with open(f + ".besd", "wb") as fh:
            for x in (hh, np.array([len(idx)], np.uint64), np.r_[0, np.cumsum(ln)].astype(np.uint64), r.astype(np.uint32), val[idx]):
                fh.write(x.tobytes())
        Path(f + ".esi").write_text("".join(esi[i] + "\n" for i in s)); Path(f + ".epi").write_text("".join(epi[i] + "\n" for i in p))
    return {x.split()[1] for x in esi}


def cut_ld(c, snps):
    src = str(LD / f"1000G.EUR.QC.{c}"); bim = open(src + ".bim").read().splitlines(); fam = open(src + ".fam").read(); n = len(fam.splitlines()); w = (n + 3) // 4; b = np.fromfile(src + ".bed", np.uint8)
    assert bytes(b[:3]) == b"\x6c\x1b\x01" and len(b) == 3 + w * len(bim); k = np.array([x.split("\t", 2)[1] in snps for x in bim]); f = str(CACHE / "ld" / c)
    with open(f + ".bed", "wb") as fh:
        fh.write(b"\x6c\x1b\x01"); fh.write(b[3:].reshape(len(bim), w)[k].tobytes())
    Path(f + ".bim").write_text("".join(x + "\n" for x, y in zip(bim, k) if y)); Path(f + ".fam").write_text(fam); return len(bim), int(k.sum())


def main():
    room(); (CACHE / "tmp").mkdir(parents=True, exist_ok=True); (CACHE / "ld").mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True); assert len(TISSUES) == 49
    if not (CACHE / "smr_app/squashfs-root/usr/bin/smr").exists():
        (CACHE / "smr_app").mkdir(exist_ok=True); subprocess.run([str(SMR), "--appimage-extract"], cwd=CACHE / "smr_app", check=True, capture_output=True)
    ref = set().union(*[set(pd.read_csv(LD / f"1000G.EUR.QC.{c}.bim", sep="\t", header=None, usecols=[1])[1]) for c in AUTO]); I, n_all, snps = [], {}, set()
    with tempfile.TemporaryDirectory(dir=CACHE / "tmp") as d:
        for t in TISSUES:
            q, n_all[t] = query(t, ref, d); I.append(q); snps |= cut_besd(t); print(t, len(q), n_all[t], flush=True)
    room(); n = {c: cut_ld(c, snps) for c in AUTO}; I = pd.concat(I, ignore_index=True).sort_values(["tissue", "gene"]).reset_index(drop=True); I.to_parquet(OUT / "instruments.parquet", index=False); per = I.tissue.value_counts().sort_index()
    C = {"tissues": len(TISSUES), "gene_tissue_probes_with_cis_snp_p_below_5e-8": int(sum(n_all.values())), "m: of which with such a SNP in the LD reference": len(I), "bonferroni_threshold": 0.05 / len(I), "distinct_genes": int(I.gene.nunique()),
         "probes_with_snps_of_another_chromosome (those rows dropped: not cis)": {g: sum(g in v for v in OTHER.values()) for g in sorted(set().union(*OTHER.values()))}, "chromosomes": sorted(I.chromosome.unique(), key=int), "m_per_tissue": {k: int(v) for k, v in per.items()}, "ld_reference_snps": int(sum(a for a, _ in n.values())), "of_which_in_a_gtex_lite_esi": int(sum(b for _, b in n.values()))}
    json.dump(C, open(OUT / "m.json", "w"), indent=1); print(json.dumps(C, indent=1))


if __name__ == "__main__":
    main()
