"""v162_02 — SMR 1.4.3 with every GTEx v8 tissue (49, lite BESD) as exposure and HEIDI ON, at the outcome files of v153 (disease and trait GWAS) and of v149 (plasma proteins). No label is read.
Modes: disease   = one SMR run per (study, chromosome) of v153's runs and per tissue; probes = all protein-coding candidate genes of the loci of that study and chromosome (with or without an
                   eQTLGen probe) that have a cis SNP at P < 5e-8 in the tissue and the LD reference (v162_01 instruments.parquet; SMR reports no other probe).
       protein   = the same per assay of v149 (assays with outcome rows); probes = the assay's candidate genes (v149 cand.parquet).
       selfcheck = a random sample of outcome-tissue runs repeated with the uncut files (v162_01 cuts) and every candidate offered: the output rows must be identical.
Settings as v153_03 and v149 (documented defaults: --peqtl-smr 5e-8 --peqtl-heidi 1.57e-3 --heidi-min-m 3 --heidi-max-m 20 --ld-lower-limit 0.05 --ld-upper-limit 0.9 --cis-wind 2000
--diff-freq 0.2 --diff-freq-prop 0.05); LD from 1000 Genomes phase 3 EUR. The lite files hold only SNPs with P < 1e-5, so HEIDI uses SNPs with P < 1e-5 here, not up to 1.57e-3, and
cannot be computed for probes with fewer than 3 such SNPs at LD r2 0.05 to 0.9 with the top SNP; a probe without HEIDI is not nominated (not run = not passed, as v153).
Before the runs the outcome file is cut to the SNPs of the reference that occur in GTEx, and the reference to the SNPs of the outcome file (SMR analyses common SNPs only). One output per outcome file (all tissues) is kept in
data_cache/v162_disease_mr_gtex/smr_out, so an interrupted step resumes. 4 SMR processes at a time. The
program is the one inside the SMR 1.4.3 AppImage (unpacked by v162_01, which spares mounting it at every run); selfcheck uses the AppImage itself. Stops if less than 25 GB is free.
Writes results/v162_disease_mr_gtex/{smr_gtex_<mode>.parquet, smr_runs_<mode>.json, smr_selfcheck.json}. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v162_disease_mr_gtex/.
  Inputs: results/v153_disease_mr/{loci,runs}.parquet, results/v149_mr_protocol/{assays,cand}.parquet, results/v162_disease_mr_gtex/instruments.parquet; data_cache/v153_disease_mr/ma (v153_02),
  data_cache/v149_mr_protocol/{ma,gtex,ld,smr_bin}; data_cache/v162_disease_mr_gtex/{gtex,ld} (v162_01).
  Run: code/4_consequences/v162_disease_mr_gtex/run_build.sh disease protein selfcheck (detached user services, memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import gzip
import io
import json
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent)); from v162_01_prepare import CACHE, GTEX, LD, OUT, REPO, SMR, TISSUES, V149, room  # noqa: E402

SMR_X = CACHE / "smr_app/squashfs-root/usr/bin/smr"; V153 = REPO / "results/v153_disease_mr"; WORKERS = 4; COLS = ["probeID", "topSNP", "b_GWAS", "se_GWAS", "p_GWAS", "b_eQTL", "se_eQTL", "p_eQTL", "b_SMR", "se_SMR", "p_SMR", "p_HEIDI", "nsnp_HEIDI"]


def outcomes(mode):
    """(key, outcome file, chromosome, candidate genes) of every outcome file to run."""
    if mode == "disease":
        R = pd.read_parquet(V153 / "runs.parquet"); L = pd.read_parquet(V153 / "loci.parquet", columns=["studyId", "chromosome", "cand"]); c = L.explode("cand").dropna().groupby(["studyId", "chromosome"]).cand.agg(lambda s: sorted(set(s)))
        return [((s, ch), REPO / "data_cache/v153_disease_mr/ma" / s / f"{ch}.ma", ch, c[(s, ch)]) for s, ch in zip(R.studyId, R.chromosome)], ["studyId", "chromosome"]
    A = pd.read_parquet(V149_RES / "assays.parquet"); A = A[(A.ma_snps > 0) & A.chromosome.isin([str(i) for i in range(1, 23)])]; c = pd.read_parquet(V149_RES / "cand.parquet", columns=["study", "assay", "gene"]).groupby(["study", "assay"]).gene.agg(lambda s: sorted(set(s)))
    return [((s, a), V149 / "ma" / s / f"{a}.ma", ch, c[(s, a)]) for s, a, ch in zip(A.study, A.assay, A.chromosome)], ["study", "assay"]


V149_RES = REPO / "results/v149_mr_protocol"


def smr(ma, besd, ld, probes, d, exe=SMR_X):
    """One SMR run with HEIDI; the text of its .smr, or 'FAIL: ' and SMR's last message."""
    pf = Path(d) / "probes.txt"; pf.write_text("\n".join(probes) + "\n"); out = Path(d) / "o"; f = Path(str(out) + ".smr"); f.unlink(missing_ok=True)
    r = subprocess.run([str(exe), "--bfile", str(ld), "--gwas-summary", str(ma), "--beqtl-summary", str(besd), "--extract-probe", str(pf), "--out", str(out), "--thread-num", "1"], capture_output=True, text=True)
    return f.read_text() if r.returncode == 0 and f.exists() else "FAIL: " + ([x for x in (r.stdout + r.stderr).splitlines() if x.strip()] or [f"exit {r.returncode}"])[-1]


def one(mode, key, ma, ch, cand, inst, ref):
    keep = CACHE / "smr_out" / mode / key[0] / f"{key[1]}.json.gz"
    if not keep.exists():
        res = {}; todo = [(t, p) for t in TISSUES if (p := [g for g in cand if (t, g) in inst])]
        if todo:
            with tempfile.TemporaryDirectory(dir=CACHE / "tmp") as d:
                m = Path(d) / "x.ma"; bim, ids, bed, fam = ref; rs = set(ids)
                with open(ma) as fi, open(m, "w") as fo:
                    fo.write(next(fi)); q = [ln for ln in fi if ln.split(" ", 1)[0] in rs]; fo.writelines(q)
                q = {ln.split(" ", 1)[0] for ln in q}; k = [i for i, x in enumerate(ids) if x in q]; ld = Path(d) / "ld"; Path(f"{ld}.bim").write_text("".join(bim[i] + "\n" for i in k)); Path(f"{ld}.fam").write_text(fam); Path(f"{ld}.bed").write_bytes(b"\x6c\x1b\x01" + bed[k].tobytes())
                for t, p in todo:
                    res[t] = smr(m, CACHE / "gtex" / t / ch, ld, p, d)
        keep.parent.mkdir(parents=True, exist_ok=True); tmp = keep.with_suffix(".part"); tmp.write_bytes(gzip.compress(json.dumps(res).encode(), mtime=0)); tmp.rename(keep)
    return keep


def frame(txt):
    return pd.read_csv(io.StringIO(txt), sep="\t", dtype={"probeID": str, "topSNP": str})


def build(mode):
    J, names = outcomes(mode); I = pd.read_parquet(OUT / "instruments.parquet"); t0 = time.time(); kept = {}
    for ch in sorted({j[2] for j in J}, key=int):
        room(); inst = set(zip(I.tissue[I.chromosome == ch], I.gene[I.chromosome == ch])); bim = (CACHE / "ld" / f"{ch}.bim").read_text().splitlines(); ref = (bim, [x.split("\t", 2)[1] for x in bim], np.fromfile(CACHE / "ld" / f"{ch}.bed", np.uint8)[3:].reshape(len(bim), -1), (CACHE / "ld" / f"{ch}.fam").read_text()); q = [j for j in J if j[2] == ch]
        with ThreadPoolExecutor(WORKERS) as ex:
            for j, k in zip(q, ex.map(lambda j: one(mode, *j, inst, ref), q)):
                kept[j[0]] = k
        print(ch, len(q), round(time.time() - t0), flush=True)
    o, msg, nrun = [], Counter(), 0; heads = {}
    for j in J:
        for t, txt in json.loads(gzip.decompress(kept[j[0]].read_bytes())).items():
            nrun += 1
            if txt.startswith("FAIL: "):
                msg[txt[6:].strip()] += 1; continue
            h, _, body = txt.partition("\n"); heads[h] = heads.get(h, 0) + 1
            if body.strip():
                o.append("".join(f"{j[0][0]}\t{j[0][1]}\t{t}\t{ln}\n" for ln in body.splitlines() if ln.strip()))
    assert len(heads) == 1, heads; T = pd.read_csv(io.StringIO("\t".join(names + ["tissue"]) + "\t" + next(iter(heads)) + "\n" + "".join(o)), sep="\t", dtype={**{n: str for n in names}, "probeID": str, "topSNP": str, "tissue": str}, low_memory=False)
    T = T[names + ["tissue"] + COLS]; T.to_parquet(OUT / f"smr_gtex_{mode}.parquet", index=False, compression="zstd"); nh = T.p_HEIDI.isna()
    C = {"outcome_files": len(J), "outcome_tissue_runs (tissues with an instrumented candidate)": nrun, "runs_without_output": sum(msg.values()), "without_output_by_last_message": dict(msg.most_common()), "rows (outcome, gene, tissue)": len(T), "outcome_files_with_rows": int(T.groupby(names).ngroups),
         "distinct_genes_tested": int(T.probeID.nunique()), "rows_where_heidi_could_not_be_computed": int(nh.sum()), "share_where_heidi_could_not_be_computed": round(float(nh.mean()), 4), "runtime_s": round(time.time() - t0)}
    json.dump(C, open(OUT / f"smr_runs_{mode}.json", "w"), indent=1); print(json.dumps(C, indent=1))


def selfcheck(n_disease=200, n_freq=40, n_protein=60):
    rng = np.random.default_rng(162); jobs = []
    for mode, n in (("disease", n_disease), ("protein", n_protein)):
        J, _ = outcomes(mode); jobs += [(mode, J[i], TISSUES[k], "random") for i, k in zip(rng.integers(len(J), size=n), rng.integers(len(TISSUES), size=n))]
        if mode == "disease":  # runs that SMR stopped or left without output
            f = [(j, t) for j in J for t, x in json.loads(gzip.decompress((CACHE / "smr_out" / mode / j[0][0] / f"{j[0][1]}.json.gz").read_bytes())).items() if x.startswith("FAIL: ")]
            jobs += [(mode, *f[i], "stopped run") for i in sorted(rng.choice(len(f), min(n_freq, len(f)), replace=False))]

    def both(a):
        mode, (key, ma, ch, cand), t, kind = a; cut = json.loads(gzip.decompress((CACHE / "smr_out" / mode / key[0] / f"{key[1]}.json.gz").read_bytes())).get(t, "")
        with tempfile.TemporaryDirectory(dir=CACHE / "tmp") as d:
            full = smr(ma, GTEX / f"{t}.lite", LD / f"1000G.EUR.QC.{ch}", cand, d, SMR)
        rows = lambda x: [] if not x or x.startswith("FAIL: ") else x.strip().splitlines()[1:]  # noqa: E731
        return kind, rows(cut) == rows(full), len(rows(full)), " | ".join([mode, *key, t])
    with ThreadPoolExecutor(WORKERS) as ex:
        R = list(ex.map(both, jobs))
    C = {"runs_compared": len(R), "by_kind": dict(Counter(r[0] for r in R)), "runs_with_rows": sum(r[2] > 0 for r in R), "rows_compared": sum(r[2] for r in R), "identical_runs": sum(r[1] for r in R), "differing": [r[3] for r in R if not r[1]]}
    json.dump(C, open(OUT / "smr_selfcheck.json", "w"), indent=1); print(json.dumps(C, indent=1)); sys.exit(0 if not C["differing"] else 1)


if __name__ == "__main__":
    selfcheck() if sys.argv[1] == "selfcheck" else build(sys.argv[1])
