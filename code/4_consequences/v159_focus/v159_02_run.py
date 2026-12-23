"""v159_02 — runs FOCUS (`focus finemap`, pyfocus 0.803, the official command line) at each assay's region from v159_00. Nothing is compared with a truth gene.

Modes (assay sets and weight databases fixed before any FOCUS output was seen):
  gonogo    = the first 20 assays nominated by the primary rule of v149 (P_SMR < 0.05/m, P_HEIDI >= 0.01, protein-coding candidate), in the row order of
              results/v149_mr_protocol/assays.parquet; database blood, --tissue blood. Go if FOCUS runs and gives a gene credible set at most (>= 11) of them.
  nominated = all 311 nominated assays of v149 (primary set), database blood, --tissue blood.
  tested    = all assays tested by SMR in v149 (secondary set), database blood, --tissue blood.
  liver     = the 311 nominated assays, database blood_liver, --tissue liver (secondary: liver models first, blood models as proxies; most plasma proteins
              are secreted by the liver).
Database blood = GTEx v8 Whole Blood (EUR, FUSION, significant-heritability models) + YFS blood + NTR blood (FUSION), imported with `focus import`. The MR protocol
uses blood eQTLs (eQTLGen), so the blood database compares the methods on the same kind of exposure; --tissue keeps one model per gene (FOCUS's
tissue-prioritised mode: the prioritised tissue first, otherwise the best cross-validated R2).
Command per assay: focus finemap <gwas> <1000G.EUR.QC.chr> <db> --chr C --locations <region.bed> --prior-prob <1/genes> --tissue T --output <prefix>;
all other options at their defaults (--p-threshold 5e-8, --ridge-term 0.1, no --intercept, --max-genes 3, --credible-level 0.9, --min-r2pred 0.7, --max-impute 0.5).
Each assay keeps <prefix>.focus.tsv, <prefix>.log and <prefix>.done (exit code, seconds), so a rerun resumes. 3 runs at a time.
Writes results/v159_focus/focus_<mode>.parquet (every output row, with study and assay) and runs_<mode>.json (status per assay, runtime, the last
WARNING/ERROR line of each run without output, tallied; kept in results/ so the summary does not need data_cache). Run with python -I in tools/focus_env.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v159_focus/.
  Inputs from earlier results: v149_mr_protocol (assays, cand, smr_eqtlgen, smr_gtex parquet, smr_genomewide_m.json); v159_00 outputs; data_cache/v159_focus/db
  (run_build.sh db). Raw inputs: Data/focus_weights; LD reference of v149 (data_cache/v149_mr_protocol/ld).
  Run: code/4_consequences/v159_focus/run_build.sh <mode> (detached user service, memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v159_focus"; CACHE = REPO / "data_cache/v159_focus"
LD = REPO / "data_cache/v149_mr_protocol/ld/1000G_EUR_Phase3_plink"; FOCUS = REPO / "tools/focus_env/bin/focus"; WORKERS = 3
sys.path.insert(0, str(REPO / "code/4_consequences/v149_mr_protocol")); from v149_02_counts import RULES, load, nominate  # noqa: E402
MODES = {"gonogo": ("blood", "blood"), "nominated": ("blood", "blood"), "tested": ("blood", "blood"), "liver": ("blood_liver", "liver")}


def assay_sets():
    A, K, T, G, m = load(); N = nominate(T, m, next(iter(RULES))); nom = set(zip(N.study, N.assay)); tested = set(zip(T.study, T.assay))
    order = list(zip(A.study, A.assay)); return [x for x in order if x in nom], [x for x in order if x in tested]


def run_one(st, a, ch, prior, db, tissue, tag):
    pre = CACHE / "out" / tag / st / a; pre.parent.mkdir(parents=True, exist_ok=True); done = Path(str(pre) + ".done")
    if not done.exists():
        cmd = [str(FOCUS), "finemap", str(CACHE / "gwas" / st / f"{a}.tsv.gz"), str(LD / f"1000G.EUR.QC.{ch}"), str(CACHE / "db" / f"{db}.db"), "--chr", str(ch),
               "--locations", str(CACHE / "region" / st / f"{a}.bed"), "--prior-prob", repr(float(prior)), "--tissue", tissue, "--output", str(pre), "--quiet"]
        t0 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True)
        done.write_text(json.dumps({"exit": r.returncode, "seconds": round(time.time() - t0, 2), "stderr_tail": r.stderr[-1500:]}))
    d = json.loads(done.read_text()); f = Path(str(pre) + ".focus.tsv"); lg = Path(str(pre) + ".log")
    lines = lg.read_text().splitlines() if lg.exists() else []
    msg = [x.split("] ", 1)[-1].replace(str(REPO) + "/", "") for x in lines if " - WARNING]" in x or " - ERROR]" in x]  # paths relative to the repository
    df = pd.read_csv(f, sep="\t", dtype={"ens_gene_id": str, "mol_name": str}) if f.exists() and f.stat().st_size > 0 else None
    return st, a, d, df, (msg[-1] if msg else "")


def main(mode):
    db, tissue = MODES[mode]; nom, tested = assay_sets(); R = pd.read_parquet(OUT / "regions.parquet").set_index(["study", "assay"])
    todo = nom[:20] if mode == "gonogo" else tested if mode == "tested" else nom; tag = f"{db}_{tissue}"; t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        jobs = [ex.submit(run_one, st, a, R.chromosome[(st, a)], R.prior[(st, a)], db, tissue, tag) for st, a in todo]; res = [j.result() for j in jobs]
    rows = [df.assign(study=st, assay=a) for st, a, d, df, _ in res if df is not None]
    F = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(); F.to_parquet(OUT / f"focus_{mode}.parquet", index=False)
    per = {f"{st}|{a}": {"exit": d["exit"], "seconds": d["seconds"], "output_rows": 0 if df is None else len(df),
                         "credible_set_genes": 0 if df is None else int(((df.in_cred_set_pop1 == 1) & (df.ens_gene_id != "NULL.MODEL")).sum()), "last_warning": m if df is None else ""} for st, a, d, df, m in res}
    P = pd.DataFrame.from_dict(per, orient="index")
    c = {"mode": mode, "database": db, "tissue": tissue, "assays": len(todo), "assays_with_output": int((P.output_rows > 0).sum()), "assays_with_a_gene_in_the_credible_set": int((P.credible_set_genes > 0).sum()),
         "nonzero_exit": int((P.exit != 0).sum()), "seconds_per_assay_median": float(P.seconds.median()), "seconds_total_of_runs": float(P.seconds.sum()), "wall_seconds_this_call": round(time.time() - t0),
         "runs_without_output_by_last_message": P[P.output_rows == 0].last_warning.str.replace(r"region \S+", "region R", regex=True).str.replace(r"at \S+\.tsv\.gz", "at F", regex=True).value_counts().to_dict(),
         "per_assay": per}
    json.dump(c, open(OUT / f"runs_{mode}.json", "w"), indent=1); print(json.dumps({k: v for k, v in c.items() if k != "per_assay"}, indent=1))


def dbgenes():
    """Genes with a model in each database (the analogue of 'has an instrument'); and how many GTEx models kept their GENCODE gene id after `focus import`."""
    import sqlite3
    o = []; c = {}
    for db in ("blood", "blood_liver"):
        q = sqlite3.connect(CACHE / "db" / f"{db}.db").execute("select f.ens_gene_id, f.mol_name, f.type, r.tissue, r.ref_name from model m join molecularfeature f on f.id = m.mol_id join refpanel r on r.id = m.ref_id").fetchall()
        d = pd.DataFrame(q, columns=["ens_gene_id", "mol_name", "type", "tissue", "ref_name"]).assign(db=db); d["gene"] = d.ens_gene_id.str.replace(r"\.\d+$", "", regex=True); o.append(d)
        c[db] = {"models": len(d), "genes": int(d.gene.nunique()), "models_by_panel": {f"{a}|{b}": int(v) for (a, b), v in d.groupby(["ref_name", "tissue"]).size().items()}}
    for tis, pos in (("whole_blood", "GTExv8.EUR.Whole_Blood.pos"), ("liver", "GTExv8.EUR.Liver.pos")):
        ids = set(pd.read_csv(CACHE / "weights" / pos, sep="\t").ID.str.replace(r"\.\d+$", "", regex=True)); d = o[1][o[1].tissue == tis]
        c[f"GTEx {tis}: models whose stored gene id is not the GENCODE id of the weight file"] = int((~d.gene.isin(ids)).sum()); c[f"GTEx {tis}: weight-file genes not stored"] = len(ids - set(d.gene))
    pd.concat(o, ignore_index=True).to_parquet(OUT / "db_genes.parquet", index=False); json.dump(c, open(OUT / "db_genes.json", "w"), indent=1); print(json.dumps(c, indent=1))


if __name__ == "__main__":
    dbgenes() if sys.argv[1] == "dbgenes" else main(sys.argv[1])
