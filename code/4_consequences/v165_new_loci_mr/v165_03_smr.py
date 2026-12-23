"""v165_03 — outcome files and SMR 1.4.3 runs at the loci of v165, with the functions of v153 and v162 unchanged (settings, windows, LD reference, file cuts); only folders and the list of outcome files are
replaced. No label is read. Modes:
  ma        = v153_02: one outcome file per (study, chromosome) and the list of runs (results/v165_new_loci_mr/{runs.parquet, ma_counts.json}).
  gtex      = v162_02: the 49 GTEx v8 tissues as exposure, HEIDI on, probes = the candidates with a cis SNP at P < 5e-8 in the tissue (4 SMR processes; smr_gtex_disease.parquet, smr_runs_disease.json).
  eqtlgen   = v153_03: eQTLGen as exposure, HEIDI on (2 SMR processes; smr_eqtlgen.parquet, smr_runs_eqtlgen.json).
  selfcheck = v162_02: 60 random outcome-tissue runs and up to 20 runs that SMR stopped, repeated with the uncut files: output must be identical (smr_selfcheck.json).
Per-run outputs are kept in data_cache/v165_new_loci_mr, so an interrupted step resumes. Stops if less than 22 GB of disk is free. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v165_new_loci_mr/.
  Inputs: Data/smr_new_outcomes/{regions,records}; results/v165_new_loci_mr/loci.parquet; results/v162_disease_mr_gtex/instruments.parquet; data_cache/v149_mr_protocol/{eqtlgen,gtex,ld,smr_bin};
  data_cache/v162_disease_mr_gtex/{gtex,ld,smr_app} (v162_01).
  Run: code/4_consequences/v165_new_loci_mr/run_build.sh ma gtex eqtlgen selfcheck (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import os
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent)); from v165_01_plan import CACHE, DS, OUT, REPO  # noqa: E402


def room():
    f = shutil.disk_usage(REPO).free
    if f < 22e9:
        sys.exit(f"stopped: {f / 1e9:.1f} GB free, less than 22 GB")


def outcomes(_mode):
    """As v162_02.outcomes('disease'), on this stage's runs and loci: every protein-coding candidate of the loci of a (study, chromosome)."""
    R = pd.read_parquet(OUT / "runs.parquet"); c = pd.read_parquet(OUT / "loci.parquet", columns=["studyId", "chromosome", "cand"]).explode("cand").dropna().groupby(["studyId", "chromosome"]).cand.agg(lambda s: sorted(set(s)))
    return [((s, ch), CACHE / "ma" / s / f"{ch}.ma", ch, c[(s, ch)]) for s, ch in zip(R.studyId, R.chromosome)], ["studyId", "chromosome"]


def main(mode):
    room(); (CACHE / "tmp").mkdir(parents=True, exist_ok=True)
    if mode == "ma":
        import v153_02_ma as M
        M.OUT, M.CACHE, M.DS = OUT, CACHE, DS; M.main()
    elif mode == "eqtlgen":
        import v153_03_smr as E
        E.OUT, E.CACHE = OUT, CACHE; E.eqtlgen()
    else:
        import v162_02_smr as G
        stage = CACHE / "stage"; stage.mkdir(exist_ok=True)  # v162_02 reads instruments.parquet from the folder it writes to
        for a, b in ((stage / "instruments.parquet", G.OUT / "instruments.parquet"), (CACHE / "gtex", G.CACHE / "gtex"), (CACHE / "ld", G.CACHE / "ld")):
            if not a.is_symlink():
                os.symlink(b, a)
        G.OUT, G.CACHE, G.room, G.outcomes = stage, CACHE, room, outcomes
        try:
            G.build("disease") if mode == "gtex" else G.selfcheck(60, 20, 0)
        finally:
            for n in ("smr_gtex_disease.parquet", "smr_runs_disease.json", "smr_selfcheck.json"):
                if (stage / n).exists():
                    shutil.move(stage / n, OUT / n)


if __name__ == "__main__":
    main(sys.argv[1])
