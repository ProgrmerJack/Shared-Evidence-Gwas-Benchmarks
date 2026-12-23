#!/usr/bin/env bash
# v159 (FOCUS at the cis-pQTL assays of v149). Usage: run_build.sh [step ...]; steps: env inputs db dbgenes gonogo decidability recompute nominated tested liver analysis verify summary.
# Every step runs under a 5 GB memory cap with 1 GB swap (a live process shares this machine); long FOCUS steps run as detached user services and keep one
# output per assay, so a rerun resumes. FOCUS runs in tools/focus_env (Python 3.8, R 4.3 for `focus import`), built by the step env.
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2
E=$PWD/tools/focus_env; C=data_cache/v159_focus; W=$C/weights; export RUN_LOG_DIR=logs/v159 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cap() { systemd-run --user --scope --quiet -p MemoryMax=5G -p MemorySwapMax=1G nice -n 10 env PATH="$E/bin:$PATH" code/lib/run_logged.sh "$@"; }
svc() { systemd-run --user --wait --collect --quiet --unit="v159-$1" --working-directory="$PWD" -p MemoryMax=5G -p MemorySwapMax=1G -p Nice=10 -E PATH="$E/bin:/usr/bin:/bin" -E RUN_LOG_DIR=logs/v159 -E OMP_NUM_THREADS=1 -E OPENBLAS_NUM_THREADS=1 code/lib/run_logged.sh "$@"; }
env_build() {  # micromamba 2.10.0 static binary (micro.mamba.pm), conda-forge; FOCUS from the cloned repository at commit f3a38fd (tag 0.9 line, setup.py version 0.803)
  [ -x "$E/bin/python" ] && return 0
  MAMBA_ROOT_PREFIX=$PWD/tools/micromamba/root tools/micromamba/bin/micromamba create -y -q -p "$E" -c conda-forge -c bioconda python=3.8 "numpy<1.24" "pandas<2" scipy "sqlalchemy<2" matplotlib seaborn r-base=4.3 rpy2 pandas-plink pyarrow pip
  "$E/bin/python" -m pip install -q mygene pyliftover opencv-python-headless && "$E/bin/python" -m pip install -q --no-deps tools/focus_src/ma-focus
}
unpack() {
  mkdir -p $W
  for f in Data/focus_weights/*.tar.gz; do d=$(basename "$f" .tar.gz); [ -d "$W/$d" ] || tar xzf "$f" -C $W; done
  for f in Data/focus_weights/*.tar.bz2; do d=$(basename "$f" .tar.bz2); [ -d "$W/$d" ] || tar xjf "$f" -C $W; done
}
db() {  # FUSION weights imported with `focus import` (wiki: Creating a weight database); the .pos files of significant-heritability models
  unpack; mkdir -p $C/db
  [ -f $C/db/blood.done ] || { rm -f $C/db/blood.db
    cap v159_01_import_gtex_wb "$E/bin/focus" import $W/GTExv8.EUR.Whole_Blood.pos fusion --tissue whole_blood --name gtexv8_eur --assay rnaseq --use-ens-id --from-gencode --output $C/db/blood &&
    cap v159_01_import_yfs "$E/bin/focus" import $W/YFS.BLOOD.RNAARR.pos fusion --tissue blood --name yfs --assay array --output $C/db/blood &&
    cap v159_01_import_ntr "$E/bin/focus" import $W/NTR.BLOOD.RNAARR.pos fusion --tissue blood --name ntr --assay array --output $C/db/blood && touch $C/db/blood.done; } || return 1
  [ -f $C/db/blood_liver.done ] || { cp $C/db/blood.db $C/db/blood_liver.db &&
    cap v159_01_import_gtex_liver "$E/bin/focus" import $W/GTExv8.EUR.Liver.pos fusion --tissue liver --name gtexv8_eur --assay rnaseq --use-ens-id --from-gencode --output $C/db/blood_liver && touch $C/db/blood_liver.done; }
}
steps="${*:-env inputs db dbgenes gonogo decidability recompute nominated liver tested analysis verify summary}"
for s in $steps; do
  case $s in
    env) env_build ;;
    inputs) cap v159_00_inputs "$E/bin/python" -I code/4_consequences/v159_focus/v159_00_inputs.py ;;
    db) db ;;
    dbgenes) cap v159_02_dbgenes "$E/bin/python" -I code/4_consequences/v159_focus/v159_02_run.py dbgenes ;;
    decidability) cap v159_01_decidability .venv/bin/python -I code/4_consequences/v159_focus/v159_01_decidability.py ;;
    recompute) cap v159_04_recompute "$E/bin/python" -I code/4_consequences/v159_focus/v159_04_recompute.py ;;
    analysis) cap v159_03_analysis .venv/bin/python -I code/4_consequences/v159_focus/v159_03_analysis.py ;;
    verify) cap v159_05_verify .venv/bin/python -I code/4_consequences/v159_focus/v159_05_verify.py ;;
    summary) cap v159_06_summary .venv/bin/python -I code/4_consequences/v159_focus/v159_06_summary.py ;;
    gonogo|nominated|tested|liver) svc v159_02_run_$s "$E/bin/python" -I code/4_consequences/v159_focus/v159_02_run.py $s ;;
  esac || { echo "step $s failed"; exit 1; }
done
