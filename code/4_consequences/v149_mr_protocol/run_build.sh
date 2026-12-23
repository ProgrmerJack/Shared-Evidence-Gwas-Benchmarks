#!/usr/bin/env bash
# Amendment 57, label-free part: unpack the downloaded inputs (Data/smr_mr_protocol, Data/reference) into data_cache/v149_mr_protocol, build the
# outcome files and run SMR. Every step under a 5 GB memory cap with 1 GB swap (a live process shares this machine). Usage: run_build.sh [step ...]
cd "$(dirname "$(readlink -f "$0")")/../../.." || exit 2
C=data_cache/v149_mr_protocol; export RUN_LOG_DIR=logs/v149 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cap() { systemd-run --user --scope --quiet -p MemoryMax=5G -p MemorySwapMax=1G nice -n 10 code/lib/run_logged.sh "$@"; }
# long SMR steps run as a user service, so a closed session does not kill them; outputs per assay are kept, so a rerun resumes
svc() { systemd-run --user --wait --collect --quiet --unit="v149-$1" --working-directory="$PWD" -p MemoryMax=5G -p MemorySwapMax=1G -p Nice=10 -E RUN_LOG_DIR=logs/v149 -E OMP_NUM_THREADS=1 -E OPENBLAS_NUM_THREADS=1 code/lib/run_logged.sh "$@"; }
unpack() {
  mkdir -p $C/ld $C/eqtlgen $C/gtex $C/smr_bin
  [ -f $C/ld/1000G_EUR_Phase3_plink/1000G.EUR.QC.22.bed ] || tar xzf Data/reference/1000G_Phase3_plinkfiles.tgz -C $C/ld
  [ -f $C/eqtlgen/cis-eQTLs-full_eQTLGen_AF_incl_nr_formatted_20191212.new.txt_besd-dense.besd ] || { tar xzf Data/smr_mr_protocol/eqtlgen/cis-eQTL-SMR_20191212.tar.gz -C $C/eqtlgen && gunzip -f $C/eqtlgen/*.gz; }
  [ -d $C/gtex/GTEx_V8_cis_eqtl_summary_lite/eQTL_besd_lite ] || { tar xf Data/smr_mr_protocol/gtex_v8_lite/GTEx_V8_cis_eqtl_summary_lite.tar -C $C/gtex && (cd $C/gtex/GTEx_V8_cis_eqtl_summary_lite && md5sum -c eQTL_besd_lite.zip.md5sum && unzip -q -o eQTL_besd_lite.zip && rm eQTL_besd_lite.zip); }
  [ -x $C/smr_bin/smr-1.4.3-linux-x86_64/smr ] || { unzip -q -o Data/smr_mr_protocol/smr_software/smr-1.4.3-linux-x86_64.zip -d $C/smr_bin && chmod +x $C/smr_bin/smr-1.4.3-linux-x86_64/smr; }
}
steps="${*:-unpack inputs genomewide eqtlgen gtex counts}"
for s in $steps; do
  case $s in
    unpack) unpack ;;
    inputs) cap v149_00_inputs .venv/bin/python -I code/4_consequences/v149_mr_protocol/v149_00_inputs.py ;;
    genomewide|eqtlgen|gtex) svc v149_01_$s .venv/bin/python -I code/4_consequences/v149_mr_protocol/v149_01_smr.py $s ;;
    counts) cap v149_02_counts .venv/bin/python -I code/4_consequences/v149_mr_protocol/v149_02_counts.py ;;
  esac || { echo "step $s failed"; exit 1; }
done
