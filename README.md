# shared-evidence-gwas-benchmarks

Code, records and results of a study of GWAS-to-gene benchmarks. Methods that name the causal gene at a GWAS locus
(Open Targets L2G, cS2G, FLAMES and others) are judged against labels, and many labels are built from the same evidence
the methods use, above all QTL colocalisation. The study measures how much such labels overstate the value of that
evidence, what this costs when models are trained or chosen on them, and what helps, on labels assigned without QTL
evidence ("little-shared" labels in the code) and on protein QTL signals whose gene is known.

Every result, its value and its status is in [FINDINGS.md](FINDINGS.md) (rows F1 to F105). Approaches that failed are in
[FAILURES.md](FAILURES.md). Code comments name internal analysis notes (Amendment and Note numbers); those notes are not
part of this repository, and every result is reproduced from the code and data here (REPRODUCE.md).

## Layout

```
code/                     analysis code, by topic; one folder per stage, named after the results folder it writes
  lib/                    shared splits and statistics (with tests), run wrappers (run_heavy.sh, run_logged.sh)
  1_core/                 corrected benchmark pipeline, label construction and freeze, tests on the frozen labels
  2_evidence_sharing/     does evidence shared by labels and method inflate measured accuracy (L2G, cS2G, FLAMES)
  3_label_value/          value of QTL features on labels that share little evidence; new labels; label audits
  4_consequences/         false evidence, choice of settings, training, real colocalisation errors, released scores
  5_published_claims/     published claims re-tested on labels that share less evidence
  6_remedies/             cross-source labels, label separation, masking, known-truth benchmarks, calibration
  panel/                  measure_gain.py: what one kind of evidence really adds to a method (see below)
  7_manuscript/           numbers, figures and tables of the manuscript, built from results/ (not public yet; the stages ng_v4_ms and ng_v5_ms need it)
  publishing/             builders of the code export and the Zenodo staging, and the Zenodo draft uploader
reproduce/                python -m reproduce: manifest.yaml (result -> code -> steps), check mode, fetch_data.py
config/paths.yaml         every location the code and the reproduce tool use
results/<stage>/          outputs; SUMMARY.md in each folder; the files FINDINGS.md cites
Data/                     inputs (Zenodo deposit and reproduce/fetch_data.py; not in the code repository)
audit/                    sha256 of the frozen label files (checked by the code); the re-implementation the tests import
docs/research             background notes cited by FINDINGS.md (not public; the list of evaluations of F14 is results/ng_v3_ms/shared_evidence_sample.tsv)
manuscript/nc_v1/         manuscript sources (not public yet)
```

Stage folders keep their version number (v100 to v177), which is the order in which they were run and the number used in
FINDINGS.md. The former location of every file (`scripts/<old folder>/`) is in `reproduce/manifest.yaml`
(`old_to_new_code`) and at the end of each script's docstring.

## Judge your own method

`results/v174_label_panel/` holds paired labels: 5,196 GWAS loci with a gene labelled without QTL evidence and the gene that
colocalisation names, and 3,789 protein signals with the encoding gene and the GTEx call. Run your method with and without
the evidence in question, write the top gene of each locus to two files (`locus_id <tab> gene`), and compare:

```
P=results/v174_label_panel
python code/panel/measure_gain.py --panel $P/gwas_loci.tsv --label gtex_call \
    --with $P/examples/cs2g_gwas_with_gtex.tsv --without $P/examples/cs2g_gwas_without_gtex.tsv
```

The script needs only numpy and pandas and prints the gain reported by labels from the calls, the gain on independent
labels, and their difference, with 95% intervals. The example files are cS2G with and without its GTEx strategy. The columns
are described in Supplementary Data 3 of the paper; `--help` lists the options.

## Install

Linux, Python 3.14.10. Two environments; the second only for the steps marked `python: .venv_xgb341` in the manifest
(xgboost 3.4.1, needed to read the released L2G 26.12 model).

```
python3.14 -m venv .venv         && .venv/bin/pip install -r requirements.txt
python3.14 -m venv .venv_xgb341  && .venv_xgb341/bin/pip install -r requirements-xgb341.txt
```

`pyliftover` cannot download its chain file on Python 3.14; place it as described at the top of requirements.txt.

## Get the data

1. Download the Zenodo deposit (https://doi.org/10.5281/zenodo.25375421) and unpack it in the repository root:
   `tar xzf results.tar.gz` (results/, 3.6 GB unpacked) and `tar xzf data_redistributable.tar.gz` (Data/ and external_inputs/, 1.2 GB unpacked).
2. Inputs kept outside the repository are found through `NEWBIO_ROOT` (default `../New-Bio-analysis`, see
   config/paths.yaml). After unpacking the deposit set `export NEWBIO_ROOT=$PWD/external_inputs`.
3. Everything else comes from its official location: `.venv/bin/python reproduce/fetch_data.py list`, then
   `download` and `verify`. Every file is checked against its sha256 in reproduce/data_sources.yaml. The Open Targets
   releases alone are about 45 GB; they are needed only to rebuild intermediates, not to rerun the analysis steps.

## Reproduce

```
.venv/bin/python -m reproduce list                 # stages, findings, logged runtimes
.venv/bin/python -m reproduce show F61             # the steps behind a finding
.venv/bin/python -m reproduce check F61            # rerun in a scratch copy and compare with the stored files
.venv/bin/python -m reproduce run F61 --all-steps  # rerun in place from the raw inputs (overwrites results/)
.venv/bin/python -m reproduce check all            # every stage with check steps
```

`check` reruns the analysis steps of a stage, which start from the deposited intermediates in results/, in a copy of the
repository, and compares every regenerated file with the stored one: numbers within a relative tolerance of 1e-6, text
identical except timings and the path of the generating script. The result of the last full check is in REPRODUCE.md.

Time and memory: the analysis steps checked here take between seconds and 30 minutes each and fit in 5 GB (seven steps reach that limit). The logged runs
of all steps add up to about 25 hours, and 190 steps (among them the longest model runs of v132, v135, v140, v143, v145)
have no recorded runtime, so a rebuild from raw inputs takes days on one machine. One step of v102 needs more than 5 GB (7.3 GB with V102_WORKERS=2).

## Licence and citation

Code: MIT ([LICENSE](LICENSE)). Data produced here: CC BY 4.0. Third-party inputs keep their own licences
(reproduce/data_sources.yaml). Cite as in [CITATION.cff](CITATION.cff).
