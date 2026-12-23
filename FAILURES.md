# FAILURES.md

## 2026-12-11 — Stale paths after scripts/ and results/ reorganisation
Tried: re-running v54_01, v54_02, v65-v70, v68, v99 and run_logo_bench.py from a clean copy (reproduction audit, <audit copy of the repository>).
Failed: FileNotFoundError — scripts use results/<leaf> or Path(__file__).parents[1] (pre-reorg layout); v99 (Tier A figures) cannot run; runner rebuilds leaderboard from logo_bench/results, not from rerun outputs.
Rule: resolve every path through _REPO()/_RES(); after any move, re-run every script referenced in REPRODUCE.md from a fresh copy before release.

## 2026-12-11 — pyliftover web download broken on Python 3.14
Tried: v86_cs2g_logo_panel.py in the pinned Python 3.14 environment.
Failed: pyliftover uses urllib FancyURLopener (removed in 3.14) -> chain file None -> AttributeError; runner still exits 0.
Rule: ship or pre-fetch hg38ToHg19.over.chain.gz into ~/.pyliftover and make the runner fail on any non-zero step.

## 2026-12-11 — FLAMES-native audit (v81/v82) not reproducible across platforms
Tried: re-running v81/v82 on Linux (xgboost 3.1.2) against deposited Windows outputs.
Failed: colsample_bytree=0.9 RNG gives different models; deposited +1.44 pp became +0.17 pp; seed spread SD ~1.1 pp.
Rule: report seed/platform spread (several seeds) for any XGBoost run using column/row subsampling; never a single draw.

## 2026-12-11 — Hard-coded result values in analysis/figure scripts
Tried: tracing six-axis biology, 18-axis omnibus and Figures 1-4 numbers to computed outputs.
Failed: values are typed constants (v54_04 AXES, v99, v28 25-gene list); 10/14 cited omnibus source files do not exist in results/.
Rule: every reported number must be read from a deposited output by the script that reports it.

## 2026-12-11 — String columns saved to .npz as object arrays
Tried: np.savez_compressed with pandas .astype(str).to_numpy() key columns (v100_01), then np.load(allow_pickle=False) in v100_02.
Failed: ValueError "Object arrays cannot be loaded when allow_pickle=False"; the stats step stopped.
Rule: save string arrays with .to_numpy(dtype="U") so outputs load without pickle.

## 2026-12-11 — EBI FTP refuses bursts of connections
Tried: downloading Open Targets 25.12 parquet parts with one curl per file in a tight loop.
Failed: intermittent "Failed to connect to ftp.ebi.ac.uk:443"; some parts missing after the loop exited 0.
Rule: use curl --retry N --retry-all-errors with a delay, skip files already present, then verify row counts/sha256.

## 2026-12-11 — Decidability gate below 2 for every B1 benchmark
Tried: projecting the B1 LOLO-LOGO half-width from the FinnGen v100 noise (6.77 pp at 381 loci) to OT gold standards and Genebass (1,004-1,954 loci).
Failed: ratios 1.2-1.8 (needed 5 pp); B1/B2 not run (analysis notes, Amendment 2).
Rule: size a benchmark before building models: ~2,800 loci at FinnGen-like noise; a new noise reference or pooled design is a new registered test.

## 2026-12-11 — Benchmark rows with conflicting labels for the same (locus, gene)
Tried: validating benchmark frames for 0/1 labels, NaN keys and positive-bearing loci only (scripts/lib/splits.py).
Failed: ENCODE-rE2G has one credible set where the same gene is positive under one trait and negative under another; not caught.
Rule: check (locus, gene) label consistency when a locus spans several traits; decide the unit (locus vs locus x trait) before running.

## 2026-12-11 — Full texts blocked for the literature census
Tried: fetching methods text from medRxiv/bioRxiv (Cloudflare 403), Nature/Springer (paywall), Europe PMC preprint fullTextXML (404/500).
Failed: FLAMES main text, PsyOPS, Ei journal version and the two positioning preprints could not be read in full.
Rule: try PMC author manuscript, Europe PMC OA XML, Research Square, released code; otherwise mark the row abstract-only, never infer.

## 2026-12-11 — Preprint/journal full texts blocked again for R3 literature search
Tried: medRxiv/bioRxiv pages and JATS XML (Cloudflare 403/timeout), Cardiff ORCA (403), Hugging Face L2G card (401), Chrome extension (not connected).
Failed: Kohleick DEFA, FLAMES full texts and OT L2G test metrics not read; rows marked abstract-only/not obtained.
Rule: first check whether a preprint now has a PMC version (NCBI efetch db=pmc; Ji et al. was PMC13769767), use api.medrxiv.org/api.biorxiv.org for metadata and Europe PMC for abstracts.

## 2026-12-11 — Census recurrence flag set from the split alone
Tried: flagging CALDERA as "genes can recur" because it uses leave-one-trait-out.
Failed: its truth-set construction keeps each causal gene in one credible set and one trait (PMC13012518 Methods); flag was wrong.
Rule: decide recurrence from how the labelled set was built AND the split, reading the data-construction methods, not the split name.

## 2026-12-11 — Dropbox downloads blocked from this network
Tried: downloading the Weeks 2023 PoPS results folder from Dropbox (finucanelab.org/data link), direct and with --resolve.
Failed: *.dl.dropboxusercontent.com resets the TLS handshake ("Connection reset by peer"); nothing downloaded.
Rule: check reachability of the host early; look for a non-Dropbox mirror (Zenodo, journal supplement) or record the deviation before registering.

## 2026-12-11 — pkill -f matched the calling shell
Tried: stopping background downloads with pkill -f "<pattern>" from a Bash tool call.
Failed: the pattern also matched the tool's own shell command line; the shell was killed (exit 144) and the downloads kept running.
Rule: select PIDs with ps | grep -v grep, kill the xargs parent first, then its children; never pkill -f a pattern that occurs in the command itself.

## 2026-12-11 — Inverse-variance pooling of proportions near 0 or 1
Tried: pooling per-source accuracies with weights 1/bootstrap-variance (B, Amendment 6).
Failed: for the L2G rater a source at 99.8% (variance ~0) took almost all weight; pooled 99.7% is not interpretable.
Rule: pool proportions on the logit scale or with sample-size weights, and pre-register a cap on any one source's weight.

## 2026-12-11 — Identifier formats silently skipped by a try/except parse
Tried: parsing cS2G SNP ids as chr:pos_ref_alt inside try/except and skipping failures (v102_01 cs2g_table).
Failed: rsID/Affx-keyed rows (~6-8% incl. Exon links) were dropped; A's registered cS2G decision flipped once fixed (R5 D1).
Rule: count and report every skipped record by reason; a parse that skips rows must fail loudly above a stated threshold.

## 2026-12-11 — IPW target not reachable without a positivity check
Tried: Hajek IPW to "all loci" for every label source (B, Amendment 6).
Failed: ClinGen/ChEMBL label almost no 'measurement' loci (90% of UKB); sum(1/p) was 4,352 / 15,809 vs N 70,669, hidden by normalisation.
Rule: report sum of inverse weights vs N and per-stratum support for every source before calling an estimate "universe-level".

## 2026-12-11 — Manuscript methods written from the plan, not from the code
Tried: describing C, the L2G exclusion and the registration/hash history in ng_v2/main.tex from analysis notes wording and memory.
Failed: second check found C uses each benchmark's own distance (not TSS), L2G exclusion is partial, Amendments 1-5 were unhashed.
Rule: write each Methods sentence from the script that produced the number and from the hash log; a number check cannot catch this.

## 2026-12-12 — GLS pooling of highly correlated estimates (E1 consistency rule)
Tried: registered "every rule inside the GLS-pooled CI" for RS_true across 4 gene-mapping rules sharing most supported T-I pairs.
Failed: bootstrap covariance gave negative GLS weights (-0.40, -0.49, 1.77, 0.11); pooled 2.35 lay below all four estimates.
Rule: for strongly correlated estimates pre-register a Wald test only, or pool with non-negative (e.g. equal) weights.

## 2026-12-12 — studyLocusId used as a per-locus join key
Tried: merging per-locus tables (cS2G picks, E2 covariates) into loci_UKB on studyLocusId (v104_03, v104_06).
Failed: a credible set is a locus under 2-3 EFO traits (69,410 ids / 70,669 loci); merge gave 73,359 rows and cross-assigned trait class.
Rule: join per-locus tables on 'locus' with validate="one_to_one" and assert the row count is unchanged.

## 2026-12-12 — idxmax on a concatenated frame with duplicate index labels
Tried: pd.concat of parquet parts without ignore_index, then df.loc[df.groupby(...).col.idxmax()] (v105_04 verification).
Failed: duplicate labels returned rows from other parts; the check reported 58% agreement for placements that were correct.
Rule: always concat with ignore_index=True before idxmax/loc, or use sort_values + drop_duplicates instead.

## 2026-12-12 — Official MAGMA download behind a browser-verification challenge
Tried: curl/urllib to ctg.cncr.nl/software/magma and .../MAGMA/prog/magma_v1.10.zip (and _static.zip).
Failed: every path returns a JavaScript browser-check page (HTML, ~1.5 kB), not the archive; no other official mirror found.
Rule: do not try to defeat the check; ask the author to download the binary manually into tools/magma_v1.10/.

## 2026-12-12 — pgrep -f pattern matched the calling shell again (v106_02 restart)
Tried: killing the extraction with `for p in $(pgrep -f "python scripts/11_v105/v106_02_extract_pops.py")` and relaunching in the same command.
Failed: the calling shell's command line contained the pattern; the shell killed itself (exit 144) and the relaunch never ran.
Rule: kill only by an explicit PID taken from `ps` in a separate command; never relaunch in the command that does the kill.

## 2026-12-12 — GWAS Catalog harmonised p_value underflows to 0
Tried: parsing p_value and dropping rows outside 0 < p <= 1 before MAGMA (v106_04, first HDL run).
Failed: strongest SNPs have p_value 0.0 (true p in neg_log_10_p_value), e.g. 37/119 CETP SNPs for HDL were dropped.
Rule: read neg_log_10_p_value when present and floor (never drop) p = 0; spot-check a known top gene after MAGMA.

## 2026-12-12 — bgzipped summary statistics read with a single zlib decompressor
Tried: zlib.decompressobj(16+MAX_WBITS) over a streamed .h.tsv.gz (GWAS Catalog harmonised files are bgzip).
Failed: decompression stops at the end of the first gzip member (~700 rows of millions), silently.
Rule: restart the decompressor on unused_data at every member end; assert the stream ends on a line boundary.

## 2026-12-12 — per-worker 10M-entry rsID set exhausted RAM
Tried: each of 8 stream workers loading the 1000G EUR rsID set (~1 GB per process) next to a running PoPS (11.5 GB).
Failed: MemAvailable fell to ~4 GB; workers had to be stopped.
Rule: leave SNP filtering to MAGMA, or share one set; size worker counts from measured RSS before launching.

## 2026-12-12 — Bootstrap clusters depended on PYTHONHASHSEED
Tried: gene-cluster ids from union-find over list(set_of_gene_ids) (v107_01, also v102_03_B / v102_04_A).
Failed: set order varies with the hash seed, so cluster labels and hence bootstrap CIs shifted by up to ~0.4 pp between runs.
Rule: sort every gene list before clustering; keep PYTHONHASHSEED fixed in the run wrapper.

## 2026-12-12 — BED intervals compared as closed 1-based ranges
Tried: variant_pos >= chromStart & variant_pos <= chromEnd for ENCODE-rE2G CRISPR elements (v108_00/01).
Failed: BED is 0-based half-open; a zero-width element (chr5:40490507-40490507) matched 7 UKB loci.
Rule: test chromStart < pos <= chromEnd for 1-based variant positions; assert element widths > 0.

## 2026-12-12 — CRISPRi 'positives' included significant expression increases
Tried: the project table crispr_ground_truth_k562.tsv (is_positive) as the K562 CRISPRi label source since v101.
Failed: 75 of its 546 positives are significant increases (effect > 0); the published positives are decreases only (471).
Rule: define CRISPRi links as significant decreases; compare any label table against its published source counts first.

## 2026-12-12 — Gene-blocked folds protected only positive labels (A16 / v108)
Tried: out-of-fold L2G retraining that excluded training loci where the evaluated gene is a positive, registered as "no label of the gene used".
Failed: the gene was still a training negative for 1,971 of 6,188 rows, and 352 rows shared a variant with a kept training locus; found by review after the run.
Rule: count every training label (0 and 1) of each evaluated gene and every variant-sharing locus before registering an out-of-fold claim.

## 2026-12-12 — Comparison counted only top-level verdicts
Tried: comparing old and new registered verdicts by the "Holds?" column of the claims table (v110_02, first version).
Failed: it reported 0 changes while a per-benchmark sub-verdict inside claim 4 had flipped (cS2G-int "not met" -> "met").
Rule: compare every decision word at the level it was registered (per model / per benchmark), not only the summary column.

## 2026-12-12 — Failed registered checks left out of a manuscript draft (ng_v3)
Tried: writing the registered-outcomes table and deviations note from memory of the headline results, headed "every registered analysis".
Failed: review found two failed FinnGen placebo checks, one failed P3 pair and several plan notes missing; the number check could not see it.
Rule: list outcomes by iterating over every decision and check field in the result files and every plan note, not over the story's results.

## 2026-12-12 — Mouse-knockout phenotypes as causal-gene labels (v112)
Tried: naming the gene whose mouse model shows the measured trait (MGI/IMPC phenotype terms) as an independent label at GWAS loci.
Failed: agreement with exome burden was 50% overall but 30% for systematic knockouts (KOMP/EUCOMM/IMPC), so it rests on genes investigators chose.
Rule: test a label source on its unselected part before pooling it; wrong labels pull paired differences to zero and can fake equivalence.

## 2026-12-12 — Synonymous burden masks used as causal-gene labels (v102 to v112)
Tried: taking every gene_burden row as a label; then, in v112, removing synonymous masks by matching the text "synonym".
Failed: Genebass's 'synonymous' mask gave 320 of 2,783 pairs, and AstraZeneca's is named 'syn', so the v112 filter missed 71 rows.
Rule: list every value of a method, mask or direction field and accept an explicit set; never filter evidence by a text fragment.

## 2026-12-12 — Decision rule that could confirm sharing without sharing (evidence matrix, v114)
Tried: registered a within-family excess as the test that separates evidence sharing from feature importance.
Failed: it cancels importance but not a label's own sensitivity; a constructed case with no sharing got "general rule supported" (found by review before scoring).
Rule: run every decision rule on constructed cases (no effect, importance only, label sensitivity, true effect) before registering it.

## 2026-12-12 — Background task status read as the script's exit code (v113 dry run)
Tried: reported a dry run as passed from the task message "completed (exit code 0)".
Failed: that was the exit code of the last command (tail); the script had crashed with exit 1.
Rule: make background commands end with the script's own exit code and quote the .exit file, never the task status.

## 2026-12-12 — Released L2G model not reproduced by the project's xgboost, and repository HEAD read as the release (v119)
Tried: refitting L2G 26.12 with xgboost 3.1.2, and reading its label rules from the pipeline repository's HEAD.
Failed: 3.1.2 gave scores off by up to 0.33 and a held-out top-1 that did not match; HEAD already had a label flag (isPlausible) absent from the released files.
Rule: install the exact versions in the model's requirements, demand zero difference from the released scores first, and take rules from the released files and their documentation.

## 2026-12-13 — Recomputed PoPS did not reproduce the published scores, and the restart was killed by its own limits
Tried: PoPS (commit 76eb86cb) with MAGMA v1.10 on GWAS Catalog summary statistics; restarted under a 14 GB memory plus 4 GB swap limit.
Failed: median r with published scores 0.72 over 11 traits (gate 0.75); the restart died at once because PoPS peaks above 18 GB in total.
Rule: measure peak memory plus swap on one run before setting limits, and test agreement on 3 traits before paying for more.

## 2026-12-12 — Feature gate tested a different code path from the one used (v117 swap)
Tried: a gate showing that recomputed colocalisation features equal the published matrix, then the same function on the training rows.
Failed: train.parquet lacks 2,761 genes of its loci, so Neighbourhood (value / locus maximum) was wrong in training rows, more for source A than B; review caught it mid-run.
Rule: run the gate on the exact arrays passed to the model, and compute locus-relative features on all genes of the locus before any row filter.

## 2026-12-13 — Large download restarted from zero by its own time limit (R7)
Tried: curl --retry 3 --max-time 550 for a 216 MB Zenodo file at about 0.2 MB/s.
Failed: each try hit the limit and the retry began again at byte 0, so the file size went down and the download could not finish.
Rule: for large files use curl -C - in a loop without --max-time (use --speed-limit/--speed-time), then compare the published checksum.

## 2026-12-13 — A benefit read at one threshold did not hold over coverage (F9, Amendment 28)
Tried: building a test on "L2G's confidence raises drug success" (relative success 2.35 against 2.11), seen at the single threshold share >= 0.5.
Failed: averaged over 10% to 90% coverage the gain was +0.05 [-0.09, 0.16] on the log scale, so the drug outcome could not test the question.
Rule: before building on a gain from a confidence cut-off, look at the whole coverage curve and its interval, not at the published threshold alone.

## 2026-12-13 — Verifier of an xgboost refit failed on feature column order (Amendment 32)
Tried: refitting a 14-feature model in separate code with the same features and seeds, columns in the training table's order.
Failed: with colsample_bytree below 1, xgboost samples columns by position, so the order alone changed scores by up to 0.24 and one accuracy gap from +3.0 to +2.6 points.
Rule: store and reuse the exact column order with every refit, and do not read differences of about half a point between refits as real.

## 2026-12-13 — A retired gene symbol made a two-gene locus look like a one-gene locus (v124)
Tried: mapping screen hits to Ensembl by symbol and dropping symbols without a match.
Failed: SARS (now SARS1) was dropped, so PSMA5 stood alone at the CELSR2/SORT1 locus and gave 172 wrong label rows; found from the counts, before scoring.
Rule: map former symbols and list every unmatched hit before counting single-gene loci; check the gene behind any cluster that holds many rows.

## 2026-12-13 — Forked xgboost workers hung without an error (v124)
Tried: multiprocessing fork pool for leave-one-chromosome-out refits after loading the booster and the feature matrix in the parent.
Failed: workers slept with zero CPU time for six minutes; no message.
Rule: use a thread pool with one xgboost thread per fit, and check the CPU time of workers within the first minute.

## 2026-12-13 — A random-removal control that could not fail (v122, cS2G Exon)
Tried: removing as many random links as the family has, and reading p = 0.005 as support.
Failed: the other links at those loci carry so little weight that even removing all of them costs at most ~4.5 pp; the p-value was guaranteed.
Rule: before registering a control, compute the largest loss it can produce; if that is below the effect, match on weight or drop the control.

## 2026-12-13 — Evidence swap built on sources the model had not learned to trust (v123, Amendment 30)
Tried: confirming the v117 disagreement result in L2G 26.12 with QTL cohorts absent from 25.12 (INTERVAL against five others), sized from v117 noise and row counts.
Failed: the sign reversed (-3.6 and -1.8 pp); the training labels give sQTL evidence from these cohorts no extra reward, so the models did not follow their source. Decidability had looked only at noise.
Rule: before registering a swap, check on training rows alone that each source's evidence predicts the training label beyond the other features; without that the test cannot show the effect.

## 2026-12-13 — Coincidental labels not counted, then counted with a noisy estimator (v129, Amendment 36)
Tried: taking every locus where a trait's burden or monogenic gene set names one candidate; then filtering traits by a coincidence rate drawn from 400 comparison loci.
Failed: about half of the unfiltered labels can be coincidental at traits with many loci and genes; the sampled rate let traits pass by luck (4% instead of 15 to 29% on re-estimation).
Rule: state the coincidental share for every label source; use the closed form (gene-set size x candidates / all genes, per locus), and never filter on a noisy estimate and then quote that same estimate.

## 2026-12-13 — A contrast that found its effect on random labels (v126, Amendment 33, cS2G)
Tried: scoring a method's silence as 0 when one evidence source is removed, and an ontology parent ("protein measurement") as the flag for protein studies.
Failed: random labels gave an "overstatement" word in 59.5% of draws; the parent term also holds lipids, cell counts and creatinine, and was applied to one side only.
Rule: before registering a contrast, run it on at least 200 random-label draws for EVERY method; list the traits a flag removes, and apply it to both sides.

## 2026-12-13 — Nearest-gene rerun missed its gate, and its weighting model stops early (v130, F10)
Tried: rerunning v102_03_B's estimator with python -I, then checking its per-source rates with an own logistic fit.
Failed: -I ignores PYTHONHASHSEED, so clusters were renumbered and pooled rates moved by up to 0.3 points; and v102_lib.propensity stops at scikit-learn's default tolerance, up to 8.9 points off for sources with 20 to 30 labels (at most 1.1 for pooled sources).
Rule: run old estimators under the seed they used (python -s -P with PYTHONHASHSEED=0), sort gene lists before clustering, and set tol=1e-9 for logistic weights with few labels.

## 2026-12-13 — A tuning cost that needed extreme settings in the design space (v127, Amendment 34, L2G)
Tried: measuring the cost of choosing settings on shared labels over 228 L2G settings that included QTL-only models; registered without a restricted version.
Failed: the 11.4-point cost fell to +0.2 [-1.4, 1.4] once only models with position features could be chosen (found post hoc), so the headline depends on the space.
Rule: for any test of "choosing", register the realistic restricted design space beside the full one, and name which settings win before quoting the cost.

## 2026-12-13 — A method called resistant because true evidence brought it no gain (v128 F44, corrected by v133, Amendment 40)
Tried: reading FLAMES's null on GTEx labels (+0.0 [-1.9, 1.9]) as a method that does not reward shared evidence.
Failed: with the evidence and label moved to a wrong gene FLAMES gains 7.0 [6.1, 7.9]; on true labels the rows won (4.3) and lost (3.9) cancel.
Rule: a net gain of zero is not resistance; before saying so, move the evidence to a wrong gene and report rows won and lost separately.

## 2026-12-13 — Tied scores made a threefold effect, and the verifier shared the rule (v127, Amendment 34)
Tried: top-1 credit of 1/(number tied) for settings that may use QTL evidence only, recomputed in "separate" code with the same credit rule.
Failed: at loci without a QTL many genes tie; two thirds of the L2G cost (+11.4, really +3.9) came from that. The second code agreed because it copied the rule; a second check found it.
Rule: report the share of tied loci per arm before scoring, break ties as a user would (by position) in every arm, and let the verifier choose its own tie rule.

## 2026-12-13 — Two "fair" scales that were not zero for a method that cannot tell true from false (v131, Amendment 38)
Tried: comparing true with false evidence as a share of the possible gain, then at the same distance rank; the second was tested on one simulated blind method only.
Failed: blind methods score +20 to +27% on the first and -4 to +11 points on the second, because true genes lie nearer in ways that rank does not capture.
Rule: before a comparison may carry a conclusion, run it on a grid of blind methods (several position terms and strengths) and set the tolerance from the largest error.

## 2026-12-13 — No scale for "true against false evidence" is zero for a blind method (v131, v135, Amendments 38 and 42)
Tried: comparing the gain from true and from moved evidence in points, as a share of the possible gain, at the same distance rank, and with decoys drawn by position.
Failed: simulated methods that know only position and the evidence gave up to 63, 25, 11 and about 2.5 points; a method with real extra knowledge can get a negative value.
Rule: simulate blind and informed methods before choosing such a statistic; state gain(false) alone, and never read the difference as proof that evidence helps.

## 2026-12-13 — A choice test without its realistic range, again, and a rehearsal that showed real rewards (v135, Amendment 42)
Tried: weights from 0 to far above the published one for "who may judge"; a dry run that replaced only the little-shared labels by random genes.
Failed: the effect for cS2G fell from 16.0 to 9.4 and for L2G from 5.0 and 9.5 to 0.4 and 1.3 with weights up to the published one (post hoc); the dry run revealed every reward on evidence-built labels before registration.
Rule: register the published value as an upper limit beside the full range, and randomise every label type in a rehearsal.

## 2026-12-13 — A decision word that could not come out against us (v136, Amendment 44, shared errors)
Tried: reading the word "sources share the error at 25% of loci or more" from a set filtered by whether the call looked doubtful.
Failed: that share cannot exceed the share of wrong calls, whose lower bound in this set was 24.5%, so the adverse word was impossible. Found by the code review before the outcome was opened.
Rule: for every registered word, show on counts or simulated data that each outcome, above all the adverse one, can occur; do not filter a set by the call that is being judged.

## 2026-12-17 — A method's own training frame read straight out of its released R model (v140, CALDERA)
Tried: testing a published R method with no R installed, by parsing its .rds files in Python (XDR, gzip) to get coefficients and the stored glm training frame.
Failed: the first parser stopped on four object types (byte code, external pointers, ALTREP); each needed its own branch before the 2,268-row frame and the 200 causal genes could be read.
Rule: an .rds glm carries its whole training table; parse it rather than rebuild the labels, but expect to handle bytecode, pointer and ALTREP records, and verify by reproducing the published coefficients.

### 2026-12-17 — Variant matching landed on allele-swapped twin ids (Amendment 46, v138)
- What failed: matching fine-mapped variants to Open Targets by alleles "in the order written, then swapped" picks a twin id (same position, swapped alleles, no rs number) that sits in no QTL credible set; 256 rows in 91 signals had such twins; one MESA call (ABO) lost. The checker, taking the first id of an unsorted file listing, disagreed.
- Also: an assay listed under two genes (UKB-PPP OID21373) got a different gene in each program (first vs last entry); and a checker exception accepting a one-call difference was a tolerance in disguise and was removed.
- Rule: when both allele orders exist, prefer the id carrying an rs number (or one present in the QTL sets), state the rule in the registration, and make both programs use it; never accept a count difference by exception.

## 2026-12-17 — Separating the training locus from QTL evidence removed the QTL features' range (Amendment 51e, v143)
Tried: CALDERA's separation for QTL-built labels: train at a nearby set of the same study with no QTL colocalisation >= 0.8 for any candidate.
Failed: QTL features barely vary at such sets (eQTL h4 sd 0.046 vs 0.30 at test loci). The model cannot learn their weight; xgboost gained nothing (+0.2 [-9.7, 1.5]), logistic collapsed (-14.0).
Rule: before transferring a separation design, check that the training loci keep the test-time range of every feature the model must weigh. Silencing a feature at training loci is safe only if it is also constant at the deployment loci (as coding is at noncoding loci).

### 2026-12-17 — L2G feature matrix: a credible set spans many parts; integer codes as tie-break (Amendment 49, v141)
- What failed: taking the top gene per credible set inside each of the 200 feature-matrix parts gave wrong tops (1.42M of 1.50M sets in 26.12 span several parts); first run stopped. Then genes coded by set-iteration order were used as the last tie-break (not reproducible between runs).
- Fix: keep the best rows per part and choose at the end; break the last tie on the gene id string. An edit for this dropped two variable definitions and crashed a rerun (no output written).
- Rule: never compute a per-group maximum per file of a partitioned table; check group counts against the release total; tie-break on stable ids only.

### 2026-12-17 — Checker weighted genes before splitting fit and test sets (Amendment 55, v147)
- What failed: the separate recomputation set "each gene once" weights over all cohorts, then split into fit (UKB-PPP) and held-out sets; Part 2 values differed from the main code, which weights within each set.
- Also: a multi-string patch aborted on a string that occurred twice, so a self-test first ran old code (caught by checking the patch result).
- Rule: compute weights after every split, inside the set they describe; check that a patch was written before running.

## 2026-12-17 — The cis-pQTL known-truth set is not independent of pQTL features (Amendment 53, v145)
Tried: scoring refits on cis-pQTL signals (truth = encoding gene) with all L2G features, after removing truth genes (and so pQTL labels) from training.
Failed: the truth gene has pQTL colocalisation h4 0.92 against about 0 for other candidates; a logistic model that learned a non-positive pQTL weight fell to 6.8% (without QTL features 66%).
Rule: on pQTL-defined truth loci, report results with the pQTL family removed beside the full model; never read a full-feature contrast there as independent of shared evidence.

### 2026-12-18 — Moving scripts: path expressions built from variables escaped the text rewrite (code reorganisation)
- What failed: rewriting `Path(__file__).resolve().parents[2]` for the new folder depth missed `HERE.parents[2]`, `HERE.parent / "28_v135"`, `f"scripts/{d}"` and `R.parent / "New-Bio-analysis"` / `D.parent.parent / ...`; imports and inputs would have resolved to wrong folders.
- Caught by: a static comparison of every sys.path entry and every `__file__`-based path before and after the move, and by check runs in a copy of the repository whose parent folder differs.
- Rule: after moving code, evaluate the paths in both layouts and rerun in a copy placed elsewhere; never trust a pattern rewrite alone.

### 2026-12-18 — Check runs: copying only the results folders a stage names was not enough; v102 steps exceed 5 GB
- What failed: three checks stopped on missing inputs of other stages (results/ng_v3_ms, v113_l2g_drug, v132_training_cost) read through imported modules; v102_03_B was killed at a 5 GB cap (8 worker processes; logged runs used 14 GB).
- Fix: the check copies all of results/ (copy-on-write where possible); v102_03_B and v102_04_A carry memory_max 14G in the manifest.
- Rule: a sandbox copy must contain every upstream folder, not the ones a static scan finds; record each step's memory cap with the step.

## 2026-12-18 — trial and launch outcomes cannot test QTL-shared consequences
Tried: drug trial stop reasons, launch (Minikel PICCOLO split), Perturb-seq as truth, against QTL-dependent gene picks.
Ruled out: exposure is the limit, not access: 8 of 790 supported clinical pairs are exposed; best ratio 0.2, ceiling 1.3.
Lift only with target nominations resting on raw colocalisation/MR with outcomes, or a liver-cell Perturb-seq (mechanism only).


## 2026-12-18 — EBI FTP drops long HTTP transfers (eQTL Catalogue sumstats)
Tried: one curl of QTD000584.all.tsv.gz (732 MB) over http and https.
Failed: the server closed the connection every 10-40 MB (curl 18/56); about 50 resumed transfers were needed.
Rule: download EBI files with a resume loop (curl -C -) and check size against Content-Length plus gzip -t.

## 2026-12-18 — SMR with the eQTLGen dense BESD: 15 s and 2.2 GB per outcome
Tried: smr --make-besd --chr 19 to cut the eQTLGen BESD per chromosome, to speed up per-assay runs.
Failed: the conversion ran over 4 minutes at 1.7 GB without output and was stopped; each run loads the full 8.9M-SNP index.
Rule: under a 5 GB cap run at most 2 eQTLGen SMR jobs at once and budget about 15 s per outcome.

## 2026-12-18 — Long SMR step killed by a restart (v149 eQTLGen)
Tried: the 3-hour SMR step inside a systemd --scope started from the shell, results written only at the end.
Failed: a restart of the parent shell killed it after 52 minutes; nothing was kept, the step had to start over.
Rule: run multi-hour steps as a detached systemd user service and keep one output file per unit so the step resumes.

## 2026-12-18 — Zenodo draft upload returned HTTP 500 for the two large archives
Tried: zenodo_upload.py --upload of data_redistributable.tar.gz (1.1 GB) and results.tar.gz (2.8 GB) to draft 25375421.
Failed: both PUTs to the bucket returned HTTP 500; the draft held no files. The same script succeeded hours later, all md5 matching.
Rule: treat a bucket 500 as transient; retry once later and check the md5 list before trying another upload route.

## 2026-12-19 — A summary step read run notes that are not deposited (v149)
Tried: rerunning v149_05_summary.py from the public code and the deposited results.
Failed: it tallied SMR messages from data_cache/ (never deposited), so the public rerun lost four numbers.
Rule: a step that summarises run notes also writes the tally to its results folder and reads it from there when notes are absent.

## 2026-12-19 — cS2G gene symbols mapped with the Open Targets 25.12 target table (v152 separate check)
Tried: mapping cS2G (2022) symbols to Ensembl ids by approvedSymbol of Data/ot_25_12/target in the separate recomputation.
Failed: renamed or re-annotated genes (C7orf50 -> CHLSN, C10orf99 -> GPR15LG, CAST moved to a new id) were lost or misassigned; 17 signals got another pick and the replication estimate moved by 0.6 points.
Rule: map cS2G symbols with the gene names of the annotation that built the candidates (GENCODE v38 here), and compare picks with the stored ones before comparing estimates.

## 2026-12-19 — Whole GWAS Catalog files streamed far slower than planned (v153)
Tried: streaming unindexed harmonised files (no .tbi) within a 60 GB budget, in study order, 3 connections.
Failed: this network gave 1.2-2.2 MB/s in total, so 50 GB would take 7-9 h; whole files of secondary studies were dropped mid-run.
Rule: list .tbi files first (most GWAS-SSF files have one) and read windows by HTTP Range; size the whole-file part at about 1.5 MB/s.

## 2026-12-19 — A run script edited while bash was executing it (v153 run_build.sh)
Tried: editing run_build.sh (new step) while a long 'run_build.sh fetch' was still running from it.
Failed: bash reads a script as it goes; after the service ended it hit a syntax error at the shifted offset.
Rule: never edit a shell script that is running; copy it, or put long steps in their own short wrapper.

## 2026-12-19 — The reproduction check read a hex signal id as a number (v158 SUMMARY.md)
Tried: `python -m reproduce check v158_error_map` with Open Targets studyLocusIds (hex) printed in SUMMARY.md.
Failed: compare.py parsed '...24e2980...' as the number 24e2980 (infinite) and failed a byte-identical file (inf vs inf is not 'close').
Rule: keep hex ids out of text files that the check compares as numbers (put them in .tsv/.parquet), or cmp the files before reading a FAIL as a difference.

## 2026-12-19 — `focus munge` (LDSC munge) on cis-pQTL statistics drops the strongest SNPs (v159)
Tried: reading `focus munge` (pyfocus 0.803 bin/focus) before using it on the v149 outcome files; it rebuilds Z from P (not run on them).
Failed: munge removes P = 0 and caps |Z| near 37.5 (P floor 1e-308); 3,194 Sun 2018 and 410 EPIC rows have P = 0 or P < 1e-300, i.e. the lead SNPs of strong cis-pQTLs.
Rule: for strong cis signals write Z = b/se directly and apply munge's other filters in own code; never rebuild Z from P.

## 2026-12-19 — cTWAS killed at the 5 GB cap (v160)
Tried: ctwas 0.6.1 with ncore 2-4, maxSNP 20000 and whole-region LD matrices (up to 10,248 SNPs), all regions in one finemap_regions() call, inside one capped service.
Failed: forked workers and p x p matrices (noLD fine-mapping builds diag(p)) passed 5 GB; the kernel killed the R process and, with it, the whole driver service.
Rule: ncore = 1, maxSNP 6000, fine-map region by region with LD restricted to the rows compute_region_cor() uses, one capped scope per protein and OOMPolicy=continue.

## 2026-12-19 — Sun 2018 Box files are not the data behind the v136 Sun signals (v160)
Tried: genome-wide Sun 2018 z-scores from the authors' Box meta-analysis files at signals fine-mapped from the eQTL Catalogue re-analysis (QTD000584).
Failed: effect sizes and SEs differ (A4GALT lead: p 8e-10 in the Catalogue, best p 7e-5 in the Box file), so some v136 Sun signals are absent from the outcome.
Rule: take signals and outcome z-scores from the same processing, or report per signal whether the outcome reaches p < 5e-8 before scoring a method there.

## 2026-12-19 — Download budget set from a burst rate (v160)
Tried: planning set B (UKB-PPP, 550 MB per protein) for 750-1,050 proteins after the first downloads ran at about 9 MB/s.
Failed: the shared link then gave 0.2-1.5 MB/s (one protein took 35 min); the planned full runs were infeasible within any reasonable time.
Rule: measure throughput over at least an hour of contention before sizing a download-bound test; size from the low end and fix the sample before outcomes.

## 2026-12-19 — Stopping one step of a run script started the next step (v162 run_build.sh)
Tried: `systemctl --user stop` on the running SMR service, then a restart of `run_build.sh disease protein selfcheck` with faster code.
Failed: the old run_build.sh took the stopped service for a finished step and started `protein`, so two steps ran at once (8 SMR processes, limit 4) for about 90 s; outputs were not affected.
Rule: kill the run_build.sh process first, then stop its service, and list the remaining processes before restarting.

## 2026-12-19 — Europe PMC: slow full records, no supplementary files (v167 screen)
Tried: Europe PMC search with resultType=core for 600 queries, and /{PMCID}/supplementaryFiles for open supplements.
Failed: core answers took 30-60 s each (lite 1-6 s); supplementaryFiles answered 503 or 500 on most calls; both hosts stalled connections for minutes.
Rule: search with resultType=lite, take abstracts from NCBI efetch, supplements from the PMC open-access collection (pmc-oa-opendata), timeouts of 45-60 s with retries.

## 2026-12-19 — Licence of two article supplements recorded without checking (Chen 2023, Wang 2024)
Tried: both Nature Genetics supplements were listed as "CC BY 4.0 (article)" and put in the data archive to be redistributed.
Failed: neither article is open access (Crossref, the journal page and the PubMed Central record give text mining only); found by a check before publication, nothing had been published.
Rule: take a licence from the article's Crossref or PMC record, not from free access to the file; repeat the check for every bundled source before a deposit is published.

## 2026-12-20 — A step "training table alone" that also changed the xgboost version (F94, F96)
Tried: comparing the stored L2G 25.12 fits (.venv, xgboost 3.1.2) with stepwise refits toward 26.12 (.venv_xgb341, 3.4.1), and calling the first step the training labels.
Failed: the version alone changes 3.9% of picks; in one version the step is -2.1 instead of -2.5, and only 29 of 72,480 shared rows changed label; found on review, not by the recomputation, which read the same stored scores.
Rule: when models are compared one change at a time, print library versions for every arm, refit the baseline in the same environment, and name what was swapped, not what is thought to matter.

## 2026-12-23 — Gene names read from GTEx study identifiers in a checking script (v172)
Tried: a separate recomputation took the gene of each GTEx eQTL study from the Ensembl number inside its studyId.
Failed: about 30% of the identifiers do not carry it, so 14% of labels differed and the check failed; the main script, which reads geneId from the study table, was right.
Rule: take a gene from the study table's geneId, never from the text of an identifier; when a check fails, look for the defect in the check as well.

## 2026-12-23 — Infinite standard errors in the eQTLGen SMR file (v173)
Tried: Bayes factors from the b and SE columns of an SMR --query output.
Failed: 99 of 2.5 million rows have SE = inf (effects near zero), which gave undefined values in one of two implementations; no result changed once they were left out.
Rule: keep only rows with a finite, positive standard error before computing Bayes factors, and treat a runtime warning as a failed check until it is explained.

## 2026-12-23 — Rates of one sample printed with the size of another (F62, F65)
Tried: the replication error and repeat rates were copied from the first analysis file of the stage (2,255 signals) while the text gave the final sample (2,221 signals after two exclusions).
Failed: found on review (33.9% and 64.2% instead of 33.2% and 63.1%); the number check passed because each number did match a stored file.
Rule: after an exclusion, recompute every rate of that sample in the corrected file and point the manuscript to that file only; the number check must compare the sample size stored next to a rate with the one in the sentence.

## 2026-12-23 — A ratio with a denominator near zero as a headline (F61, F78)
Tried: "about four times the true gain" and "three quarters of the gain is overstatement" as lead sentences.
Failed: the interval of the ratio runs from below zero to above 20, and it is 1.5 when loci without an answer earn no credit; the difference is the same under both rules (+3.3 and +3.5 points).
Rule: headline the difference with its interval; use a ratio only when the interval of its denominator is far from zero, and check every lead sentence under the other scoring rule.

## 2026-12-23 — Two files of a Zenodo edit removed at the same moment
Tried: two threads each replaced one large file (remove the old copy, then upload) in the edit of the published record.
Failed: one removal was refused (HTTP 400), its upload of 1.1 GB then could not be committed (HTTP 404) and had to be repeated on a slow line; nothing public changed.
Rule: remove the old copies one after the other before any upload starts, and compare every md5 before publishing (code/publishing/zenodo_upload.py --replace).
