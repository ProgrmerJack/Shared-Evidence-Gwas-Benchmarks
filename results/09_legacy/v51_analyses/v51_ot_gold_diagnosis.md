# OT Gold Standard 8-Symbol Diagnosis

## Search Results

Searched for Open Targets gold standard files in:
- `C:\Users\Jack0\Flames-Analysis\Data`
- `C:\Users\Jack0\Flames-Analysis\results`

**Patterns searched:**
- `**/ot_curated*.tsv/csv`
- `**/gold_standard*.tsv/csv`  
- `**/open_targets*gold*.tsv`
- `**/rare_variant*.tsv`

**Files found:** 0

## Issue

The manuscript states: "OT curated gold standards comprises only 8 unique gene symbols."

This is anomalously low for the Open Targets Platform, which typically catalogs
hundreds of gene-trait associations from rare-variant burden tests.

## Possible Explanations

1. **File location:** Gold standard file may be in an external/unmounted directory
2. **Restrictive matching:** Locus proximity or trait filtering too aggressive
3. **Benchmark subset:** "8 symbols" may be intersection with specific benchmark subset
4. **Naming convention:** File named differently than standard conventions

## Recommendation

**For manuscript revision:**
- Clarify the provenance and construction of the "8-symbol OT curated set"
- If 8 is accurate after proper matching, explain WHY in Methods
- If 8 is a matching artifact, re-run with corrected logic and update Results

**For next analysis iteration:**
- Locate the actual gold standard file
- Inspect matching code (likely in benchmark construction scripts)
- Re-run ensemble vs distance comparison on full OT curated set

## Status

`file_not_found`

Without the actual file, we cannot verify the 8-symbol count or re-run the analysis.
