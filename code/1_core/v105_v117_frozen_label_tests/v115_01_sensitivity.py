"""v115_01 — Amendment 21 labelled SENSITIVITIES (no registered decision): B (nearest gene, IPW), M (methods vs gene body on
identical rows) and the same-locus contrast P0b, each with one label column swapped:
  coding_ind_same_study  independent-set coding from the lead's own study only
  crispri_blood          K562 CRISPRi at loci of blood-cell traits only
Code, seeds and bootstraps are those of v102_03, v107_01 and v108_01. Writes results/v115_freeze/sensitivity.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v115_freeze/ (F2, F7, F22); amendments named in its code: Amendment 21.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v115_01_sensitivity.py  (logged runtime 3 min, logs/A21/v115_01.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v115_01_sensitivity.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"), str(Path(__file__).resolve().parent)]
import v102_03_B as B  # noqa: E402
import v107_01_matched as M  # noqa: E402
import v108_01_analyses as P  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SWAP = {"coding_ind_same_study": ("coding_ind", "sens_coding_ind_same_study"), "crispri_blood": ("crispri", "sens_crispri_blood")}


def swap(L, name):
    s, c = SWAP[name]; L = L.copy(); L[f"call_{s}"] = L[c].map(list); return L


def main():
    contam = M.contam_set(); out = {}; real = M.build
    for name, (s, _) in SWAP.items():
        out[name] = {}
        for u in ("UKB", "FinnGen"):
            r, *_ = B.analyse_frame(swap(B.load(u), name), u); e = r["sources"][s]; p = r["pooled_nearest1"]["ipw"]
            a = M.analyse(M.rows_for(swap(real(u, M.RATERS), name), M.RATERS, contam, True), M.RATERS, M.CONTRASTS)
            P.build = lambda v, raters: swap(real(v, raters), name)  # noqa: B023
            z = P.p0b(u, contam)["primary"]
            out[name][u] = {"B": {"n_single_call": e["n_single_call"], "nearest1_raw": e.get("nearest1_raw"), "nearest1_ipw": e.get("nearest1_ipw"), "eligible": s in r["eligible_sources"],
                                  "pooled_ipw": p["pooled"], "pooled_ci95": p["pooled_ci95"], "heterogeneity_P": p["Q_p"]},
                            "M": {g: {k: a[g][k] for k in ("n", "n_clusters", "L2G-body", "cS2G-body", "L2G-TSS", "cS2G-TSS", "body-TSS")} for g in ("POOLED", s) if g in a}, "P0b": z}
    json.dump(out, open(REPO / "results/v115_freeze/sensitivity.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
