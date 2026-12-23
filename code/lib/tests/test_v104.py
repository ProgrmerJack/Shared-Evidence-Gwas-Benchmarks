"""Boundary and wrong-input tests for code/1_core/v100_v104_corrected_pipeline/v104_lib.py (Amendment 8). Run: python test_v104.py

Reproduction (see reproduce/manifest.yaml):
  Result: shared helpers (splits, statistics, tests), imported by the stages.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Former path: scripts/lib/tests/test_v104.py
End of reproduction notes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
import v104_lib as E  # noqa: E402


def raises(f, *a, **k):
    try:
        f(*a, **k)
    except ValueError:
        return True
    return False


def main():
    # Katz RS on Minikel Table S5 'All OTG' counts reproduces the published value and CI
    est, lo, hi = E.katz_rs(127, 484, 1392, 12538)
    assert abs(est - 2.3634552816566927) < 1e-12 and abs(lo - 2.019315397200583) < 1e-9 and abs(hi - 2.7662448749386996) < 1e-9
    assert raises(E.katz_rs, 1, 0, 1, 10)
    assert np.isnan(E.katz_rs(0, 10, 5, 10)[0])
    # correction: a = 1 is the identity; RS_obs = 1 stays 1; linear model RS_obs = a R + 1 - a inverts exactly
    assert abs(E.rs_true(2.5, 1.0) - 2.5) < 1e-12
    assert abs(E.rs_true(1.0, 0.4) - 1.0) < 1e-12
    for a, R in ((0.5, 3.0), (0.8, 1.7), (0.3, 5.0)):
        assert abs(E.rs_true(a * R + 1 - a, a) - R) < 1e-12
        for c in (0.0, 0.01, 0.05):  # contamination: forward model then inverse
            obs = (a * R + 1 - a) / ((1 - c) + c * R)
            assert abs(E.rs_true(obs, a, c) - R) < 1e-10
    assert abs(E.rs_true(2.0, 0.6, 0.0) - E.rs_true(2.0, 0.6)) < 1e-15
    assert raises(E.rs_true, 2.0, 0.0) and raises(E.rs_true, 2.0, 1.2) and raises(E.rs_true, 2.0, 0.5, 1.0)
    assert raises(E.rs_true, 3.0, 0.1, 0.05)  # a <= c * RS_obs -> undefined
    # vectorised
    v = E.rs_true(np.array([2.0, 3.0]), np.array([0.5, 0.5]))
    assert np.allclose(v, [3.0, 5.0])
    # rs_counts with multiplicities
    gs = np.array([1, 1, 0, 0, 0], bool); ic = np.array([1, 1, 1, 1, 0], bool); la = np.array([1, 0, 1, 0, 1], bool)
    assert E.rs_counts(gs, ic, la) == (1.0, 2.0, 1.0, 2.0)
    assert E.rs_counts(gs, ic, la, mult=np.array([2, 0, 1, 1, 5])) == (2.0, 2.0, 1.0, 2.0)
    assert raises(E.rs_counts, gs, ic[:3], la)
    # tau: uniform expression -> 0; single-tissue expression -> 1; not expressed -> NaN; NaN input -> error
    assert abs(E.tau([10] * 5)) < 1e-12
    assert abs(E.tau([100, 0, 0, 0]) - 1.0) < 1e-12
    assert np.isnan(E.tau([0.5, 0.2, 0.1]))
    assert raises(E.tau, [1, np.nan, 3]) and raises(E.tau, [5])
    # Wald equality: equal estimates -> W = 0, p = 1; GLS weights sum to 1 and equal for identical variances
    W, df, p = E.wald_equal([2, 2, 2], np.eye(3))
    assert W == 0 and df == 2 and abs(p - 1) < 1e-12
    W, df, p = E.wald_equal([0, 3], np.eye(2) * 0.5)
    assert abs(W - 9.0) < 1e-12 and p < 0.01
    assert np.allclose(E.gls_weights(np.eye(3)), 1 / 3)
    assert raises(E.wald_equal, [1], np.eye(1)) and raises(E.wald_equal, [1, 2], np.eye(3))
    # T-I universe keeps the highest phase for duplicated pp rows and drops indications without genetic insight
    pp = pd.DataFrame({"ti_uid": ["G-D1", "G-D1", "H-D2", "K-D1"], "gene": ["G", "G", "H", "K"], "indication_mesh_id": ["D1", "D1", "D2", "D1"],
                       "ccat": ["Phase II", "Launched", "Phase I", "Other"],
                       "succ_1_2": [True, True, False, None], "succ_2_3": [None, True, None, None], "succ_3_a": [None, True, None, None]})
    indic = pd.DataFrame({"indication_mesh_id": ["D1", "D2"], "genetic_insight": ["gwas", "none"]})
    T = E.ti_universe(pp, indic)
    assert list(T.ti_uid) == ["G-D1"] and bool(T.launched.iat[0]) and bool(T.in_clinic.iat[0])
    # matching edge cases (v104_02.match): study absent, no p match, AF mismatch, AF missing on either side, ambiguous, unique
    import v104_02_e1_remap as R
    cs = pd.DataFrame({"studyLocusId": ["a", "b", "c", "d"], "studyId": ["S1", "S1", "S2", "S2"], "pValueMantissa": [1.0, 5.0, 2.0, 2.05],
                       "pValueExponent": [-10, -9, -8, -8], "lead_af": [0.30, np.nan, 0.10, 0.50]})
    L = pd.DataFrame({"study": ["S9", "S1", "S1", "S1", "S1", "S2", "S2"],
                      "pval": [1e-10, 3e-12, 1e-10, 1e-10, 5e-9, 2e-8, 2e-8],
                      "af": [0.3, 0.3, 0.30, 0.45, 0.9, np.nan, 0.10]})
    out, why = R.match(L, cs)
    assert out == [None, None, "a", None, "b", None, "c"], out
    assert why == {"study_absent": 1, "no_p_match": 1, "af_mismatch": 1, "ambiguous": 1, "matched": 3}, why
    print("ALL_OK")


if __name__ == "__main__":
    main()
