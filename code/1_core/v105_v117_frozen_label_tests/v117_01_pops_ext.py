"""v117_01 — the registered comparisons that add PoPS, run only if the P1 validation gate passed (results/v106/p1.json):
  M2   (Amendment 14) v107_01 panel, UKB, on loci with a trait-matched PoPS, PoPS as a fifth rater, L2G exclusions applied to all;
  P0b  (Amendment 15) same-locus label contrast D on loci where PoPS also has a pick, for L2G, cS2G and PoPS;
  P1b  (Amendment 15) held-out CRISPR labels with PoPS as a fifth rater.
Seeds and code are those of v107_01 and v108_01. results/v107 and results/v108 are not written. The P0b code must first reproduce
the stored result without PoPS. Writes results/v117_pops/ext.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v117_pops/ (F24); amendments named in its code: Amendment 14, Amendment 15, Amendment 9.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v117_01_pops_ext.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v117_01_pops_ext.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"), str(Path(__file__).resolve().parent)]
import v102_lib as V  # noqa: E402
import v107_01_matched as M  # noqa: E402
import v108_01_analyses as P  # noqa: E402
from v106_05_p1_eval import pops_top  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
R5 = dict(M.RATERS, PoPS="pops_top")
EXTRA = [("PoPS", "body"), ("PoPS", "TSS"), ("L2G", "PoPS"), ("cS2G", "PoPS")]
real_build, real_analyse = M.build, M.analyse


def build5(u, raters):
    L = real_build(u, M.RATERS); t, _ = pops_top(L.assign(candidates=L.candidates.map(list)))
    L["pops_top"] = [x if x is not None else [] for x in t]; L["has_pops"] = [x is not None for x in t]; return L


def p0b(L, raters, methods, contam, excl):
    one = {s: (L[f"call_{s}"].str.len() == 1).to_numpy() for s in P.S}; picks = np.all([L[c].str.len().to_numpy() > 0 for c in raters.values()], axis=0)
    use = one["pqtl_coloc"] & np.any([one[s] for s in P.INDEP], axis=0) & picks; rows = []
    y = lambda c, g: (1 / len(c)) if g in c else 0.0  # noqa: E731
    for i in np.nonzero(use)[0]:
        q = L.call_pqtl_coloc.iat[i][0]; ind = [L[f"call_{s}"].iat[i][0] for s in P.INDEP if one[s][i]]
        if excl and any(g in contam for g in [q] + ind):
            continue
        pk = {k: L[c].iat[i] for k, c in raters.items()}; r = {"genes": sorted({q, *ind}.union(*map(set, pk.values())))}
        for m in methods:
            r[m + "_q"] = y(pk[m], q) - y(pk["body"], q); r[m + "_i"] = np.mean([y(pk[m], g) - y(pk["body"], g) for g in ind]); r[m] = r[m + "_q"] - r[m + "_i"]
        rows.append(r)
    R = pd.DataFrame(rows); out = {"n": len(R)}
    if len(R) >= 10:
        for j, m in enumerate(methods):
            ci = P.boot_ci(R[m].to_numpy(float), R.genes.tolist(), 20261222 + j)
            out[m] = {"D_pp": round(100 * R[m].mean(), 2), "ci95_pp": ci, "minus_body_vs_pqtl_label_pp": round(100 * R[m + "_q"].mean(), 2), "minus_body_vs_independent_label_pp": round(100 * R[m + "_i"].mean(), 2),
                      "decision": "advantage depends on the label source" if ci[0] > 0 or ci[1] < 0 else "difference not shown"}
    return out


def main():
    if not json.load(open(REPO / "results/v106/p1.json"))["validation"]["passes"]:
        raise SystemExit("validation gate not passed: nothing is computed")
    contam = M.contam_set(); L = build5("UKB", None); res = {}
    chk = p0b(L, M.RATERS, ["L2G", "cS2G"], contam, False); ref = json.load(open(REPO / "results/v108/analyses.json"))["P0b"]["UKB"]["primary"]
    if any(chk[m][k] != ref[m][k] for m in ("L2G", "cS2G") for k in ("D_pp", "ci95_pp")) or chk["n"] != ref["n"]:
        raise RuntimeError("stored P0b not reproduced")
    rows = M.rows_for(L, R5, contam, True); a = real_analyse(rows, R5, M.CONTRASTS + EXTRA); nc = rows[~rows.source.isin(["coding_own", "coding_ind"])]
    if len(nc) >= 10:
        a["POOLED_POSTHOC_excl_coding"] = real_analyse(nc.assign(source="x"), R5, M.CONTRASTS + EXTRA)["POOLED"]
    a["decision"] = {m: M.decide(a["POOLED"], m) for m in ("L2G", "cS2G", "PoPS")}; res["M2"] = a
    res["P0b"] = {"primary": p0b(L, R5, ["L2G", "cS2G", "PoPS"], contam, False), "sensitivity_L2G_exclusions": p0b(L, R5, ["L2G", "cS2G", "PoPS"], contam, True)}
    P.RATERS, P.build = R5, build5; P.analyse = lambda R, r, c: real_analyse(R, r, c + EXTRA[:2])
    b = P.p1b(contam)["UKB"]
    for x in b.values():
        if "PoPS-body" in x:
            x["decision"]["PoPS"] = M.decide(x, "PoPS")
    res["P1b"] = b
    json.dump(res, open(REPO / "results/v117_pops/ext.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
