"""v107_03 — independent recomputation (separate code; no import of v107_01/v102_lib) of the M primary pooled point
estimates (UKB and FinnGen): identical-row panel, L2G exclusions, fractional ties; plus the post-hoc G values from the
B JSON. Exact agreement required. Writes results/v107/verify.json; exit 1 on failure.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v107/ (F6, F7, F10); amendments named in its code: Amendment 14.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v107_03_verify.py  (logged runtime 55 s, logs/A21/v107_03_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v107_03_verify.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
from v102_04_A import contaminated_genes  # noqa: E402  (gold-standard/ClinGen list only; ChEMBL part recomputed below)

REPO = Path(__file__).resolve().parents[3]
S = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri"]


def frac(pick, c):
    pick = list(pick) if pick is not None else []
    return (1 / len(pick)) if c in pick else 0.0


def main():
    fails, res = [], {}
    M = json.load(open(REPO / "results/v107/matched.json"))
    contam_n = M["l2g_excluded_genes"]
    gs, _ = contaminated_genes()
    import sqlite3
    from v101_01_coverage import CHEMBL, OTL, pds
    con = sqlite3.connect(f"file:{CHEMBL}?mode=ro", uri=True)
    acc = {r[0] for r in con.execute("""SELECT DISTINCT cs.accession FROM drug_indication di JOIN molecule_hierarchy mh ON mh.molregno=di.molregno
        JOIN drug_mechanism dm ON dm.molregno=mh.parent_molregno OR dm.molregno=di.molregno JOIN target_components tc ON tc.tid=dm.tid
        JOIN component_sequences cs ON cs.component_id=tc.component_id WHERE di.max_phase_for_ind=4""")}
    tg = pds(OTL / "target", ["id", "proteinIds"])
    contam = gs | {r.id for r in tg.itertuples(index=False) for p in (r.proteinIds if r.proteinIds is not None else []) if p["id"] in acc}
    if len(contam) != contam_n:
        fails.append("exclusion set size differs")
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet")
        co = pd.read_parquet(REPO / f"results/v102/coloc_calls_{u}.parquet")
        L = L.merge(co, on="studyLocusId", how="left")
        L["call_pqtl_coloc"] = L.call_pqtl_coloc.apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
        L["cs2g"] = list(pd.read_parquet(REPO / f"results/v102/cs2g_picks_{u}.parquet").cs2g_top)
        acc_ = {"TSS": [], "body": [], "L2G": [], "cS2G": []}
        for s in S:
            for c, a, b, l, k in zip(L[f"call_{s}"], L.nearest1, L.nearest_body, L.l2g_top, L.cs2g):
                if len(c) != 1 or c[0] in contam or min(len(a), len(b), len(l), len(k)) == 0:
                    continue
                for nm, pk in (("TSS", a), ("body", b), ("L2G", l), ("cS2G", k)):
                    acc_[nm].append(frac(pk, c[0]))
        m = {k: float(np.mean(v)) for k, v in acc_.items()}
        p = M[u]["primary_with_L2G_exclusions"]["POOLED"]
        res[u] = {"n_indep": len(acc_["TSS"]), "n_pipeline": p["n"], "top1_indep": {k: round(v, 4) for k, v in m.items()}, "top1_pipeline": p["top1"]}
        if len(acc_["TSS"]) != p["n"] or any(abs(round(m[k], 4) - p["top1"][k]) > 1e-4 for k in m):
            fails.append(f"M {u} differs")
    G = json.load(open(REPO / "results/v107/gamma.json"))
    B = json.load(open(REPO / "results/v102/B_UKB.json"))
    q = B["pooled_nearest1"]["ipw"]["pooled"]
    res["G_pooled_indep"] = round(2 * q / (1 - q), 3); res["G_pooled_pipeline"] = G["UKB"]["POOLED_inverse_variance"]["G_at_point"]
    if res["G_pooled_indep"] != res["G_pooled_pipeline"]:
        fails.append("G differs")
    res["failures"] = fails; res["all_pass"] = not fails
    json.dump(res, open(REPO / "results/v107/verify.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
