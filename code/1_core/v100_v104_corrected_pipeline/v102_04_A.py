"""v102_04 — A: published pre-trained raters vs nearest gene, paired top-1 on labelled loci excluded from each
rater's training (Amendment 6). Raters available on the v101/v102 universe: OT L2G 25.12 top gene; cS2G top gene
(sum over credible-set variants of PIP x cS2G score, hg19 liftover). FLAMES and genome-wide Weeks PoPS could not be
obtained for this universe (deviations recorded in Amendment 6). L2G exclusions: label sources ClinGen and ChEMBL dropped
entirely (they feed the gentropy effector gene list), and loci whose labelled gene is an OT gold-standard gene (2019/2023,
any confidence), a ClinGen Moderate+ gene, or a ChEMBL approved target. cS2G: no exclusion (fitted on critical gene sets,
not locus labels). d = correct(rater) - correct(nearest TSS gene), ties fractional; gene-cluster bootstrap (2,000).
Writes results/v102/A.json

Reproduction (see reproduce/manifest.yaml):
  Result: results/v102/ (F10, F11, F25, F29, F30); amendments named in its code: Amendment 7, Amendment 6, Amendment 17, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_04_A.py  (logged runtime 63 s, logs/A21/v102_04_A.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v102_04_A.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
import v102_lib as V  # noqa: E402
from v102_03_B import load  # noqa: E402
from v101_01_coverage import load_sources, trait_relation, pds, OTL  # noqa: E402

OUT = D.REPO / "results" / "v102"
N_BOOT = 2000
SEED = 20261212


def contaminated_genes():
    g = set()
    for f in ("gwas_gold_standards.191108.jsonl", "otg_gs_230511.json"):
        for l in open(D.REPO / "Data/ot_gold_standards" / f):
            if l.strip():
                g.add(json.loads(l)["gold_standard_info"]["gene_id"])
    cg = pds(OTL / "evidence_clingen", ["targetId", "confidence"])
    g |= set(cg[cg.confidence.isin(["Moderate", "Strong", "Definitive"])].targetId)
    _, _, chembl_f, _ = load_sources(trait_relation())
    return g, chembl_f


def paired(rows):
    """rows: DataFrame with d, genes(list). Returns est, CI."""
    d = rows.d.to_numpy(float)
    cl = V.gene_clusters(rows.genes.tolist())
    bs = [np.sum(m * d) / np.sum(m) for m in V.boot_multiplicities(cl, N_BOOT, SEED)]
    return {"n": int(len(d)), "n_clusters": int(len(np.unique(cl))), "rater_acc": round(float(rows.y_r.mean()), 4),
            "nearest_acc": round(float(rows.y_n.mean()), 4), "diff_pp": round(100 * float(d.mean()), 2),
            "ci95_pp": [round(100 * float(np.percentile(bs, 2.5)), 2), round(100 * float(np.percentile(bs, 97.5)), 2)]}


def main():
    gs_genes, chembl_f = contaminated_genes()
    # ChEMBL approved targets of any indication
    import sqlite3
    from v101_01_coverage import CHEMBL
    con = sqlite3.connect(f"file:{CHEMBL}?mode=ro", uri=True)
    acc = {r[0] for r in con.execute("""SELECT DISTINCT cs.accession FROM drug_indication di JOIN molecule_hierarchy mh ON mh.molregno=di.molregno
        JOIN drug_mechanism dm ON dm.molregno=mh.parent_molregno OR dm.molregno=di.molregno JOIN target_components tc ON tc.tid=dm.tid
        JOIN component_sequences cs ON cs.component_id=tc.component_id WHERE di.max_phase_for_ind=4""")}
    tg = pds(OTL / "target", ["id", "proteinIds"])
    chembl_genes = {r.id for r in tg.itertuples(index=False) for p in (r.proteinIds if r.proteinIds is not None else []) if p["id"] in acc}
    contam = gs_genes | chembl_genes
    res = {"l2g_contaminated_genes": len(contam), "n_boot": N_BOOT}
    for u in ("UKB", "FinnGen"):
        L = load(u)
        cp = pd.read_parquet(OUT / f"cs2g_picks_{u}.parquet")  # Amendment 7 D1: rsID/Affx-keyed cS2G rows included
        if not np.array_equal(cp.locus.to_numpy(), L.locus.to_numpy()):
            raise RuntimeError("cs2g picks misaligned")
        L["cs2g_top"] = [list(x) for x in cp.cs2g_top]
        stacked = {"l2g_top": [], "cs2g_top": []}
        res[u] = {}
        for m in ("l2g_top", "cs2g_top"):
            res[u][m] = {}
            for s in V.SOURCES:
                if m == "l2g_top" and s in ("clingen", "chembl"):
                    res[u][m][s] = {"excluded": "source feeds L2G effector gene list"}; continue
                called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]
                yr = V.correctness(L[m], called); yn = V.correctness(L["nearest1"], called)
                ok = ~np.isnan(yr) & ~np.isnan(yn)
                if m == "l2g_top":
                    ok &= np.array([c not in contam if c is not None else False for c in called])
                rows = pd.DataFrame({"d": (yr - yn)[ok], "y_r": yr[ok], "y_n": yn[ok],
                                     "genes": [list({called[i]} | set(L.nearest1.iat[i]) | set(L[m].iat[i])) for i in np.nonzero(ok)[0]]})
                stacked[m].append(rows.assign(source=s))  # Amendment 7 D4: every eligible pair enters the registered pool
                if ok.sum() < 10:
                    res[u][m][s] = {"n": int(ok.sum()), "note": "n < 10: no per-source estimate; pairs included in POOLED"}; continue
                res[u][m][s] = paired(rows)
            if stacked[m]:
                allr = pd.concat(stacked[m], ignore_index=True)
                pr = paired(allr)
                pr["decision"] = "rater better" if pr["ci95_pp"][0] > 0 else "nearest better" if pr["ci95_pp"][1] < 0 else "no difference shown"
                res[u][m]["POOLED"] = pr
                small = [k for k, v in res[u][m].items() if isinstance(v, dict) and v.get("note", "").startswith("n < 10")]
                if small:
                    sn = paired(allr[~allr.source.isin(small)])
                    sn["note"] = f"SENSITIVITY (pre-Amendment-7 behaviour): pooled without sources with n < 10 ({', '.join(small)})"
                    res[u][m]["POOLED_sens_drop_small"] = sn
                nc = allr[~allr.source.isin(["coding_own", "coding_ind"])]
                if len(nc) >= 10:
                    pn = paired(nc)
                    pn["decision"] = "rater better" if pn["ci95_pp"][0] > 0 else "nearest better" if pn["ci95_pp"][1] < 0 else "no difference shown"
                    pn["note"] = ("POST-HOC (not registered): pooled excluding coding_own and coding_ind label sources, because L2G uses "
                                  "coding-variant (VEP) features that also define those labels")
                    res[u][m]["POOLED_POSTHOC_excl_coding"] = pn
        print(u, json.dumps({m: res[u][m].get("POOLED") for m in ("l2g_top", "cs2g_top")}), flush=True)
    json.dump(res, open(OUT / "A.json", "w"), indent=1)


if __name__ == "__main__":
    main()
