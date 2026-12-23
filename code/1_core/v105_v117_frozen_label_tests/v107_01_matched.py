"""v107_01 — M (Amendment 14): methods vs both distance baselines on identical rows. Panel M1: single-call loci where
nearest TSS, nearest gene body, L2G 25.12 top and cS2G top all have a pick; primary set applies the L2G training
exclusions to all methods (ClinGen/ChEMBL sources dropped; called gene not an OT gold-standard / ClinGen Moderate+ /
ChEMBL approved-target gene); sensitivity: no exclusions. Fractional ties. Contrasts L2G-body, cS2G-body, L2G-TSS,
cS2G-TSS, body-TSS, L2G-cS2G, pooled (stacked) and per source; joint gene-cluster bootstrap (2,000, seed 20261221).
Panel M2 (+PoPS) only if results/v106/p1.json reports a passed validation gate ("--with-pops").
Writes results/v107/matched.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v107/ (F6, F7, F10); amendments named in its code: Amendment 14.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v107_01_matched.py  (logged runtime 59 s, logs/A21/v107_01.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v107_01_matched.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
import v102_lib as V  # noqa: E402
from v102_03_B import load  # noqa: E402
from v102_04_A import contaminated_genes  # noqa: E402
from v101_01_coverage import CHEMBL, OTL, pds  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v107"
N_BOOT, SEED = 2000, 20261221
RATERS = {"TSS": "nearest1", "body": "nearest_body", "L2G": "l2g_top", "cS2G": "cs2g_top"}
CONTRASTS = [("L2G", "body"), ("cS2G", "body"), ("L2G", "TSS"), ("cS2G", "TSS"), ("body", "TSS"), ("L2G", "cS2G")]
CIRC = {"coding_own": "shares VEP/exon evidence with L2G and cS2G; variant lies inside the called gene (favours gene-body distance)",
        "coding_ind": "shares coding-variant (VEP/exon) evidence with L2G and cS2G", "pqtl_coloc": "shares colocalisation features with L2G",
        "burden": "no shared feature known", "crispri": "no shared feature known", "clingen": "feeds the L2G gold standard",
        "chembl": "feeds the L2G gold standard"}


def contam_set():
    gs, _ = contaminated_genes()
    con = sqlite3.connect(f"file:{CHEMBL}?mode=ro", uri=True)
    acc = {r[0] for r in con.execute("""SELECT DISTINCT cs.accession FROM drug_indication di JOIN molecule_hierarchy mh ON mh.molregno=di.molregno
        JOIN drug_mechanism dm ON dm.molregno=mh.parent_molregno OR dm.molregno=di.molregno JOIN target_components tc ON tc.tid=dm.tid
        JOIN component_sequences cs ON cs.component_id=tc.component_id WHERE di.max_phase_for_ind=4""")}
    tg = pds(OTL / "target", ["id", "proteinIds"])
    return gs | {r.id for r in tg.itertuples(index=False) for p in (r.proteinIds if r.proteinIds is not None else []) if p["id"] in acc}


def build(u, raters, extra=None):
    L = load(u)
    cp = pd.read_parquet(REPO / f"results/v102/cs2g_picks_{u}.parquet")
    if not np.array_equal(cp.locus.to_numpy(), L.locus.to_numpy()):
        raise RuntimeError("cs2g picks misaligned")
    L["cs2g_top"] = [list(x) for x in cp.cs2g_top]
    if extra is not None:
        L = extra(L)
    return L


def rows_for(L, raters, contam, exclude):
    recs = []
    for s in V.SOURCES:
        if exclude and s in ("clingen", "chembl"):
            continue
        called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]
        ys = {k: V.correctness(L[col], called) for k, col in raters.items()}
        ok = np.all(np.column_stack([~np.isnan(y) for y in ys.values()]), axis=1)
        if exclude:
            ok &= np.array([c not in contam if c is not None else False for c in called])
        for i in np.nonzero(ok)[0]:
            genes = {called[i]} | set().union(*[set(L[col].iat[i]) for col in raters.values()])
            recs.append({"source": s, **{k: ys[k][i] for k in raters}, "genes": sorted(genes)})  # sorted: clusters independent of PYTHONHASHSEED
    return pd.DataFrame(recs)


def analyse(R, raters, contrasts):
    out = {}
    groups = {"POOLED": R, **{s: R[R.source == s] for s in R.source.unique()}}
    for g, sub in groups.items():
        if len(sub) < (1 if g == "POOLED" else 10):
            continue
        cl = V.gene_clusters(sub.genes.tolist())
        M = sub[list(raters)].to_numpy(float)
        reps = np.array([(m[:, None] * M).sum(0) / m.sum() for m in V.boot_multiplicities(cl, N_BOOT, SEED)])
        acc = M.mean(0)
        e = {"n": int(len(sub)), "n_clusters": int(len(np.unique(cl))), "top1": {k: round(float(acc[j]), 4) for j, k in enumerate(raters)},
             "ranking": [k for _, k in sorted(((-acc[j], k) for j, k in enumerate(raters)))],
             "ranking_ties": sorted({k for j, k in enumerate(raters) for jj, kk in enumerate(raters) if j != jj and abs(acc[j] - acc[jj]) < 5e-5})}
        for a, b in contrasts:
            ja, jb = list(raters).index(a), list(raters).index(b)
            d = reps[:, ja] - reps[:, jb]
            e[f"{a}-{b}"] = {"diff_pp": round(100 * float(acc[ja] - acc[jb]), 2),
                             "ci95_pp": [round(100 * float(np.percentile(d, 2.5)), 2), round(100 * float(np.percentile(d, 97.5)), 2)]}
        if g != "POOLED":
            e["circularity"] = CIRC.get(g, "")
        out[g] = e
    return out


def decide(p, m):
    vb, vt = p[f"{m}-body"]["ci95_pp"], p[f"{m}-TSS"]["ci95_pp"]
    word = "beats both baselines" if (vb[0] > 0 and vt[0] > 0) else ("beats TSS only" if vt[0] > 0 else "beats neither")
    if vb[1] < 0:
        word += "; below gene body"
    return word


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    contam = contam_set()
    res = {"n_boot": N_BOOT, "l2g_excluded_genes": len(contam)}
    with_pops = "--with-pops" in sys.argv
    for u in ("UKB", "FinnGen"):
        L = build(u, RATERS)
        res[u] = {}
        for nm, excl in (("primary_with_L2G_exclusions", True), ("sensitivity_no_exclusions", False)):
            R = rows_for(L, RATERS, contam, excl)
            a = analyse(R, RATERS, CONTRASTS)
            nc = R[~R.source.isin(["coding_own", "coding_ind"])]
            if len(nc) >= 10:
                a["POOLED_POSTHOC_excl_coding"] = analyse(nc.assign(source="x"), RATERS, CONTRASTS)["POOLED"]
            a["decision"] = {m: decide(a["POOLED"], m) for m in ("L2G", "cS2G")}
            res[u][nm] = a
        if with_pops and u == "UKB":
            p1 = json.load(open(REPO / "results/v106/p1.json"))
            if p1.get("validation", {}).get("passes"):
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                from v106_05_p1_eval import pops_top
                L["pops_top"], _ = pops_top(L.assign(candidates=L.candidates.apply(list)))
                L["pops_top"] = L.pops_top.apply(lambda x: x if x is not None else [])
                r2 = dict(RATERS, PoPS="pops_top")
                c2 = CONTRASTS + [("PoPS", "body"), ("PoPS", "TSS"), ("L2G", "PoPS"), ("cS2G", "PoPS")]
                R2 = rows_for(L, r2, contam, True)
                a2 = analyse(R2, r2, c2)
                a2["decision"] = {m: decide(a2["POOLED"], m) for m in ("L2G", "cS2G", "PoPS")}
                res[u]["M2_with_pops_primary"] = a2
    res["primary_decision_UKB"] = res["UKB"]["primary_with_L2G_exclusions"]["decision"]
    json.dump(res, open(OUT / "matched.json", "w"), indent=1, default=float)
    p = res["UKB"]["primary_with_L2G_exclusions"]["POOLED"]
    print(json.dumps({"decision": res["primary_decision_UKB"], "pooled": p}, indent=1))


if __name__ == "__main__":
    main()
