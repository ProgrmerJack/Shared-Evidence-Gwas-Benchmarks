"""v108_01 — Amendment 15 analyses. P0b: identical-locus label comparison on loci labelled by >= 2 sources; P1a: TSS-vs-body
decomposition by lead-position stratum on the M1 UKB primary rows; P1b: ENCODE-rE2G held-out CRISPR benchmark. Fractional
ties; gene-cluster bootstraps (gene lists sorted). Writes results/v108/analyses.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v108/ (F2, F6, F13); amendments named in its code: Amendment 15.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v108_01_analyses.py  (logged runtime 112 s, logs/A21/v108_01.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v108_01_analyses.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v102_lib as V  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v107_01_matched import RATERS, analyse, build, contam_set, decide  # noqa: E402
from v108_00_counts import cs_vars  # noqa: E402
from v102_03_B import load  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v108"
S = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"]
INDEP = ["coding_ind", "burden", "crispri"]
N_BOOT = 2000


def boot_ci(vals, genes, seed):
    cl = V.gene_clusters(genes)
    bs = [np.sum(m * vals) / np.sum(m) for m in V.boot_multiplicities(cl, N_BOOT, seed)]
    return [round(100 * float(np.percentile(bs, 2.5)), 2), round(100 * float(np.percentile(bs, 97.5)), 2)]


def p0b(u, contam):
    L = build(u, RATERS)
    one = {s: (L[f"call_{s}"].str.len() == 1).to_numpy() for s in S}
    picks = np.all(np.column_stack([L[c].str.len().to_numpy() > 0 for c in RATERS.values()]), axis=1)
    m2 = (np.sum(np.column_stack(list(one.values())), axis=1) >= 2) & picks
    idx = np.nonzero(m2)[0]
    cor = {}
    for s in S:
        called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]
        cor[s] = {k: V.correctness(L[col], called) for k, col in RATERS.items()}
    table = {s: {"n": int(one[s][idx].sum()), **{k: round(float(np.nanmean(cor[s][k][idx][one[s][idx]])), 4) for k in RATERS}}
             for s in S if one[s][idx].sum() > 0}
    res = {"n_loci": int(len(idx)), "rater_by_source": table}
    for excl in (False, True):
        rows = []
        for i in idx:
            if not one["pqtl_coloc"][i] or not any(one[s][i] for s in INDEP):
                continue
            labs = [L["call_pqtl_coloc"].iat[i][0]] + [L[f"call_{s}"].iat[i][0] for s in INDEP if one[s][i]]
            if excl and any(g in contam for g in labs):
                continue
            rec = {"genes": sorted(set(labs) | set().union(*[set(L[c].iat[i]) for c in RATERS.values()]))}
            for m in ("L2G", "cS2G"):
                dp = cor["pqtl_coloc"][m][i] - cor["pqtl_coloc"]["body"][i]
                di = np.mean([cor[s][m][i] - cor[s]["body"][i] for s in INDEP if one[s][i]])
                rec[m] = dp - di; rec[m + "_pqtl"] = dp; rec[m + "_indep"] = di
            rows.append(rec)
        R = pd.DataFrame(rows)
        key = "sensitivity_L2G_exclusions" if excl else "primary"
        if len(R) < 10:
            res[key] = {"n": int(len(R))}; continue
        e = {"n": int(len(R))}
        for j, m in enumerate(("L2G", "cS2G")):
            ci = boot_ci(R[m].to_numpy(float), R.genes.tolist(), 20261222 + j)
            e[m] = {"D_pp": round(100 * R[m].mean(), 2), "ci95_pp": ci,
                    "minus_body_vs_pqtl_label_pp": round(100 * R[m + "_pqtl"].mean(), 2),
                    "minus_body_vs_independent_label_pp": round(100 * R[m + "_indep"].mean(), 2),
                    "decision": ("advantage depends on the label source" if (ci[0] > 0 or ci[1] < 0) else "difference not shown")}
        res[key] = e
    return res


def p1a(contam):
    L = build("UKB", RATERS)
    cov = pd.read_parquet(REPO / "results/v104/e2_covariates_UKB.parquet", columns=["locus", "coding_in_cs"])
    L = L.merge(cov, on="locus", how="left", validate="one_to_one")
    genes = genes_pc(); byc = {c: (g.start.to_numpy(), g.end.to_numpy()) for c, g in genes.groupby("chrom")}
    inside = np.array([bool(((byc[c][0] <= p) & (p <= byc[c][1])).any()) if c in byc else False for c, p in zip(L.chrom.astype(str), L.pos)])
    strat = np.where(L.coding_in_cs.to_numpy() == 1, "coding_in_cs", np.where(inside, "intragenic_noncoding", "intergenic"))
    picks = np.all(np.column_stack([L[c].str.len().to_numpy() > 0 for c in RATERS.values()]), axis=1)
    rows = []
    for s in ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri"]:
        called = [c[0] if len(c) == 1 else None for c in L[f"call_{s}"]]
        yt = V.correctness(L.nearest1, called); yb = V.correctness(L.nearest_body, called)
        for i in np.nonzero(picks & np.array([c is not None and c not in contam for c in called]))[0]:
            rows.append({"stratum": strat[i], "yt": yt[i], "yb": yb[i], "source": s,
                         "genes": sorted({called[i]} | set().union(*[set(L[c].iat[i]) for c in RATERS.values()]))})
    R = pd.DataFrame(rows); N = len(R); gap = (R.yb - R.yt).mean()
    out = {"n": N, "gap_pp": round(100 * gap, 2), "gap_ci95_pp": boot_ci((R.yb - R.yt).to_numpy(), R.genes.tolist(), 20261223), "strata": {}}
    for k, (st, g) in enumerate(R.groupby("stratum")):
        d = (g.yb - g.yt)
        out["strata"][st] = {"n": int(len(g)), "share": round(len(g) / N, 4), "TSS": round(g.yt.mean(), 4), "body": round(g.yb.mean(), 4),
                             "body_minus_TSS_pp": round(100 * d.mean(), 2), "ci95_pp": boot_ci(d.to_numpy(), g.genes.tolist(), 20261224 + k),
                             "contribution_pp": round(100 * len(g) / N * d.mean(), 2),
                             "by_source_n": g.source.value_counts().to_dict()}
    return out


def p1b(contam):
    D = pd.read_csv(REPO / "Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz", sep="\t", low_memory=False)
    D = D.assign(ch=D.chrom.str.replace("chr", "", regex=False), pos_=D.Regulated.astype(str).str.upper().eq("TRUE"))
    by = {c: g for c, g in D.groupby("ch")}
    res = {}
    for u in ("UKB", "FinnGen"):
        L = build(u, RATERS); Vv = cs_vars(load(u))
        lab = []
        for sl, ch, cand in zip(L.studyLocusId, L.chrom.astype(str), L.candidates):
            g = by.get(ch); posv = np.array([p for c, p in Vv.get(sl, []) if c == ch])
            if g is None or len(posv) == 0:
                lab.append([]); continue
            hit = np.array([((posv > a) & (posv <= b)).any() for a, b in zip(g.chromStart.to_numpy(), g.chromEnd.to_numpy())])
            pg = sorted(set(g[hit & g.pos_].measuredGeneEnsemblId) & set(cand))
            lab.append(pg if len(pg) == 1 else [])
        L["call_heldout"] = lab
        out = {}
        for nm, excl in (("primary_with_L2G_exclusions", True), ("sensitivity_no_exclusions", False)):
            called = [c[0] if len(c) == 1 else None for c in L.call_heldout]
            ys = {k: V.correctness(L[col], called) for k, col in RATERS.items()}
            ok = np.all(np.column_stack([~np.isnan(y) for y in ys.values()]), axis=1)
            if excl:
                ok &= np.array([c not in contam if c is not None else False for c in called])
            R = pd.DataFrame([{"source": "heldout", **{k: ys[k][i] for k in RATERS},
                               "genes": sorted({called[i]} | set().union(*[set(L[c].iat[i]) for c in RATERS.values()]))} for i in np.nonzero(ok)[0]])
            if len(R) < 10:
                out[nm] = {"n": int(len(R))}; continue
            a = analyse(R, RATERS, [("L2G", "body"), ("cS2G", "body"), ("L2G", "TSS"), ("cS2G", "TSS"), ("body", "TSS"), ("L2G", "cS2G")])["POOLED"]
            a["decision"] = {m: decide(a, m) for m in ("L2G", "cS2G")}
            a["note"] = ("registered words have no 'beats body only' case; read with the contrasts: "
                         + "; ".join(f"{m}-body CI {a[m + '-body']['ci95_pp']}, {m}-TSS CI {a[m + '-TSS']['ci95_pp']}" for m in ("L2G", "cS2G")))
            out[nm] = a
        res[u] = out
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    contam = contam_set()
    res = {"P0b": {u: p0b(u, contam) for u in ("UKB", "FinnGen")}, "P1a": p1a(contam), "P1b": p1b(contam)}
    json.dump(res, open(OUT / "analyses.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
