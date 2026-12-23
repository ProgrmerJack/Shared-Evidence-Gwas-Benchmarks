"""v116_01 — Amendment 22: relative success (RS, phase I to launch) of nearest gene body vs Open Targets Genetics 22.09 L2G, compared
on the SAME GWAS loci, on Minikel's OTG loci that are NOT in the OT 25.12-matched set which produced the lead.
Raters at the OTG 22.09 lead (v105_02 placement), candidates GENCODE v38 protein-coding with TSS within +-500 kb, symbols by one
Ensembl-to-v38 map for every rater:
  L2G    candidate(s) with the highest y_proba_full_model, whatever the share; share = score / sum over all scored genes
  body   nearest gene body; TSS nearest TSS; cS2G top cS2G gene at the lead variant
Primary locus set: every placed, unmatched locus where L2G, body and TSS all have a pick. Stage 1 (--build) writes loci.parquet. Stage 2
(--counts-only) reports supported pairs in clinic and the forecast interval without reading any launch outcome. Stage 3 (no
flag) runs the registered test. Writes results/v116_rs_confirm/{loci.parquet, gold_standard_symbols.json, counts.json, rs.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v116_rs_confirm/ (F9); amendments named in its code: Amendment 22.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v104, v105.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_12, Data/ot_gold_standards, Data/ot_gold_standards/gwas_gold_standards.191108.jsonl, Data/otg_22_09/l2g.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v116_01_rs.py --build  (logged runtime 27 s, logs/v116/v116_01_build.log)
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v116_01_rs.py --counts-only  (logged runtime 10 s, logs/v116/v116_01_counts.log)
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v116_01_rs.py  (logged runtime 19 s, logs/v116/v116_01_rs.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v116_01_rs.py
End of reproduction notes.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
import v104_lib as E  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import W  # noqa: E402
from v104_01_e1_validate import load_common, sim_lookup  # noqa: E402
from v104_04_e1_rs import support  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v116_rs_confirm"
R = {"L2G": "l2g", "body": "body_sym", "TSS": "tss_sym", "cS2G": "cs2g_sym"}
NB, SEED, MARGIN = 2000, 20261240, 0.05
lst = lambda x: list(x) if isinstance(x, (list, np.ndarray)) else []  # noqa: E731


def build():
    L = pd.read_parquet(REPO / "results/v105/p2_loci.parquet", columns=["gid", "study", "year", "mesh", "r0", "placed", "placed_by", "lead", "tss_sym", "body_sym", "cs2g_sym"])
    L = L.merge(pd.read_parquet(REPO / "results/v104/e1_loci.parquet", columns=["gid", "matched"]), on="gid", validate="one_to_one"); L = L[L.placed].reset_index(drop=True)
    key = L.study + "|" + L.lead; want = set(key); st = sorted(set(L.study)); out = []
    for f in sorted(glob.glob(str(REPO / "Data/otg_22_09/l2g/*.parquet"))):
        t = pq.read_table(f, columns=["study_id", "chrom", "pos", "ref", "alt", "gene_id", "y_proba_full_model"], filters=pc.field("study_id").isin(st)).to_pandas()
        t["key"] = t.study_id + "|" + t.chrom.astype(str) + "_" + t.pos.astype(str) + "_" + t.ref + "_" + t.alt; out.append(t.loc[t.key.isin(want), ["key", "gene_id", "y_proba_full_model"]])
    t = pd.concat(out, ignore_index=True)
    if t.duplicated(["key", "gene_id"]).any():
        raise RuntimeError("a gene is scored twice at one lead")
    t["share"] = t.y_proba_full_model / t.groupby("key").y_proba_full_model.transform("sum"); g = genes_pc().set_index("gene")
    p = t.key.str.split("|").str[1].str.split("_"); t["tss"] = t.gene_id.map(g.tss)
    t = t[(t.gene_id.map(g.chrom) == p.str[0]) & ((t.tss - p.str[1].astype(int)).abs() <= W)]
    t = t[t.y_proba_full_model == t.groupby("key").y_proba_full_model.transform("max")]; t["sym"] = t.gene_id.map(g.symbol)
    a = t.groupby("key").agg(l2g=("sym", lambda s: sorted(set(s))), share=("share", "max"))
    L["l2g"] = [a.l2g.get(k, []) for k in key]; L["share"] = key.map(a.share)
    for c in ("mesh", "r0", "tss_sym", "body_sym", "cs2g_sym"):
        L[c] = L[c].map(lst)
    L.to_parquet(OUT / "loci.parquet", index=False)
    gs = [json.loads(x)["gold_standard_info"] for x in open(REPO / "Data/ot_gold_standards/gwas_gold_standards.191108.jsonl") if x.strip()]
    gs = sorted({g.symbol[x["gene_id"]] for x in gs if x["highest_confidence"] in ("High", "Medium") and x["gene_id"] in g.index})  # training_gs = high_medium
    json.dump(gs, open(OUT / "gold_standard_symbols.json", "w"))
    s = L[(L.r0.str.len() > 0) & (L.share >= E.MIN_SHARE)]
    print(json.dumps({"placed": len(L), "l2g_pick": int((L.l2g.str.len() > 0).sum()), "same_gene_as_Minikel_at_share_ge_0.5": float(np.mean([set(x) == set(y) for x, y in zip(s.l2g, s.r0)]))}))


def panels():
    L = pd.read_parquet(OUT / "loci.parquet")
    for c in ("mesh", "r0", "l2g", "tss_sym", "body_sym", "cs2g_sym"):
        L[c] = L[c].map(lst)
    n = {k: L[c].str.len() for k, c in R.items()}; ok = (n["L2G"] > 0) & (n["body"] > 0) & (n["TSS"] > 0); new = ok & ~L.matched
    one = (n["L2G"] == 1) & (n["body"] == 1) & (n["TSS"] == 1); hi = L.share >= E.MIN_SHARE; P3 = ["L2G", "body", "TSS"]
    thr = L.copy(); thr["l2g"] = [g if h else [] for g, h in zip(L.l2g, hi)]
    return {"PRIMARY: unmatched loci": (L[new], P3), "secondary: all placed loci": (L[ok], P3),
            "sens: unmatched, L2G share >= 0.5 applied to the loci (all raters)": (L[new & hi], P3), "sens: unmatched, L2G share < 0.5 (all raters)": (L[new & ~hi], P3),
            "sens: unmatched, as used by Minikel (L2G silent below share 0.5; body at every locus; NOT the same loci)": (thr[new], P3),
            "sens: unmatched, cS2G also has a pick": (L[new & (n["cS2G"] > 0)], P3 + ["cS2G"]), "sens: unmatched, no tied picks": (L[new & one], P3),
            "sens: unmatched, placed without the L2G fingerprint": (L[new & (L.placed_by == "p_effect")], P3),
            "reference: 25.12-matched loci (where the lead arose), 22.09 L2G": (L[ok & L.matched], P3)}


def launched_rates_null(S, ic, gene, rng, n=400):
    """Forecast SD of log RS(L2G) - log RS(body) without outcomes: launch drawn at 0.27 for any supported pair and 0.11 otherwise
    (the published group rates), one draw per pair; returns 1.96 SD."""
    u = S["L2G"] | S["body"]; d = []
    for _ in range(n):
        la = rng.random(len(ic)) < np.where(u, 0.27, 0.11); d.append(np.log(E.katz_rs(*E.rs_counts(S["L2G"], ic, la))[0]) - np.log(E.katz_rs(*E.rs_counts(S["body"], ic, la))[0]))
    return float(1.96 * np.std(d, ddof=1))


def word(ci):
    return "L2G better" if ci[0] > 0 else "nearest gene body at least as good" if ci[1] < MARGIN else "undecided"


def mults(codes, rng):
    k = codes.max() + 1
    for _ in range(NB):
        yield np.bincount(rng.integers(0, k, k), minlength=k).astype(float)[codes]


def contrast(S, ic, la, codes, seed, use=None):
    use = np.ones(len(ic), bool) if use is None else use; ic = ic & use; out = {}
    pt = {k: E.rs_counts(s, ic, la) for k, s in S.items()}; B = {k: np.empty(NB) for k in S}
    for b, w in enumerate(mults(codes, np.random.default_rng(seed))):
        for k, s in S.items():
            B[k][b] = np.log(E.katz_rs(*E.rs_counts(s, ic, la, w))[0])
    ci = lambda x: [float(np.nanpercentile(x, q)) for q in (2.5, 97.5)]  # noqa: E731
    out["rs"] = {k: {"launched_supported": [int(c[0]), int(c[1])], "rs": E.katz_rs(*c)[0], "ci95": [float(np.exp(v)) for v in ci(B[k])]} for k, c in pt.items()}
    out["bad_replicates"] = int(np.isnan(np.column_stack(list(B.values()))).any(1).sum())
    for a, b in (("L2G", "body"), ("L2G", "TSS"), ("body", "TSS"), ("cS2G", "body")):
        if a in S and b in S:
            out[f"{a}-{b}"] = {"log_rs_diff": float(np.log(out["rs"][a]["rs"]) - np.log(out["rs"][b]["rs"])), "ci95": ci(B[a] - B[b])}
    return out


def main():
    co = "--counts-only" in sys.argv; pp, indic = load_common(); T = E.ti_universe(pp, indic); pairs = sim_lookup()
    ic = T.in_clinic.to_numpy(); gene = pd.factorize(T.gene)[0]; la = None if co else T.launched.to_numpy()
    if co:
        T = T.drop(columns=["launched"])
    gs = json.load(open(OUT / "gold_standard_symbols.json")); res = {"pairs_in_clinic": int(ic.sum()), "sets": {}}; P = panels(); SS = {}
    for nm, (L, rs) in P.items():
        S = {k: support(T, L, R[k], pairs)[0] for k in rs}; SS[nm] = S; a, b = S["L2G"] & ic, S["body"] & ic
        c = {"loci": int(len(L)), "loci_L2G_body_share_no_gene": int(sum(not set(x) & set(y) for x, y in zip(L.l2g, L.body_sym))), "supported_in_clinic": {k: int((s & ic).sum()) for k, s in S.items()},
             "both": int((a & b).sum()), "L2G_only": int((a & ~b).sum()), "body_only": int((b & ~a).sum()), "genes_with_discordant_support": int(T.gene[a ^ b].nunique())}
        if co:
            c["forecast_half_width"] = launched_rates_null(S, ic, gene, np.random.default_rng(1))
        else:
            c.update(contrast(S, ic, la, gene, SEED))
        res["sets"][nm] = c
    prim = "PRIMARY: unmatched loci"; S = SS[prim]; ref = SS["reference: 25.12-matched loci (where the lead arose), 22.09 L2G"]
    e1 = pd.read_parquet(REPO / "results/v104/e1_loci.parquet", columns=["mesh", "r2", "r3", "matched"]); e1 = e1[e1.matched]
    for c in ("mesh", "r2", "r3"):
        e1[c] = e1[c].map(lst)
    seen = support(T, e1, "r2", pairs)[0] | support(T, e1, "r3", pairs)[0]; fresh = ~seen; ngs = ~T.gene.isin(gs).to_numpy()
    for nm, use in (("sens: unmatched, pairs with no support in the lead's analysis", fresh), ("sens: unmatched, target genes outside the L2G 22.09 gold standard", ngs)):
        a, b = S["L2G"] & ic & use, S["body"] & ic & use; c = {"pairs_in_clinic": int((ic & use).sum()), "supported_in_clinic": {k: int((s & ic & use).sum()) for k, s in S.items()}, "both": int((a & b).sum()), "L2G_only": int((a & ~b).sum()), "body_only": int((b & ~a).sum())}
        if co:
            c["forecast_half_width"] = launched_rates_null({k: s[use] for k, s in S.items()}, ic[use], gene[use], np.random.default_rng(1))
        else:
            c.update(contrast(S, ic, la, gene, SEED, use))
        res["sets"][nm] = c
    sup = lambda S: (S["L2G"] | S["body"]) & ic  # noqa: E731
    res["overlap_with_lead"] = {"primary_supported_pairs": int(sup(S).sum()), "of_which_supported_in_the_lead_analysis": int((sup(S) & seen).sum()), "discordant_pairs": int(((S["L2G"] ^ S["body"]) & ic).sum()),
                                "of_which_supported_in_the_lead_analysis_": int(((S["L2G"] ^ S["body"]) & ic & seen).sum())}
    if not co:
        x = res["sets"][prim]["L2G-body"]; res["decision"] = word(x["ci95"]); res["margin"] = MARGIN
        res["interval_checks"] = {"pair_bootstrap": contrast(S, ic, la, np.arange(len(ic)), SEED + 1)["L2G-body"], "indication_bootstrap": contrast(S, ic, la, pd.factorize(T.indication_mesh_id)[0], SEED + 2)["L2G-body"]}
        for v in res["interval_checks"].values():
            v["word"] = word(v["ci95"])
    json.dump(res, open(OUT / ("counts.json" if co else "rs.json"), "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    build() if "--build" in sys.argv else main()
