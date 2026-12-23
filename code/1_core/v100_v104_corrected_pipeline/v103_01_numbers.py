"""v103_01 — every number in manuscript/ng_v2 is defined here, read from a deposited output, and written as a LaTeX macro
(manuscript/ng_v2/numbers.tex) with a CLAIM_INDEX entry (manuscript/ng_v2/CLAIM_INDEX.md, numbers.json) giving the source
file and key. The manuscript text contains no typed result numbers; v103_03_check.py verifies this.

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Former path: scripts/10_corrected/v103_01_numbers.py
End of reproduction notes.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
MS = REPO / "manuscript/ng_v2"
R = REPO / "results"
REG = []  # (macro, text, source, key, meaning, raw value)


def J(rel):
    return json.load(open(R / rel))


def getp(obj, path):
    for k in path.split("."):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


def add(macro, text, source, key, meaning, raw=None):
    if not re.fullmatch(r"[A-Za-z]+", macro):
        raise ValueError(f"bad macro name {macro}")
    if any(m == macro for m, *_ in REG):
        raise ValueError(f"duplicate macro {macro}")
    REG.append((macro, text, source, key, meaning, raw))


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def ci_pct(c, nd=1):
    return f"{100 * c[0]:.{nd}f}--{100 * c[1]:.{nd}f}"


def pp(x, nd=1):
    return f"{x:+.{nd}f}".replace("+", "+").replace("-", "$-$")


def ci_pp(c, nd=1):
    return f"{c[0]:.{nd}f} to {c[1]:.{nd}f}".replace("-", "$-$")


def num(n):
    return f"{n:,}".replace(",", "{,}")


def pval(p):
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


SRC = {"pqtl_coloc": "pQTL", "coding_ind": "CodInd", "coding_own": "CodOwn", "burden": "Burden", "crispri": "Crispri",
       "clingen": "Clingen", "chembl": "Chembl"}
U = {"UKB": "Ukb", "FinnGen": "Fin"}


def main():
    MS.mkdir(parents=True, exist_ok=True)
    bm = J("v102/build_meta.json")
    for u, tag in U.items():
        f = f"v102/B_{u}.json"
        B = J(f)
        add(f"nLoci{tag}", num(B["n_loci"]), f, "n_loci", f"{u} loci in the universe", B["n_loci"])
        add(f"nTraits{tag}", num(bm[u]["n_traits"]), "v102/build_meta.json", f"{u}.n_traits", f"{u} EFO traits", bm[u]["n_traits"])
        add(f"nClusters{tag}", num(B["n_clusters"]), f, "n_clusters", f"{u} gene clusters for the bootstrap", B["n_clusters"])
        for kind in ("ipw", "raw"):
            p = B["pooled_nearest1"][kind]
            K = "Ipw" if kind == "ipw" else "Raw"
            add(f"pool{K}{tag}", pct(p["pooled"]), f, f"pooled_nearest1.{kind}.pooled", f"{u} pooled {kind} nearest-gene accuracy (%)", p["pooled"])
            add(f"pool{K}Ci{tag}", ci_pct(p["pooled_ci95"]), f, f"pooled_nearest1.{kind}.pooled_ci95", f"{u} pooled {kind} 95% CI (%)", p["pooled_ci95"])
            add(f"poolQp{K}{tag}", pval(p["Q_p"]), f, f"pooled_nearest1.{kind}.Q_p", f"{u} heterogeneity P ({kind})", p["Q_p"])
            add(f"poolMaxDev{K}{tag}", pct(p["max_abs_dev_from_pooled"]), f, f"pooled_nearest1.{kind}.max_abs_dev_from_pooled",
                f"{u} largest |source - pooled| ({kind}; pp, from fractions)", p["max_abs_dev_from_pooled"])
        add(f"convergent{tag}", "not met" if not B["pooled_nearest1"]["convergent"] else "met", f, "pooled_nearest1.convergent",
            f"{u} registered convergence verdict", B["pooled_nearest1"]["convergent"])
        gb = B["pooled_nearest_body"]["ipw"]
        add(f"poolBody{tag}", pct(gb["pooled"]), f, "pooled_nearest_body.ipw.pooled", f"{u} pooled IPW, gene-body nearest (%)", gb["pooled"])
        add(f"poolBodyCi{tag}", ci_pct(gb["pooled_ci95"]), f, "pooled_nearest_body.ipw.pooled_ci95", f"{u} gene-body CI (%)", gb["pooled_ci95"])
        d = gb["pooled"] - B["pooled_nearest1"]["ipw"]["pooled"]
        add(f"bodyMinusTss{tag}", f"{100 * d:.0f}", f, "pooled_nearest_body.ipw.pooled - pooled_nearest1.ipw.pooled",
            f"{u} gene-body minus TSS pooled (pp, from fractions)", d)
        for s, st in SRC.items():
            e = B["sources"][s]
            add(f"n{st}{tag}", num(e["n_single_call"]), f, f"sources.{s}.n_single_call", f"{u} {s} single-call loci", e["n_single_call"])
            if "nearest1_raw" in e:
                add(f"raw{st}{tag}", pct(e["nearest1_raw"]["est"]), f, f"sources.{s}.nearest1_raw.est", f"{u} {s} raw (%)", e["nearest1_raw"]["est"])
                add(f"ipw{st}{tag}", pct(e["nearest1_ipw"]["est"]), f, f"sources.{s}.nearest1_ipw.est", f"{u} {s} IPW (%)", e["nearest1_ipw"]["est"])
        ok = [s for s in B["eligible_sources"] if not B["positivity"][s]["positivity_violated"]]
        vals = [B["sources"][s]["nearest1_ipw"]["est"] for s in ok]
        add(f"okMin{tag}", f"{100 * min(vals):.0f}", f, "min over positivity-ok eligible sources of nearest1_ipw.est", f"{u} lowest supported source IPW (%)", min(vals))
        add(f"okMax{tag}", f"{100 * max(vals):.0f}", f, "max over positivity-ok eligible sources of nearest1_ipw.est", f"{u} highest supported source IPW (%)", max(vals))
        add(f"nOk{tag}", str(len(ok)), f, "count of eligible sources without positivity violation", f"{u} supported sources", len(ok))
        add(f"nElig{tag}", str(len(B["eligible_sources"])), f, "len(eligible_sources)", f"{u} eligible sources", len(B["eligible_sources"]))
        pd_ = B["placebo_decay"]
        add(f"placeboPass{tag}", str(sum(v["decays"] and v["sum_le_1"] for v in pd_.values())), f, "placebo_decay (count passing)", f"{u} sources passing placebo decay", None)
        add(f"negPass{tag}", str(sum(v["passes"] for v in B["negative_control"].values())), f, "negative_control (count passing)", f"{u} sources passing negative control", None)
        th2 = B["pooled_nearest2"]["ipw"]["pooled"]; th3 = B["pooled_nearest3"]["ipw"]["pooled"]
        add(f"poolSecond{tag}", pct(th2), f, "pooled_nearest2.ipw.pooled", f"{u} pooled IPW, 2nd nearest (%)", th2)
        add(f"poolThird{tag}", pct(th3), f, "pooled_nearest3.ipw.pooled", f"{u} pooled IPW, 3rd nearest (%)", th3)
        pb = B["POSTHOC_b_convergence_on_sources_without_positivity_violation"]
        if "pooled_nearest1" in pb:
            q = pb["pooled_nearest1"]["ipw"]
            add(f"phbPool{tag}", pct(q["pooled"]), f, "POSTHOC_b...pooled_nearest1.ipw.pooled", f"{u} post-hoc (b) pooled IPW (%)", q["pooled"])
            add(f"phbQp{tag}", pval(q["Q_p"]), f, "POSTHOC_b...pooled_nearest1.ipw.Q_p", f"{u} post-hoc (b) heterogeneity P", q["Q_p"])
            add(f"phbMaxDev{tag}", pct(q["max_abs_dev_from_pooled"]), f, "POSTHOC_b...pooled_nearest1.ipw.max_abs_dev_from_pooled",
                f"{u} post-hoc (b) largest |source - pooled| (IPW; pp, from fractions)", q["max_abs_dev_from_pooled"])
            qr = pb["pooled_nearest1"]["raw"]
            add(f"phbQpRaw{tag}", f"{qr['Q_p']:.3f}" if qr["Q_p"] >= 0.001 else pval(qr["Q_p"]), f, "POSTHOC_b...pooled_nearest1.raw.Q_p", f"{u} post-hoc (b) raw heterogeneity P", qr["Q_p"])
        lo = B["pooled_nearest1"]["ipw"]["leave_one_source_out"]
        add(f"losoMin{tag}", pct(min(lo.values())), f, "pooled_nearest1.ipw.leave_one_source_out (min)", f"{u} lowest leave-one-source-out pooled IPW (%)", min(lo.values()))
        add(f"losoMax{tag}", pct(max(lo.values())), f, "pooled_nearest1.ipw.leave_one_source_out (max)", f"{u} highest leave-one-source-out pooled IPW (%)", max(lo.values()))
    P = J("v102/B_UKB.json")["positivity"]
    for s in ("clingen", "chembl"):
        st = SRC[s]
        add(f"posSum{st}", num(int(round(P[s]["sum_inverse_propensity_uncapped"]))), "v102/B_UKB.json", f"positivity.{s}.sum_inverse_propensity_uncapped",
            f"UKB {s} sum of inverse propensities", P[s]["sum_inverse_propensity_uncapped"])
        add(f"posUns{st}", pct(P[s]["universe_share_in_classes_with_lt5_labelled"], 0), "v102/B_UKB.json",
            f"positivity.{s}.universe_share_in_classes_with_lt5_labelled", f"UKB {s} unsupported share (%)", P[s]["universe_share_in_classes_with_lt5_labelled"])
    ms = P["clingen"]["by_trait_class"]["measurement"]["universe_share"]
    add("measShare", pct(ms, 0), "v102/B_UKB.json", "positivity.clingen.by_trait_class.measurement.universe_share", "UKB share of loci in the measurement class (%)", ms)
    for s in ("clingen", "chembl"):
        v = P[s]["by_trait_class"]["measurement"]["n_labelled"]
        add(f"measLab{SRC[s]}", num(v), "v102/B_UKB.json", f"positivity.{s}.by_trait_class.measurement.n_labelled", f"UKB {s} labelled loci in measurement class", v)
    # literature
    lit = pd.read_csv(R / "v103_ms/literature_values.tsv", sep="\t").set_index("key")
    for k, mac in (("Weeks2023", "litWeeks"), ("Mountjoy2021", "litMountjoy"), ("Stacey2019", "litStacey"), ("Nasser2021", "litNasser"), ("Nasser2021TSS", "litNasserTss"), ("Zhu2016", "litZhu")):
        add(mac, pct(lit.loc[k, "nearest_gene_rate"], 0), "v103_ms/literature_values.tsv", f"{k}.nearest_gene_rate", f"published nearest-gene rate, {k} (%)",
            lit.loc[k, "nearest_gene_rate"])
    # coverage geometry (UKB, v102 calls incl. colocalisation)
    L = pd.read_parquet(R / "v102/loci_UKB.parquet", columns=["studyLocusId", "d_nearest_tss"] + [f"call_{s}" for s in SRC if s != "pqtl_coloc"])
    c = pd.read_parquet(R / "v102/coloc_calls_UKB.parquet")
    L = L.merge(c, on="studyLocusId", how="left")
    L["call_pqtl_coloc"] = L.call_pqtl_coloc.apply(lambda x: x if isinstance(x, (list, np.ndarray)) else [])
    anyc = np.column_stack([L[f"call_{s}"].apply(len).to_numpy() > 0 for s in SRC]).any(1)
    NEAR_BP, FAR_BP = 5_000, 250_000  # lowest and highest bins of Fig. 2a (v103_02_figures.py)
    near = L.d_nearest_tss <= NEAR_BP; far = L.d_nearest_tss > FAR_BP
    add("covNearKb", f"{NEAR_BP // 1000}", "v103_01_numbers.py", "NEAR_BP", "near-gene distance bin (kb)", NEAR_BP)
    add("covFarKb", f"{FAR_BP // 1000}", "v103_01_numbers.py", "FAR_BP", "far distance bin (kb)", FAR_BP)
    add("covNear", pct(anyc[near].mean()), "v102/loci_UKB.parquet + coloc_calls_UKB.parquet", "share of loci with >=1 source call (any-call), lead within 5 kb of a TSS", "any-call coverage near (%)", anyc[near].mean())
    add("covFar", pct(anyc[far].mean()), "v102/loci_UKB.parquet + coloc_calls_UKB.parquet", "same, lead > 250 kb from the nearest TSS", "any-call coverage far (%)", anyc[far].mean())
    # v100 leakage
    for bench, f, mac in (("FinnGen", "v100_corrected/stats_finngen__L2G_int.json", "Fg"), ("E2G", "v100_corrected/stats_e2g__XGB22.json", "Etg"),
                          ("FLAMES", "v100_corrected/stats_flames__native.json", "Fl")):
        d = J(f)["differences"]["LOLO_minus_LOGO"]
        add(f"leak{mac}", pp(d["est_pp"]), f, "differences.LOLO_minus_LOGO.est_pp", f"{bench} LOLO - LOGO (pp)", d["est_pp"])
        add(f"leakCi{mac}", ci_pp(d["ci95_pp"]), f, "differences.LOLO_minus_LOGO.ci95_pp", f"{bench} LOLO - LOGO CI (pp)", d["ci95_pp"])
    a3 = J("v100_corrected/a3_reuse_dose_response.json")
    add("leakReuseHigh", pp(a3["bins"][">=5"]["inflation"]["est_pp"]), "v100_corrected/a3_reuse_dose_response.json", "bins.>=5.inflation.est_pp", "inflation at reuse >= 5", None)
    add("leakReuseOne", pp(a3["bins"]["1"]["inflation"]["est_pp"]), "v100_corrected/a3_reuse_dose_response.json", "bins.1.inflation.est_pp", "inflation at reuse 1", None)
    c5 = J("v100_corrected/claim5_deployment.json")["design_A_within_unique_subset"]["pooled"]
    add("homeInt", pp(c5["adv_pp"]), "v100_corrected/claim5_deployment.json", "design_A_within_unique_subset.pooled.adv_pp", "home-built integrator - nearest (pp)", c5["adv_pp"])
    add("homeIntCi", ci_pp(c5["ci95_pp"]), "v100_corrected/claim5_deployment.json", "design_A_within_unique_subset.pooled.ci95_pp", "CI", c5["ci95_pp"])
    add("homeIntN", num(c5["n_loci"]), "v100_corrected/claim5_deployment.json", "design_A_within_unique_subset.pooled.n_loci", "loci", c5["n_loci"])
    add("homeIntMde", f"{c5['MDE80_pp']:.0f}", "v100_corrected/claim5_deployment.json", "design_A_within_unique_subset.pooled.MDE80_pp", "minimum detectable difference at 80% power (pp)", c5["MDE80_pp"])
    cen = pd.read_csv(R / "v100_corrected/b3/census.tsv", sep="\t")
    m = cen[cen.kind == "method"]
    add("censusN", str(len(m)), "v100_corrected/b3/census.tsv", "rows with kind == method", "methods in census", len(m))
    ex = m[m.recurrence.astype(str).str.startswith("yes") | (m.recurrence == "partly")]
    add("censusExposed", str(len(ex)), "v100_corrected/b3/census.tsv", "methods with recurrence yes or partly", "exposed published accuracies", len(ex))
    # A
    A = J("v102/A.json")
    for u, tag in U.items():
        for m_, mm in (("l2g_top", "Ltg"), ("cs2g_top", "Csg")):
            for blk, bb in (("POOLED", ""), ("POOLED_POSTHOC_excl_coding", "Nc")):
                r = A[u][m_][blk]
                add(f"a{mm}{bb}{tag}", pp(r["diff_pp"]), "v102/A.json", f"{u}.{m_}.{blk}.diff_pp", f"A {u} {m_} {blk} (pp)", r["diff_pp"])
                add(f"a{mm}{bb}Ci{tag}", ci_pp(r["ci95_pp"]), "v102/A.json", f"{u}.{m_}.{blk}.ci95_pp", "CI", r["ci95_pp"])
                add(f"a{mm}{bb}N{tag}", num(r["n"]), "v102/A.json", f"{u}.{m_}.{blk}.n", "pairs", r["n"])
    for s in ("coding_ind", "burden", "crispri", "pqtl_coloc", "coding_own"):
        r = A["UKB"]["l2g_top"][s]
        add(f"aLtg{SRC[s]}", pp(r["diff_pp"]), "v102/A.json", f"UKB.l2g_top.{s}.diff_pp", f"A UKB L2G {s} (pp)", r["diff_pp"])
        add(f"aLtg{SRC[s]}Ci", ci_pp(r["ci95_pp"]), "v102/A.json", f"UKB.l2g_top.{s}.ci95_pp", "CI", r["ci95_pp"])
    C = J("v102/C.json")
    add("cPool", pp(C["POOLED"]["diff_pp"]), "v102/C.json", "POOLED.diff_pp", "C pooled PoPS - nearest (pp)", C["POOLED"]["diff_pp"])
    add("cPoolCi", ci_pp(C["POOLED"]["ci95_pp"]), "v102/C.json", "POOLED.ci95_pp", "CI", C["POOLED"]["ci95_pp"])
    add("cPoolN", num(C["POOLED"]["n_discordant"]), "v102/C.json", "POOLED.n_discordant", "discordant loci", C["POOLED"]["n_discordant"])
    add("cPops", pct(C["POOLED"]["pops_acc"]), "v102/C.json", "POOLED.pops_acc", "PoPS correct at discordant (%)", C["POOLED"]["pops_acc"])
    add("cNear", pct(C["POOLED"]["nearest_acc"]), "v102/C.json", "POOLED.nearest_acc", "nearest correct at discordant (%)", C["POOLED"]["nearest_acc"])
    vb = J("v102/verify_B.json")
    add("verifyNearest", pct(vb["UKB"]["nearest1_identical_share"], 0), "v102/verify_B.json", "UKB.nearest1_identical_share", "independent nearest identical (%)", vb["UKB"]["nearest1_identical_share"])
    vf = vb["FinnGen"]["sources"]["crispri"]
    add("verifyCrispriPipe", pct(vf["ipw_pipeline"]), "v102/verify_B.json", "FinnGen.sources.crispri.ipw_pipeline", "FinnGen CRISPRi IPW, pipeline (%)", vf["ipw_pipeline"])
    add("verifyCrispriIndep", pct(vf["ipw_indep"]), "v102/verify_B.json", "FinnGen.sources.crispri.ipw_indep", "FinnGen CRISPRi IPW, independent recheck (%)", vf["ipw_indep"])
    # write
    with open(MS / "numbers.tex", "w") as fh:
        fh.write("% generated by code/1_core/v100_v104_corrected_pipeline/v103_01_numbers.py -- do not edit\n")
        for mac, txt, *_ in REG:
            fh.write(f"\\newcommand{{\\{mac}}}{{{txt}}}\n")
    json.dump([{"macro": m, "text": t, "source": s, "key": k, "meaning": me, "raw": (r if isinstance(r, (int, float, list, bool, str)) or r is None else float(r))}
               for m, t, s, k, me, r in REG], open(MS / "numbers.json", "w"), indent=1, default=float)
    L = ["# CLAIM_INDEX — manuscript/ng_v2 (generated by code/1_core/v100_v104_corrected_pipeline/v103_01_numbers.py; do not edit)", "",
         "Every number in main.tex is one of these macros. Source paths are relative to results/ (a script name marks a fixed analysis constant). Checked by code/1_core/v100_v104_corrected_pipeline/v103_03_check.py.", "",
         "| macro | text | source | key | meaning |", "|---|---|---|---|---|"]
    for m, t, s, k, me, _ in REG:
        L.append(f"| \\{m} | {t} | {s} | {k} | {me} |")
    (MS / "CLAIM_INDEX.md").write_text("\n".join(L) + "\n")
    print(f"{len(REG)} macros written")


if __name__ == "__main__":
    main()
