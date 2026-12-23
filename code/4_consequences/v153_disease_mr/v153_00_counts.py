"""v153_00 — label-free counts and the decidability forecast for the eQTL Mendelian-randomisation protocol (eQTLGen, SMR, HEIDI, GTEx "replication", as v149) at disease and trait
GWAS loci of the v129 label panel. No nomination exists yet and none is compared with a label here.
Loci: panel rows (results/v129_true_value/panel.parquet) of type metabolite, mendelian (PRIMARY truth) and burden (SECONDARY truth); CRISPRi rows are left out. One row per credible set (id).
  Labels are taken from rows whose closed-form coincidental share (trait_chance / trait_labels, v129) is at most v129's tau (design.json, 0.25), as in F45's panel; the same labels without
  that filter are kept as *_all columns (secondary rows).
  A type labels a locus when it names one gene there; if rows of one type (or of the primary types together) name two genes at a locus, that label is dropped for the locus (counted).
  Nearest gene = the panel's pick_body (nearest gene body); ties (lead inside two or more genes) go to the gene whose TSS is closest to the lead, then the smaller Ensembl id.
Outcome statistics: GWAS Catalog harmonised files (harmonised_list.txt of the FTP, fetched 2026-12-18). Each study directory is listed: a .tbi index means the file is sorted and
  bgzipped, so the loci can be read by byte range; without it the whole file must be streamed. FinnGen studies are left out: the FinnGen site asks for an online form before it sends
  download instructions (www.finngen.fi/en/access_results, read 2026-12-19).
Instrument = candidate gene whose eQTLGen probe has a cis SNP at P < 5e-8 present in the LD reference (v153_03 probes; 15,693 probes, v149's m).
Forecast: the nomination rate per locus with an instrumented candidate is taken from v149 (assays with a nomination / assays tested), and at one half and one quarter of it; the
  half-widths are F77's and F74's intervals scaled by the square root of the ratio of labelled genes. Writes results/v153_disease_mr/{study_files.parquet, loci.parquet, counts.json,
  forecast.json}. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v153_disease_mr/.
  Inputs: results/v129_true_value/panel.parquet; results/v149_mr_protocol/{counts.json, one_pick.json, analysis.json}; Data/smr_disease_outcomes/harmonised_list.txt;
  data_cache/v153_disease_mr/eqtlgen_probes_p5e8_in_ld.txt (v153_03 probes); data_cache/v149_mr_protocol/eqtlgen (.epi); GENCODE v38 (external root, through v100_10 genes_pc).
  Network: lists each study directory on the GWAS Catalog FTP and reads file sizes (HEAD); kept in study_files.parquet, reused when present.
  Run: code/4_consequences/v153_disease_mr/run_build.sh counts (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v153_disease_mr"; CACHE = REPO / "data_cache/v153_disease_mr"; DS = REPO / "Data/smr_disease_outcomes"
FTP = "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/"; EPI = REPO / "data_cache/v149_mr_protocol/eqtlgen/cis-eQTLs-full_eQTLGen_AF_incl_nr_formatted_20191212.new.txt_besd-dense.epi"
BUDGET = 60e9; WIN = 2_500_000  # bytes; outcome window around each lead (candidate TSS within 500 kb, eQTLGen cis window 1 Mb around the probe, long genes)
sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))


def get(url, head=False, tries=6):
    for k in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD" if head else "GET", headers={"User-Agent": "research-script"}), timeout=60)
            return r if head else r.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            if getattr(e, "code", None) == 404:
                return None
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"failed: {url}")


def study_files(studies):
    """One row per study: harmonised file path, .tbi present, size and Last-Modified of the file (HEAD). Cached."""
    f = OUT / "study_files.parquet"; old = pd.read_parquet(f) if f.exists() else None
    if old is not None and set(studies) <= set(old.studyId):
        return old
    studies = set(studies) - (set(old.studyId) if old is not None else set())  # list only the studies not yet listed
    h = pd.Series([x.strip() for x in open(DS / "harmonised_list.txt") if x.strip()]); g = h.str.extract(r"/(GCST\d+)/harmonised/")[0]
    by = h.groupby(g).apply(list).to_dict()

    def one(s):
        if s.startswith("FINNGEN"):
            return {"studyId": s, "route": "none: FinnGen asks for a form before download"}
        if s not in by:
            return {"studyId": s, "route": "none: no harmonised file listed"}
        paths = sorted(by[s]); p = paths[0][2:]; d = p.rsplit("/", 1)[0] + "/"; ls = get(FTP + d) or ""; names = set(re.findall(r'href="([^"?/][^"]*)"', ls))
        fn = p.rsplit("/", 1)[1]; r = get(FTP + p, head=True); time.sleep(0.2)
        return {"studyId": s, "route": "tbi" if fn + ".tbi" in names else "full", "path": p, "n_harmonised_files": len(paths), "size": int(r.headers["Content-Length"]) if r else -1,
                "last_modified": r.headers.get("Last-Modified") if r else None, "md5sum_txt": "md5sum.txt" in names, "meta_yaml": fn + "-meta.yaml" in names}
    with ThreadPoolExecutor(3) as ex:
        F = pd.DataFrame(list(ex.map(one, sorted(studies))))
    F = pd.concat([old, F], ignore_index=True) if old is not None else F; F.to_parquet(f, index=False); return F


def tss():
    from v100_10_b1_benchmarks import genes_pc
    return genes_pc().set_index("gene").tss


def loci():
    P = pd.read_parquet(REPO / "results/v129_true_value/panel.parquet"); P = P[P.type != "crispri"].copy(); T = tss(); C = {"panel_rows_without_crispri": len(P)}

    def lab(q):  # one gene or a conflict
        g = sorted(set(q)); return g[0] if len(g) == 1 else "CONFLICT"
    L = P.sort_values("id").groupby("id").agg(studyId=("studyId", "first"), chromosome=("chromosome", "first"), pos=("pos", "first"), lp=("lp", "first"), cand=("cand", "first"), pick_body=("pick_body", "first")).reset_index()
    tau = json.load(open(REPO / "results/v129_true_value/design.json"))["tau"]; P["chance"] = np.minimum(P.trait_chance / P.trait_labels, 1); C["tau_v129"] = tau; clean = P.chance <= tau
    for nm, types in (("label_primary", ("metabolite", "mendelian")), ("label_metabolite", ("metabolite",)), ("label_mendelian", ("mendelian",)), ("label_burden", ("burden",))):
        for suf, k in (("", clean), ("_all", np.ones(len(P), bool))):
            q = P[k & P.type.isin(types)]; s = q.groupby("id").gene.agg(lab); C[f"{nm}{suf}_conflicts_dropped"] = int((s == "CONFLICT").sum()); L[nm + suf] = L.id.map(s[s != "CONFLICT"])
            L[f"chance{nm[5:]}{suf}"] = L.id.map(q.groupby("id").chance.mean())  # closed-form coincidental share of the label rows (v129), mean over traits
    L["nearest_ties"] = L.pick_body.map(len)
    L["nearest"] = [sorted(b, key=lambda g: (abs(T.get(g, 1e12) - p), g))[0] for b, p in zip(L.pick_body, L.pos)]
    L["cand"] = L.cand.map(lambda x: sorted(x)); L = L.drop(columns="pick_body")
    LAB = ["label_primary", "label_burden", "label_primary_all", "label_burden_all"]; L = L[L[LAB].notna().any(axis=1)].reset_index(drop=True)  # loci with a label, with or without the coincidence filter
    # resampling clusters over these loci: leads within 1 Mb on a chromosome (over all studies), joined when they share a labelled gene (primary or burden); gene lists sorted (FAILURES 2026-12-12)
    p = L.sort_values(["chromosome", "pos", "id"]); blk = ((p.chromosome != p.chromosome.shift()) | (p.pos - p.pos.shift() > 1_000_000)).cumsum(); L["block0"] = blk.reindex(L.index)
    par = {}

    def f(x):
        while par.get(x, x) != x:
            x = par[x]
        return x
    lg = pd.concat([L[["block0", c]].rename(columns={c: "g"}) for c in LAB]).dropna()
    for _, g in lg.sort_values(["g", "block0"]).groupby("g").block0:
        u = sorted({f(x) for x in g})
        for x in u[1:]:
            par[x] = u[0]
    L["cluster"] = L.block0.map(f).astype(int); return L, C


def main():
    OUT.mkdir(parents=True, exist_ok=True); L, C = loci(); F = study_files(set(L.studyId)); L = L.merge(F[["studyId", "route", "size"]], on="studyId", how="left")
    probes = set(open(CACHE / "eqtlgen_probes_p5e8_in_ld.txt").read().split()); epi = set(pd.read_csv(EPI, sep=r"\s+", header=None, usecols=[1])[1])
    L["cand_probe"] = L.cand.map(lambda c: [g for g in c if g in epi]); L["cand_instr"] = L.cand.map(lambda c: [g for g in c if g in probes])
    L["has_stats"] = L.route.isin(["tbi", "full"]); L["primary"] = L.label_primary_all.notna() | L.label_primary.notna(); L["burden"] = L.label_burden_all.notna() | L.label_burden.notna()
    # studies to fetch: every study read by byte range (.tbi), then whole files ranked by primary-labelled loci, burden-labelled loci, size; a whole file that would pass the budget is skipped
    st = L[L.has_stats].groupby("studyId").agg(route=("route", "first"), size=("size", "first"), n_primary=("primary", "sum"), n_burden=("burden", "sum"), n_loci=("id", "size")).reset_index()
    st["est_bytes"] = np.where(st.route == "tbi", (st.n_loci * 2 * WIN / 3.1e9 * st["size"]).clip(upper=st["size"]) + 2e6, st["size"])  # range reads: share of the genome covered, plus index
    st = st.sort_values(["route", "n_primary", "n_burden", "size"], ascending=[False, False, False, True]).reset_index(drop=True); used = 0.0; take = []
    for r in st.itertuples():
        ok = used + r.est_bytes <= BUDGET; take.append(ok); used += r.est_bytes if ok else 0
    st["fetch"] = take; st.to_parquet(OUT / "study_plan.parquet", index=False); L["fetch"] = L.studyId.isin(set(st.studyId[st.fetch]))
    L.to_parquet(OUT / "loci.parquet", index=False)
    for nm in ("primary", "metabolite", "mendelian", "burden", "primary_all", "burden_all"):
        lab = f"label_{nm}"; q = L[L[lab].notna()]
        C[nm] = {"loci": int(len(q)), "labelled_genes": int(q[lab].nunique()), "studies": int(q.studyId.nunique()),
                 "loci_by_route": q.route.fillna("none").str.split(":").str[0].value_counts().to_dict(),
                 "loci_with_stats": int(q.has_stats.sum()), "loci_with_stats_in_fetch_plan": int(q.fetch.sum()), "studies_in_fetch_plan": int(q[q.fetch].studyId.nunique()),
                 "of_these_loci_with_an_eqtlgen_probe_for_a_candidate": int((q.fetch & q.cand_probe.str.len().gt(0)).sum()),
                 "of_these_loci_with_an_instrumented_candidate (P < 5e-8)": int((q.fetch & q.cand_instr.str.len().gt(0)).sum()),
                 "of_these_loci_whose_labelled_gene_is_instrumented": int((q.fetch & [g in c for g, c in zip(q[lab], q.cand_instr)]).sum()),
                 "labelled_genes_at_instrumented_loci_in_plan": int(q[q.fetch & q.cand_instr.str.len().gt(0)][lab].nunique()),
                 "instrumented_candidates_per_locus_median": float(q[q.fetch].cand_instr.str.len().median()) if q.fetch.any() else None,
                 "mean_coincidental_share_of_labels_in_plan": round(float(q[q.fetch][f"chance_{nm}"].mean()), 3) if q.fetch.any() else None}
    C["studies"] = {"panel_studies (no CRISPRi)": int(L.studyId.nunique()), "route": F.route.str.split(":").str[0].value_counts().to_dict(), "finngen_studies_left_out": int(F.route.str.startswith("none: FinnGen").sum()),
                    "planned_studies": int(st.fetch.sum()), "planned_tbi": int((st.fetch & (st.route == "tbi")).sum()), "planned_full": int((st.fetch & (st.route == "full")).sum()), "full_studies_not_planned": int((~st.fetch).sum()),
                    "planned_bytes_estimate": float(used), "budget_bytes": BUDGET, "window_each_side_of_lead_bp": WIN}
    json.dump(C, open(OUT / "counts.json", "w"), indent=1)
    # forecast
    V = json.load(open(REPO / "results/v149_mr_protocol/counts.json")); K = V[next(k for k in V if k.startswith("PRIMARY"))]; rate = K["assays_with_a_nomination"] / V["assays_tested"]
    O = json.load(open(REPO / "results/v149_mr_protocol/one_pick.json"))["ALL NOMINATED ASSAYS"]; A = json.load(open(REPO / "results/v149_mr_protocol/analysis.json"))["PRIMARY"]
    hw1 = (O["difference pick - nearest"]["ci95"][1] - O["difference pick - nearest"]["ci95"][0]) / 2; g1 = O["encoding_genes"]; hwp = (A["W_nom (P1)"]["ci95"][1] - A["W_nom (P1)"]["ci95"][0]) / 2; gp = A["encoding_genes"]
    rng = np.random.default_rng(153); fc = {"v149_nomination_rate_per_tested_assay": round(rate, 4), "F77_half_width": hw1, "F77_encoding_genes": g1, "F74_P1_half_width": round(hwp, 2), "F74_encoding_genes": gp,
                                            "expected_effect_one_pick": 10.0, "scaling": "half-width x sqrt(F77 genes / expected judged labelled genes); judged genes from 2,000 draws of independent nomination per instrumented locus"}
    for nm in ("primary", "burden", "metabolite", "mendelian", "primary_all", "burden_all"):
        lab = f"label_{nm}"; q = L[L[lab].notna() & L.fetch & L.cand_instr.str.len().gt(0)]; o = {"instrumented_loci_in_plan": len(q)}
        for k, r in (("v149 rate", rate), ("half", rate / 2), ("quarter", rate / 4)):
            d = [q[lab][rng.random(len(q)) < r].nunique() for _ in range(2000)]; n = float(np.mean(d)); hw = hw1 * np.sqrt(g1 / max(n, 1)); hp = hwp * np.sqrt(gp / max(n, 1))
            o[k] = {"rate": round(r, 4), "expected_loci_with_a_nomination": round(len(q) * r, 1), "expected_judged_labelled_genes": round(n, 1), "one_pick_half_width": round(hw, 2), "ratio_10_over_half_width": round(10 / hw, 2), "P1_half_width": round(hp, 2)}
        fc[nm] = o
    pr = fc["primary"]; fc["decision"] = ("run: ratio >= 2 at the half rate" if pr["half"]["ratio_10_over_half_width"] >= 2 else "run: ratio below 2 at the half rate but at least 30 labelled genes would be judged; P1 with its interval answers the stated limit even if the contrast is undecided"
                                          if pr["half"]["expected_judged_labelled_genes"] >= 30 else "stop: fewer than 30 labelled genes would be judged at the half rate")
    json.dump(fc, open(OUT / "forecast.json", "w"), indent=1); print(json.dumps(C, indent=1)); print(json.dumps(fc, indent=1))


if __name__ == "__main__":
    main()
