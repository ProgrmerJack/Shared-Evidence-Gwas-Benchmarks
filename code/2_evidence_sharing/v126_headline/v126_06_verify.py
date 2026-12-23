"""v126_06 — independent recomputation of Amendment 33 (strict_clean and wide_clean sets): own overlap and cohort flags, own QTL calls from raw colocalisation (pandas), own label
joins, native xgboost for FULL, NOQTL and noPQTL at all 20 seeds, cS2G by the separate parser of v122_03, own clusters and bootstrap, own words. Also the counts of the
override table from own seed-mean scores. Nothing is imported from v126_*. Writes verify.json; exit code 1 on mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v112, v113_l2g_drug, v114_l2g_matrix, v117_swap, v122_second_method, v124_crispr_labels, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_06/evidence/sourceId=, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/disease, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_06_verify.py  (logged runtime 8 min, logs/v126/v126_06_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_06_verify.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import multiprocessing as mp
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v126_headline"
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/2_evidence_sharing/v122_second_method"), str(REPO / "code/1_core/v105_v117_frozen_label_tests"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
import v113_02_verify as Z  # noqa: E402
import v122_03_verify as C2  # noqa: E402

OT = Z.OT; G = {}; REF = {"burden": .5, "crispri": .25, "metabolite": .25}; SH = ["pqtl_coloc", "sqtl_coloc", "eqtl_coloc"]


def flat(ids):
    out = []
    for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))):
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "locus"], filter=pc.field("studyLocusId").isin(pa.array(sorted(ids)))); l = t["locus"].combine_chunks()
        out.append(pa.table({"s": t["studyLocusId"].combine_chunks().take(pc.list_parent_indices(l)), "v": pc.struct_field(pc.list_flatten(l), "variantId")}))
    return pa.concat_tables(out)


def labels(named=None, ukb_controls=()):
    """named: None = registered protein flag (QTL rows only); a function (trait, pubmedId) -> bool = corrected flag, applied to every row (v126_09)."""
    L = pd.read_parquet(REPO / "results/v112/loci.parquet").query("universe == 'other'").reset_index(drop=True); old = pd.concat([pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["studyLocusId", "efo", "chrom", "pos"]) for u in ("UKB", "FinnGen")])
    a = L[["efo", "chromosome", "position"]].reset_index().assign(chrom=L.chromosome.astype(str)).merge(old[["efo", "chrom", "pos"]].astype({"chrom": str}), on=["efo", "chrom"]); near = set(a["index"][(a.position - a.pos).abs() <= 500_000]); ov = flat(set(old.studyLocusId))["v"]; n = flat(set(L.studyLocusId)); sh = set(n.filter(pc.is_in(n["v"], pc.unique(ov)))["s"].to_pylist()); L["strict"] = [i not in near and s not in sh for i, s in enumerate(L.studyLocusId)]
    st = ds.dataset(sorted(glob.glob(str(OT / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "cohorts", "pubmedId", "traitFromSource", "geneId", "projectId", "studyType"]).to_pandas().drop_duplicates("studyId").set_index("studyId")
    def clean(x):
        x = [] if x is None else [str(y).strip().lower() for y in x]; return bool(x) and not any(y.startswith(("ukb", "uk biobank", "uk_biobank", "finngen")) or y in ("multiple", "other", "nr", "") for y in x)
    L["clean"] = [clean(st.cohorts[s]) for s in L.studyId]; d = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/disease/*.parquet"))), format="parquet").to_table(columns=["id", "ancestors"]).to_pandas().set_index("id").ancestors
    prot = set(d.index[[x is not None and "EFO_0004747" in set(x) for x in d]]) | {"EFO_0004747"}; L["prot"] = [e in prot or bool(re.search(r"protein level|protein quantitative|^level of .* in blood|\(X\d+\.\d+\)", str(st.traitFromSource[s]), re.I)) for e, s in zip(L.efo, L.studyId)]
    if named:
        L["prot"] = [named(str(st.traitFromSource[x]), str(st.pubmedId[x])) for x in L.studyId]; L.loc[L.studyId.map(st.pubmedId).isin(ukb_controls), "clean"] = False
    e = L[["studyLocusId", "candidates"]].drop_duplicates("studyLocusId").explode("candidates").rename(columns={"studyLocusId": "sl", "candidates": "g"}); parts = []
    for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/colocalisation/*.parquet"))):
        parts.append(ds.dataset(f, format="parquet").to_table(columns=["leftStudyLocusId", "rightStudyLocusId", "rightStudyType"], filter=(pc.field("h4") >= .8) & (pc.field("rightStudyType") != "gwas") & pc.field("leftStudyLocusId").isin(pa.array(sorted(set(L.studyLocusId))))).to_pandas())
    m = pd.concat(parts, ignore_index=True); q = ds.dataset(sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "studyId", "chromosome", "position"], filter=pc.field("studyLocusId").isin(pa.array(m.rightStudyLocusId.unique()))).to_pandas().set_index("studyLocusId"); from v100_10_b1_benchmarks import genes_pc
    g = genes_pc().drop_duplicates("gene").set_index("gene"); q["g"] = q.studyId.map(st.geneId); q["pr"] = q.studyId.map(st.projectId); q = q[q.g.isin(g.index)]; q = q[(q.chromosome.astype(str).to_numpy() == g.chrom.astype(str).loc[q.g].to_numpy()) & (np.abs(q.position.to_numpy() - g.tss.loc[q.g].to_numpy()) <= 1e6)]; m = m[m.rightStudyLocusId.isin(q.index)]; m["g"] = q.g.loc[m.rightStudyLocusId].to_numpy(); m["pr"] = q.pr.loc[m.rightStudyLocusId].to_numpy(); t = m.rightStudyType
    k = {"pqtl_coloc": (t == "pqtl") & (m.pr == "UKB_PPP_EUR"), "eqtl_coloc": t.isin(["eqtl", "sceqtl"]), "sqtl_coloc": t.isin(["sqtl", "tuqtl"]), "eqtl_gtex": (t == "eqtl") & (m.pr == "GTEx")}; R = []
    for l, x in k.items():
        y = m[x][["leftStudyLocusId", "g"]].drop_duplicates().rename(columns={"leftStudyLocusId": "sl"}).merge(e, on=["sl", "g"]); y = y[y.groupby("sl").g.transform("size") == 1]; R.append(L[~L.prot].reset_index().merge(y, left_on="studyLocusId", right_on="sl")[["index", "g"]].assign(l=l))
    for l, c in (("burden", "call_burden"), ("crispri", "call_crispri")):
        y = L[L[c].str.len() == 1]; R.append(pd.DataFrame({"index": y.index, "g": y[c].str[0], "l": l}))
    n = pd.read_parquet(REPO / "results/v124_crispr_labels/labels.parquet", columns=["studyLocusId", "efo", "gene"]).rename(columns={"gene": "g"}); R.append(L.reset_index().merge(n, on=["studyLocusId", "efo"])[["index", "g"]].assign(l="crispri")); n = pd.read_parquet(REPO / "results/v125_qtl_new_labels/panel.parquet"); n = n[n["set"] == "metabolite"][["studyLocusId", "gene"]].rename(columns={"gene": "g"}); R.append(L.reset_index().drop_duplicates("studyLocusId").merge(n, on="studyLocusId")[["index", "g"]].assign(l="metabolite"))
    R = pd.concat(R).drop_duplicates(); R = R[R.groupby(["index", "l"]).g.transform("size") == 1].reset_index(drop=True); R = R.join(L[["studyLocusId", "chromosome", "candidates", "nearest1", "nearest_body", "strict", "clean", "prot"]], on="index").rename(columns={"studyLocusId": "sl"}); R["chrom"] = R.chromosome.astype(str); R = R[~R.prot] if named else R; return R[R.clean].reset_index(drop=True)


def job(a):
    arm, s = a; X, E, y, ct, ce, code, n = G["d"]; j = G["arm"][arm]; p = dict(Z.PAR, seed=s, nthread=1); v = np.empty(len(E), np.float32)
    for c in np.unique(ce):
        v[ce == c] = xgb.train(p, xgb.DMatrix(X[ct != c][:, j], label=y[ct != c]), Z.NR).predict(xgb.DMatrix(E[ce == c][:, j]))
    return a, v


def main():
    M = json.load(open(OUT / "headline.json")); R = labels(); print("rows", R.groupby("l").size().to_dict(), flush=True); one = R.drop_duplicates("sl"); c = one[["sl", "chrom", "candidates"]].explode("candidates").rename(columns={"sl": "studyLocusId", "candidates": "geneId"})
    F = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "geneId", *Z.FEATS], filter=pc.field("studyLocusId").isin(pa.array(sorted(set(one.sl)))) & (pc.field("isProteinCoding") == 1)).to_pandas().merge(c, on=["studyLocusId", "geneId"], validate="one_to_one"); code, sl = pd.factorize(F.studyLocusId); pos = {k: i for i, k in enumerate(zip(F.studyLocusId, F.geneId))}
    G["d"] = (Z.TR[Z.FEATS].to_numpy(np.float32), F[Z.FEATS].to_numpy(np.float32), Z.TR.goldStandardSet.to_numpy(), Z.TR.chrom.to_numpy(str), F.chrom.to_numpy(str), code, len(sl)); G["arm"] = {"FULL": list(range(27)), "NOQTL": [i for i, f in enumerate(Z.FEATS) if "Qtl" not in f], "noPQTL": [i for i, f in enumerate(Z.FEATS) if not f.startswith("pQtl")]}; H, mean = {}, {}
    ps = np.array([pos.get(k, -1) for k in zip(R.sl, R.g)]); cd = pd.Series(np.arange(len(sl)), index=sl).loc[R.sl].to_numpy()
    def cr(v):
        b = np.full(len(sl), -np.inf); np.maximum.at(b, code, v); t = v == b[code]; return np.where(ps >= 0, t[np.maximum(ps, 0)], False) / np.bincount(code[t], minlength=len(sl))[cd], {sl[i]: set(x) for i, x in pd.Series(F.geneId.to_numpy()[t]).groupby(code[t])}
    with mp.get_context("fork").Pool(4) as p:
        for (a, s), v in p.imap_unordered(job, [(a, s) for a in G["arm"] for s in M["seeds"]]):
            H[(a, s)] = cr(v)[0]; mean[a] = mean.get(a, 0) + v.astype(float) / len(M["seeds"])
    D = np.stack([H[("FULL", s)] - H[("NOQTL", s)] for s in M["seeds"]], 1); P_ = np.stack([H[("FULL", s)] - H[("noPQTL", s)] for s in M["seeds"]], 1); en = {a: cr(mean[a].astype(np.float32)) for a in ("FULL", "NOQTL")}; print("fits done", flush=True)
    x = C2.links(sorted(set(one.sl))); cc = c.rename(columns={"studyLocusId": "sl", "geneId": "g"})[["sl", "g"]]; pk = {a: C2.picks(x, {s: 0 if s in off else w for s, w in C2.S7.items()}, cc).to_dict() for a, off in (("FULL", ()), ("noGTEX", ("GTeX_Finemapped",)))}; cs = {a: np.array([(g in t[s]) / len(t[s]) if s in t else 0.0 for s, g in zip(R.sl, R.g)]) for a, t in pk.items()}; ans = np.array([s in pk["FULL"] for s in R.sl]); dc = cs["FULL"] - cs["noGTEX"]; res = {}
    for nm, keep in (("strict_clean", R.strict.to_numpy()), ("wide_clean", np.ones(len(R), bool))):
        q = R[keep].reset_index(drop=True); q["b"] = [list(v) for v in q.nearest_body]; q["t"] = [list(v) for v in q.nearest1]; q["called"] = q.g; cl = pd.factorize(Z.comps(R[keep].assign(called=R.g[keep], b=[list(v) for v in R.nearest_body[keep]], t=[list(v) for v in R.nearest1[keep]]).reset_index(drop=True), ["b", "t"]))[0]; K = cl.max() + 1; g = np.random.default_rng(8675309); W = g.multinomial(K, np.full(K, 1 / K), size=5000).astype(float); V = g.multinomial(20, np.full(20, .05), size=5000) / 20; l = q.l.to_numpy()
        def mn(A, m):
            A = A if A.ndim == 2 else np.repeat(A[:, None], 20, 1); u = np.zeros((K, 20)); np.add.at(u, cl[m], A[m]); return np.array([100 * A[m].mean(), *(100 * ((W @ u) * V).sum(1) / (W @ np.bincount(cl[m], minlength=K)))])
        d, pq, dcs, an = D[keep], P_[keep], dc[keep], ans[keep]; ref = lambda A, m: sum(w * mn(A, m & (l == a)) for a, w in REF.items()); al = np.ones(len(q), bool)  # noqa: E731
        own = {"L2G all_QTL": sum(mn(d, l == a) for a in SH) / 3 - ref(d, al), "L2G shared": sum(mn(d, l == a) for a in SH) / 3, "L2G non_shared": ref(d, al), "L2G pQTL": mn(pq, l == "pqtl_coloc") - ref(pq, al), "cS2G": mn(dcs, an & (l == "eqtl_gtex")) - ref(dcs, an)}; e = {k: {"est": float(v[0]), "ci95": [float(a) for a in np.nanquantile(v[1:], [.025, .975])]} for k, v in own.items()}; t = M[nm]["registered"]; main_ = {"L2G all_QTL": t["L2G"]["all_QTL"]["overstatement"], "L2G shared": t["L2G"]["all_QTL"]["shared"], "L2G non_shared": t["L2G"]["all_QTL"]["non_shared"], "L2G pQTL": t["L2G"]["pQTL"]["overstatement"], "cS2G": t["cS2G"]["GTEx_eQTL"]["overstatement"]}
        wd = lambda z: "opposite" if z["ci95"][1] < 0 else ("overstatement" if z["est"] >= 2 else "overstatement, below 2 points") if z["ci95"][0] > 0 else "no overstatement" if z["ci95"][1] < 2 else "undecided"  # noqa: E731
        ch = np.array([en["FULL"][1][s] != en["NOQTL"][1][s] for s in q.sl]); ov = {k: (int(m.sum()), int((m & ch).sum()), round(float(en["FULL"][0][keep][m & ch].sum()), 6), round(float(en["NOQTL"][0][keep][m & ch].sum()), 6)) for k, m in {"QTL-built labels (all three)": np.isin(l, SH), "non-shared labels (burden, CRISPRi, metabolite)": np.isin(l, list(REF))}.items()}; mo = {k: (M[nm]["override"][k]["rows"], M[nm]["override"][k]["changed"], round(M[nm]["override"][k]["new_right"], 6), round(M[nm]["override"][k]["old_right"], 6)) for k in ov}
        res[nm] = {"n": q.groupby("l").size().to_dict(), "n_match": all(t["n"].get(k) == v for k, v in q.groupby("l").size().items()), "own": e, "max_abs_diff": max(abs(e[k]["est"] - main_[k]["est"]) for k in e), "ci_max_diff_in_half_widths": max(max(abs(a - b) for a, b in zip(e[k]["ci95"], main_[k]["ci95"])) / ((main_[k]["ci95"][1] - main_[k]["ci95"][0]) / 2) for k in e), "words": [wd(e["L2G all_QTL"]), wd(e["cS2G"])], "words_main": [t["L2G"]["all_QTL"]["word"], t["cS2G"]["GTEx_eQTL"]["word"]], "override_own": ov, "override_match": ov == mo}
        res[nm]["all_match"] = bool(res[nm]["n_match"] and res[nm]["max_abs_diff"] < 1e-9 and res[nm]["ci_max_diff_in_half_widths"] < .25 and res[nm]["words"] == res[nm]["words_main"] and res[nm]["override_match"]); print(nm, json.dumps(res[nm]), flush=True)
    res["all_match"] = res["strict_clean"]["all_match"] and res["wide_clean"]["all_match"]; json.dump(res, open(OUT / "verify.json", "w"), indent=1); print("VERIFIED" if res["all_match"] else "VERIFICATION FAILED", flush=True); raise SystemExit(0 if res["all_match"] else 1)


if __name__ == "__main__":
    main()
