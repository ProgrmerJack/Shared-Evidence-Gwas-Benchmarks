"""v123_02 — independent recomputation of Amendment 30. Own label calls from the raw 26.12 colocalisation rows (all loci), own per-cohort maxima from
raw for chromosomes 1, 16, 19, 22 (compared with coloc_max.parquet), own panels by joins, own weights, scikit-learn style XGBClassifier fits for every
seed, own component clusters and multinomial two-way bootstrap, own decision words. Nothing is imported from v123_* or v119_lib; generic helpers
come from the earlier independent verifiers (v113_02, v117_03). Writes results/v123_swap_2612/verify.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v123_swap_2612/ (F42); amendments named in its code: Amendment 30.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v113_l2g_drug, v114_l2g_matrix, v117_swap, v118_matrix_inference.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_06/evidence/sourceId=, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_26_12 and 5 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv_xgb341/bin/python code/2_evidence_sharing/v123_swap_2612/v123_02_verify.py  (logged runtime 29 min, logs/v123/verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v123/v123_02_verify.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / p) for p in ("code/2_evidence_sharing/v117_v118_swap", "code/2_evidence_sharing/v108_v119_l2g_refits", "code/1_core/v105_v117_frozen_label_tests", "code/1_core/v100_v104_corrected_pipeline")]
import v113_02_verify as Z  # noqa: E402
from v117_03_verify import boot2, four  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402

D, MD, RES = REPO / "Data/ot_26_12", REPO / "Data/ot_l2g_model_26_12", REPO / "results/v123_swap_2612"
SRC = {"INTERVAL_RNA": "A", "INTERVAL_RNA_WGS": "A", "MacroMap": "B", "AFR_LCL": "B", "Nassiri_2025": "B", "GAinS": "B", "MAGE": "B"}
PRE = {"eqtl": "eQtl", "sqtl": "sQtl"}
FE = json.load(open(MD / "config.json"))["features"]
NEW = ("ColocClppMaximum", "ColocClppMaximumNeighbourhood", "ColocH4Maximum", "ColocH4MaximumNeighbourhood")
FILES = sorted(glob.glob(str(D / "colocalisation/*.parquet")))


def qtl_table():
    st = pd.concat([ds.dataset(f).to_table(columns=["studyId", "studyType", "projectId", "geneId"], filter=pc.field("studyType") != "gwas").to_pandas() for f in sorted(glob.glob(str(D / "study/*.parquet")))]).dropna(subset=["geneId"]).astype(str)
    q = ds.dataset(str(D / "credible_set/00000000.parquet")).to_table(columns=["id", "studyId", "chromosome", "leadVariantId", "qualityControls"], filter=pc.field("studyType") != "gwas").to_pandas()
    q = q[[x is None or "Trans QTL" not in x for x in q.qualityControls]].drop(columns="qualityControls").merge(st, on="studyId"); q["chromosome"] = q.chromosome.astype(str)
    q["cohort"] = q.projectId.replace({"INTERVAL_RNA_WGS": "INTERVAL", "INTERVAL_RNA": "INTERVAL"}); return q


def labels(q, loci):
    g = genes_pc().drop_duplicates("gene").set_index("gene"); x = q[q.projectId.isin(SRC) & q.studyType.isin(PRE)].copy(); x["pos"] = x.leadVariantId.str.split("_").str[1].astype(int)
    x = x[(x.geneId.map(g.chrom).astype(str) == x.chromosome) & (x.geneId.map(g.tss) - x.pos).abs().le(1_000_000)]; want, rid = pa.array(sorted(loci)), pa.array(sorted(x.id)); h = []
    for f in FILES:
        h.append(ds.dataset(f).to_table(columns=["leftLocusId", "rightLocusId"], filter=(pc.field("h4") >= .8) & pc.field("rightLocusId").isin(rid) & pc.field("leftLocusId").isin(want)).to_pandas())
    h = pd.concat(h).merge(x[["id", "geneId", "studyType", "projectId"]], left_on="rightLocusId", right_on="id"); h["src"] = h.projectId.map(SRC); return h[["leftLocusId", "geneId", "studyType", "src"]].drop_duplicates()


def maxima_check(q):
    C = pd.read_parquet(RES / "coloc_max.parquet"); want = pa.array(sorted(C.studyLocusId.unique())); cs = ds.dataset(str(D / "credible_set/00000000.parquet")).to_table(columns=["id", "chromosome"]); worst = n = 0
    for ch in ("16", "19", "22", "1"):
        x = q[q.chromosome == ch].set_index("id"); p = []
        for f in FILES:
            t = ds.dataset(f).to_table(columns=["leftLocusId", "rightLocusId", "clpp", "h4"], filter=(pc.field("chromosome") == ch) & (pc.field("rightStudyType") != "gwas") & pc.field("leftLocusId").isin(want)).to_pandas()
            i = x.index.get_indexer(t.rightLocusId); t = t[i >= 0]; i = i[i >= 0]; p.append(t.assign(geneId=x.geneId.to_numpy()[i], kind=x.studyType.to_numpy()[i], cohort=x.cohort.to_numpy()[i]).groupby(["leftLocusId", "geneId", "kind", "cohort"])[["clpp", "h4"]].max())
        a = pd.concat(p).groupby(level=[0, 1, 2, 3]).max().sort_index(); ids = set(cs.filter(pc.equal(pc.cast(cs["chromosome"], pa.string()), ch))["id"].to_pylist())
        b = C[C.studyLocusId.isin(ids)].groupby(["studyLocusId", "geneId", "kind", "cohort"])[["clpp", "h4"]].max().sort_index()
        if not a.index.equals(b.index):
            return {"ok": False, "why": f"keys differ on chromosome {ch}", "n": [len(a), len(b)]}
        worst = max(worst, float(np.abs(a.to_numpy() - b.to_numpy()).max())); n += len(a)
    return {"ok": worst == 0, "rows": n, "max_abs_diff": worst}


def panel(u, mod, H, mp):
    L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["studyLocusId", "chrom", "candidates", "nearest1", "nearest_body", "call_burden", "call_crispri"]).reset_index(names="i"); L["cs"] = L.studyLocusId.map(mp); L = L[L.cs.notna()]
    e = L[["i", "cs", "candidates"]].explode("candidates").merge(H[H.studyType == mod], left_on=["cs", "candidates"], right_on=["leftLocusId", "geneId"]); w = e.groupby(["i", "src"]).geneId.agg(lambda x: tuple(sorted(set(x)))).unstack("src"); P = []
    for k, o in (("A", "B"), ("B", "A")):
        s = w[w[k].map(lambda x: isinstance(x, tuple) and len(x) == 1)]; P.append(pd.DataFrame({"i": s.index, "ref": k, "called": s[k].str[0].to_numpy(), "stratum": [("own_only" if not isinstance(y, tuple) else "mixed" if len(y) > 1 else "same" if x == y else "different") for x, y in zip(s[k], s[o])]}))
    for c in ("burden", "crispri"):
        s = L[L[f"call_{c}"].str.len() == 1]; P.append(pd.DataFrame({"i": s.i, "ref": "R", "called": s[f"call_{c}"].str[0], "stratum": c}))
    P = pd.concat(P, ignore_index=True).merge(L, on="i"); return P.assign(u=u, body=Z.lst(P.nearest_body), tss=Z.lst(P.nearest1))[["u", "i", "ref", "called", "stratum", "cs", "chrom", "candidates", "body", "tss"]]


def word(e):
    (a, b), (c, f) = e["own_A"]["ci95"], e["own_B"]["ci95"]
    return "reciprocal reversal" if min(a, c) > 0 else "one source better on both references" if (a > 0 > f) or (c > 0 > b) else "null" if min(a, c) > -1 and max(b, f) < 1 else "one-sided" if max(a, c) > 0 else "undecided"


def main():
    R = json.load(open(RES / "swap.json")); m = pd.read_parquet(RES / "map.parquet").dropna(); mp = dict(zip(m.studyLocusId, m.cs26)); q = qtl_table(); res = {"maxima": maxima_check(q)}; print("maxima", res["maxima"], flush=True)
    H = labels(q, set(mp.values())); del q; P = {k: pd.concat([panel(u, k, H, mp) for u in ("UKB", "FinnGen")], ignore_index=True) for k in PRE}; print("labels", len(H), {k: len(v) for k, v in P.items()}, flush=True)
    al = pd.concat(P.values()).drop_duplicates("cs"); cand = al[["cs", "chrom", "candidates"]].explode("candidates").rename(columns={"cs": "studyLocusId", "candidates": "geneId"}); tr = pd.read_parquet(MD / "train.parquet").rename(columns={"credibleSetId": "studyLocusId"})
    get = lambda s, c: pd.concat([ds.dataset(f).to_table(columns=["credibleSetId", "geneId", *c], filter=pc.field("credibleSetId").isin(sorted(s)) & (pc.field("isProteinCoding") == 1)).to_pandas() for f in sorted(glob.glob(str(D / "l2g_feature_matrix/*.parquet")))], ignore_index=True).rename(columns={"credibleSetId": "studyLocusId"})  # noqa: E731
    F = get(set(al.cs), FE); genes = F[["studyLocusId", "geneId"]].copy(); F = F.merge(cand, on=["studyLocusId", "geneId"], validate="one_to_one"); tg = get(set(tr.studyLocusId), []); code, names = pd.factorize(F.studyLocusId); ch = F.chrom.astype(str).to_numpy()
    c = ds.dataset(str(D / "credible_set/00000000.parquet")).to_table(columns=["id", "chromosome"], filter=pc.field("id").isin(sorted(set(tr.studyLocusId)))).to_pandas(); cht = tr.studyLocusId.map(dict(zip(c.id, c.chromosome.astype(str)))).to_numpy(str)
    ix = pd.Series(np.arange(len(F)), index=pd.MultiIndex.from_arrays([F.studyLocusId, F.geneId])); at = dict(zip(names, range(len(names)))); C = pd.read_parquet(RES / "coloc_max.parquet"); C["src"] = C.cohort.map({"INTERVAL": "A", **{k: v for k, v in SRC.items() if v == "B"}}); y = tr.goldStandardSet.to_numpy(); ok = True
    k5 = tr.groupby("associationUnitId").studyLocusId.transform("nunique"); par = {"objective": "binary:logistic", "n_estimators": 300, "max_depth": 5, "min_child_weight": 10, "eta": .05, "subsample": .8, "colsample_bytree": .8, "reg_alpha": 1, "reg_lambda": 1.0, "scale_pos_weight": .8, "gamma": 0, "max_delta_step": 1, "eval_metric": "aucpr", "n_jobs": 8}
    for mod, pre in PRE.items():
        base = [f for f in FE if not f.startswith(pre)]; nw = [pre + x for x in NEW]; p = P[mod]; pos = ix.reindex(pd.MultiIndex.from_arrays([p.cs, p.called])).fillna(-1).astype(int).to_numpy(); cd = p.cs.map(at).to_numpy(); Y = np.empty((len(p), 2, len(R["seeds"])))
        for j, s in enumerate("AB"):
            z = C[(C.kind == mod) & (C.src == s)]; a = np.hstack([tr[base].to_numpy(np.float32), tr[["studyLocusId", "geneId"]].merge(four(tg, z, pre), how="left", on=["studyLocusId", "geneId"])[nw].to_numpy(np.float32)]); b = np.hstack([F[base].to_numpy(np.float32), F[["studyLocusId", "geneId"]].merge(four(genes, z, pre), how="left", on=["studyLocusId", "geneId"])[nw].to_numpy(np.float32)]); S = np.empty((len(F), len(R["seeds"])), np.float32)
            if np.isnan(a).any() or np.isnan(b).any():
                raise SystemExit("missing swapped feature")
            for h in np.unique(ch):
                k = cht != h; w = np.sqrt(np.minimum(1, 5 / k5[k].to_numpy(float))); w = w / w.mean()
                for i, sd in enumerate(R["seeds"]):
                    S[ch == h, i] = xgb.XGBClassifier(**par, random_state=sd).fit(a[k], y[k], sample_weight=w).predict_proba(b[ch == h])[:, 1]
            for i in range(S.shape[1]):
                best = np.full(len(names), -np.inf); np.maximum.at(best, code, S[:, i]); top = S[:, i] == best[code]; Y[:, j, i] = np.where(pos >= 0, top[np.maximum(pos, 0)], False) / np.bincount(code[top], minlength=len(names))[cd]
            print("fitted", mod, s, flush=True)
        res[mod] = {}
        for u in ("UKB", "FinnGen"):
            z = (p.u == u).to_numpy(); q = p[z].reset_index(drop=True); M = R["designs"][mod][u]; cells = {r: (q.ref == r).to_numpy() for r in "ABR"} | {f"{r}:{s}": ((q.ref == r) & (q.stratum == s)).to_numpy() for r in "AB" for s in ("own_only", "same", "different", "mixed")}; cells = {k: v for k, v in cells.items() if v.sum() >= 10}
            bt = boot2((Y[z, 0] - Y[z, 1])[:, None], Z.comps(q, ["body", "tss"]), cells); r = {"n_match": all(int(v.sum()) == M["n"][k] for k, v in cells.items())}; dm = dc = 0.0
            for nm, (a, b) in {"main": ("A", "B"), **{f"stratum_{s}": (f"A:{s}", f"B:{s}") for s in ("own_only", "same", "different", "mixed")}}.items():
                t = M[nm]
                if a not in bt or b not in bt:
                    r["n_match"] &= t is None; continue
                v = {"own_A": (bt[a][0][0], bt[a][1][:, 0]), "own_B": (-bt[b][0][0], -bt[b][1][:, 0])}; v["delta_match"] = tuple((v["own_A"][i] + v["own_B"][i]) / 2 for i in (0, 1)); e = {k: {"est": float(x[0]), "ci95": Z.q95(x[1])} for k, x in v.items()}; e["word"] = word(e); e["word_match"] = e["word"] == t["word"]; r[nm] = e
                for k in v:
                    hw = (t[k]["ci95"][1] - t[k]["ci95"][0]) / 2; dm = max(dm, abs(e[k]["est"] - t[k]["est"])); dc = max(dc, max(abs(g - h) for g, h in zip(e[k]["ci95"], t[k]["ci95"])) / hw if hw > 0 else 0)
            rb = float(100 * (Y[z, 0] - Y[z, 1])[cells["R"]].mean()); r["R_A_minus_B"] = {"est": rb, "main": M["contrasts"]["R:A-B"]["est"]}; dm = max(dm, abs(rb - M["contrasts"]["R:A-B"]["est"]))
            d = q[q.stratum == "different"]; ga, gb = (d[d.ref == k].set_index("i").called for k in "AB"); x = q[(q.ref == "R") & q.i.isin(ga.index)]; t3 = {"rows": len(x), "names_A_gene": int((x.called == x.i.map(ga)).sum()), "names_B_gene": int((x.called == x.i.map(gb)).sum())}; r["third_reference_counts_match"] = all(M["disagreement"].get("third_reference", {}).get(k, 0) == v for k, v in t3.items())
            r.update(max_abs_diff_pp=dm, ci_max_diff_in_half_widths=dc); r["ok"] = bool(r["n_match"] and dm < .02 and dc < .25 and r["third_reference_counts_match"] and all(v["word_match"] for v in r.values() if isinstance(v, dict) and "word_match" in v)); ok &= r["ok"]; res[mod][u] = r; print(mod, u, json.dumps({k: v for k, v in r.items() if not isinstance(v, dict)}), flush=True)
    e = res[R["primary_modality"]]["UKB"]["stratum_different"]; res["primary_confirmed_own"] = e["word"] == "reciprocal reversal"; res["all_match"] = bool(ok and res["maxima"]["ok"] and res["primary_confirmed_own"] == (R["registered_outcome_UKB"] == "confirmed"))
    json.dump(res, open(RES / "verify.json", "w"), indent=1, default=float); print("VERIFIED" if res["all_match"] else "VERIFICATION FAILED", flush=True); raise SystemExit(0 if res["all_match"] else 1)


if __name__ == "__main__":
    main()
