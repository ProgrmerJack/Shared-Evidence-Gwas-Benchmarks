"""v106_05 — P1 evaluation (Amendment 9): (1) validation gate: per validation EFO with a completed PoPS run, Pearson r
between recomputed PoPS and the ENCODE-rE2G benchmark POPS.Score (Weeks) over that trait's benchmark genes (symbol ->
Ensembl via the PoPS gene annotation); proceed only if median r >= 0.75 over >= 3 traits. (2) coverage: share of UKB
labelled loci (single call) whose EFO has PoPS. (3) A: PoPS top candidate vs nearest TSS, paired top-1 per source and
POOLED (stacked, 7 sources; per-source estimate if n >= 10), sensitivity without coding_own; (4) C: loci where the PoPS
top set and nearest set are disjoint. Gene-cluster bootstrap 2,000 (seed 20261217). Writes results/v106/p1.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v106/ (F22, F24); amendments named in its code: Amendment 10, Amendment 13, Amendment 9, Amendment 11.
  Inputs from earlier results (paths written in this file or its imports): v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv.
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v106_05_p1_eval.py  (logged runtime 3 s, logs/v117/v106_05_eval.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v106_05_p1_eval.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
import v102_lib as V  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v106"
SRC = V.SOURCES
N_BOOT = 2000


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def validation():
    vm = pd.read_csv(OUT / "p1_validation_map.tsv", sep="\t").dropna(subset=["efo"])
    e = pd.read_csv(REPO / "Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv", sep="\t", low_memory=False,
                    usecols=["Disease", "TargetGene", "POPS.Score"])
    ann = pd.read_csv(REPO / "tools/pops/example/data/utils/gene_annot_jun10.txt", sep="\t")
    uniq = ann.NAME.value_counts(); uniq = set(uniq.index[uniq == 1])  # Amendment 13: symbols with one Ensembl id only
    s2e = ann[ann.NAME.isin(uniq)].set_index("NAME").ENSGID.to_dict()
    out = {}
    for r in vm.itertuples(index=False):
        f = OUT / "pops" / r.efo / "pops.preds"
        rj = OUT / "pops" / r.efo / "run.json"
        if not (f.exists() and rj.exists() and json.load(open(rj)).get("status") == "ok"):
            continue
        p = pd.read_csv(f, sep="\t").set_index("ENSGID").PoPS_Score
        b = e[e.Disease == r.e2g_trait].dropna(subset=["POPS.Score"])
        nsc = b.groupby("TargetGene")["POPS.Score"].nunique()
        b = b[b.TargetGene.isin(nsc.index[nsc == 1])].drop_duplicates("TargetGene")  # genes with conflicting benchmark scores dropped
        b = b.assign(ens=b.TargetGene.map(s2e)).dropna(subset=["ens"])
        b = b[b.ens.isin(p.index)]
        if len(b) >= 20:
            out[r.e2g_trait] = {"efo": r.efo, "n_genes": int(len(b)), "pearson_r": round(corr(b["POPS.Score"], p.loc[b.ens]), 4),
                                "spearman_r": round(float(pd.Series(b["POPS.Score"].to_numpy()).corr(pd.Series(p.loc[b.ens].to_numpy()), method="spearman")), 4)}
    rs = [v["pearson_r"] for v in out.values()]
    gate = {"traits": out, "n_traits": len(rs), "median_r": float(np.median(rs)) if rs else None,
            "passes": bool(len(rs) >= 3 and np.median(rs) >= 0.75)}
    return gate


def load():
    L = pd.read_parquet(REPO / "results/v102/loci_UKB.parquet")
    c = pd.read_parquet(REPO / "results/v102/coloc_calls_UKB.parquet")
    L = L.merge(c, on="studyLocusId", how="left")
    L["call_pqtl_coloc"] = L.call_pqtl_coloc.apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    for col in ["nearest1", "nearest2", "l2g_top", "candidates"] + [f"call_{s}" for s in SRC]:
        L[col] = L[col].apply(lambda x: list(x) if x is not None else [])
    return L


def pops_top(L):
    cache, top = {}, []
    for efo, cand in zip(L.efo, L.candidates):
        if efo not in cache:
            f = OUT / "pops" / efo / "pops.preds"
            ok = f.exists() and (OUT / "pops" / efo / "run.json").exists() and json.load(open(OUT / "pops" / efo / "run.json")).get("status") == "ok"
            cache[efo] = pd.read_csv(f, sep="\t").set_index("ENSGID").PoPS_Score.to_dict() if ok else None
        sc = cache[efo]
        if sc is None:
            top.append(None); continue
        s = {g: sc[g] for g in cand if g in sc and np.isfinite(sc[g])}
        top.append(sorted(g for g, v in s.items() if v == max(s.values())) if s else [])
    return top, {k for k, v in cache.items() if v is not None}


def boot(d, cl_ids, seed):
    rng = np.random.default_rng(seed)
    u, inv = np.unique(cl_ids, return_inverse=True)
    out = []
    for _ in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float)
        if w.sum() > 0:
            out.append(np.sum(w * d) / w.sum())
    return [round(100 * float(np.percentile(out, 2.5)), 2), round(100 * float(np.percentile(out, 97.5)), 2)]


def decide(ci, better="PoPS better", null="no difference shown"):
    return better if ci[0] > 0 else ("nearest better" if ci[1] < 0 else null)


def main():
    res = {"validation": validation()}
    L = load()
    L["pops_top"], efos = pops_top(L)
    genes = [set(a) | set(b) | set(c) | set(d or []) | set().union(*[set(L[f"call_{s}"].iat[i]) for s in SRC])
             for i, (a, b, c, d) in enumerate(zip(L.nearest1, L.nearest2, L.l2g_top, L.pops_top))]  # PoPS top included (Amendment 13)
    cl = V.gene_clusters([list(g) for g in genes])
    lab_any = np.column_stack([(L[f"call_{s}"].str.len() == 1).to_numpy() for s in SRC]).any(1)
    has = L.pops_top.apply(lambda x: x is not None).to_numpy()
    res["coverage"] = {"efos_with_pops": len(efos), "labelled_loci": int(lab_any.sum()),
                       "labelled_with_pops": int((lab_any & has).sum()), "share": round(float((lab_any & has).mean() / lab_any.mean()), 4),
                       "per_source": {s: round(float(((L[f"call_{s}"].str.len() == 1).to_numpy() & has).sum() /
                                                     max(1, (L[f"call_{s}"].str.len() == 1).sum())), 4) for s in SRC}}
    if not res["validation"]["passes"]:
        res["note"] = "validation gate not passed: A/C not computed"
        json.dump(res, open(OUT / "p1.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float)); return
    scorable = set(pd.read_csv(REPO / "tools/pops/example/data/utils/gene_annot_jun10.txt", sep="\t").ENSGID)
    recA, recC = [], []
    for s in SRC:
        for i in np.nonzero((L[f"call_{s}"].str.len() == 1).to_numpy())[0]:
            pt = L.pops_top.iat[i]
            if not pt:
                continue
            c = L[f"call_{s}"].iat[i][0]; nr = L.nearest1.iat[i]
            ok = (c in scorable) and all(g in scorable for g in nr)  # Amendment 13 primary: genes PoPS can score
            yp = (1 / len(pt)) if c in pt else 0.0; yn = (1 / len(nr)) if c in nr else 0.0
            recA.append((s, i, yp - yn, yp, yn, ok))
            if not (set(pt) & set(nr)):
                recC.append((s, i, yp - yn, yp, yn, ok))
    cols = ["src", "i", "d", "yp", "yn", "scorable"]
    A_all = pd.DataFrame(recA, columns=cols); C_all = pd.DataFrame(recC, columns=cols)
    A, C = A_all[A_all.scorable], C_all[C_all.scorable]
    res["A"] = {}
    for s in SRC + ["POOLED", "POOLED_sens_excl_coding_own"]:
        sub = A if s == "POOLED" else (A[A.src != "coding_own"] if s.startswith("POOLED_sens") else A[A.src == s])
        if len(sub) < (1 if s.startswith("POOLED") else 10):
            continue
        ci = boot(sub.d.to_numpy(), cl[sub.i.to_numpy()], 20261217)
        res["A"][s] = {"n": int(len(sub)), "diff_pp": round(100 * sub.d.mean(), 2), "ci95_pp": ci, "pops_acc": round(sub.yp.mean(), 4),
                       "nearest_acc": round(sub.yn.mean(), 4), "decision": decide(ci)}
    for nm, df_, seed in (("A_sens_all_loci", A_all, 20261219), ("C_sens_all_loci", C_all, 20261220)):
        ci = boot(df_.d.to_numpy(), cl[df_.i.to_numpy()], seed)
        res[nm] = {"n": int(len(df_)), "diff_pp": round(100 * df_.d.mean(), 2), "ci95_pp": ci, "decision": decide(ci)}
    res["C"] = {}
    for s in SRC + ["POOLED"]:
        sub = C if s == "POOLED" else C[C.src == s]
        if len(sub) < (1 if s == "POOLED" else 10):
            continue
        ci = boot(sub.d.to_numpy(), cl[sub.i.to_numpy()], 20261218)
        res["C"][s] = {"n_discordant": int(len(sub)), "diff_pp": round(100 * sub.d.mean(), 2), "ci95_pp": ci,
                       "pops_acc": round(sub.yp.mean(), 4), "nearest_acc": round(sub.yn.mean(), 4), "decision": decide(ci, null="undecided")}
    json.dump(res, open(OUT / "p1.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
