"""v134_01 — Amendment 41, drug development: how many target-indication pairs are supported by one arm only, and could relative success tell the arms apart? NO launch outcome is read. L2G 22.09 at every OTG locus; L2G 25.12 (matched loci) and cS2G are counted by v134_03. Writes results/v134_downstream/drug_counts.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v134_downstream/ (F53); amendments named in its code: Amendment 41, Amendment 39.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v104, v105, v116_rs_confirm, v127_selection_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_12, Data/ot_gold_standards, Data/ot_gold_standards/gwas_gold_standards.191108.jsonl, Data/otg_22_09/l2g.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v134_downstream/v134_01_drug_counts.py  (logged runtime 17 s, logs/v134/v134_01.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v134/v134_01_drug_counts.py
End of reproduction notes.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import v134_lib as B  # noqa: E402

P1, P0 = 0.27, 0.11  # launch rates of supported and other pairs (published groups, as in v116)


def body_pick(start, gene, body):
    """position of each body gene within its locus (first one found); -1 if it is not a candidate row"""
    o = np.full((len(start) - 1), -1, np.int16)
    for i, (a, b, g) in enumerate(zip(start[:-1], start[1:], body)):
        h = [k for k, x in enumerate(gene[a:b]) if x in g]; o[i] = h[0] if h else -1
    return o


def forecast(D, A, n=400):
    """No outcome is read: launches are drawn. half_width: pairs supported by either arm launch at P1, others at P0. extreme: the arm named second is right at every pair it alone supports (P1) and the first is wrong at every pair it alone supports (P0):
    the largest difference the discordant pairs can make. by_accuracy: the pairs of one arm alone launch at P0 + a (P1 - P0), a = 52.4% (SHARED), 56.2% (LITTLE), 57.1% (PUBLISHED), 54.0% (BODY), the accuracies of F49 after the second check."""
    rng = np.random.default_rng(4); o = {}; acc = {"SHARED": .524, "LITTLE": .562, "PUBLISHED": .571, "BODY": .540}
    for a, b in (("SHARED", "LITTLE"), ("SHARED", "PUBLISHED"), ("SHARED", "BODY"), ("LITTLE", "BODY")):
        d = {"noise": [], "extreme": [], "by_accuracy": []}
        for i in range(n):
            x, y = A[a][i % len(A[a])], A[b][i % len(A[b])]; w = np.ones(x.size); base = np.where(x & y, P1, P0)
            for k, p in (("noise", np.where(x | y, P1, P0)), ("extreme", np.where(y, P1, P0)), ("by_accuracy", np.where(x & ~y, P0 + acc[a] * (P1 - P0), np.where(y & ~x, P0 + acc[b] * (P1 - P0), base)))):
                la = (rng.random(x.size) < p).astype(float); d[k].append(B.log_rs(x[None], la, w)[0] - B.log_rs(y[None], la, w)[0])
        h = 1.96 * np.nanstd(d["noise"], ddof=1); o[f"{a} - {b}"] = {"half_width": round(float(h), 3), "largest_possible": round(float(np.nanmean(d["extreme"])), 3), "expected_from_F49": round(float(np.nanmean(d["by_accuracy"])), 3), "ratio_largest": round(float(abs(np.nanmean(d["extreme"])) / h), 2), "ratio_expected": round(float(abs(np.nanmean(d["by_accuracy"])) / h), 2)}
    return o


def main():
    D = B.Drug(); res = {"pairs_in_clinic": len(D.T), "sets": {}}; L = pd.read_parquet(B.REPO / "results/v116_rs_confirm/loci.parquet"); L["key"] = L.study + "|" + L.lead; L = L.drop_duplicates("key").set_index("key")
    from v100_10_b1_benchmarks import genes_pc
    sy = genes_pc().set_index("gene").symbol.to_dict(); rng = np.random.default_rng(20261301); FAM = [("L2G 22.09, all OTG loci", "l2g22", "units_l2g22", "credit_l2g22", None)]
    for nm, f, u, c, g in FAM:
        z = np.load(B.OUT / f"picks_{f}.npz"); st, ge, pk = z["start"], z["gene"], z["pick"]; U = pd.read_parquet(B.OUT / f"{u}.parquet"); C = np.load(B.OUT / f"{c}.npz")["C"]; sym = np.array([sy.get(x, "") for x in ge]); grid = None
        if f == "l2g22":
            o = L.loc[z["key"]]; mesh = [set(B.lst(x)) for x in o.mesh]; ch = np.array([k.split("|")[1].split("_")[0] for k in z["key"]]); body = [set(B.lst(x)) for x in o.body_sym]
        D.link(mesh, st, sym, ch); S = D.support(pk); ans = S.shape[1]; cho = B.choose(C, U, "l2g", rng, B.ND, grid=grid); A = {a: D.arm(S, v) for a, v in cho.items()}; A["PUBLISHED"] = S[:, :1].T; bp = body_pick(st, sym, body); A["BODY"] = D.support(bp[:, None]).T; q = np.isin(np.arange(len(D.T)), D.p)
        r = {"loci_with_a_mesh_term": int(sum(map(bool, mesh))), "settings": ans, "pairs_whose_target_is_a_candidate_at_a_similar_indication": int(q.sum()), "supported_in_clinic": {a: round(float(v.sum(1).mean()), 1) for a, v in A.items()}, "discordant": {}}
        for a, b in (("SHARED", "LITTLE"), ("SHARED", "PUBLISHED"), ("SHARED", "BODY"), ("LITTLE", "BODY"), ("LITTLE", "PUBLISHED")):
            x, y = A[a], A[b]; r["discordant"][f"{a} - {b}"] = {"only_first": round(float((x & ~y).sum(1).mean()), 1), "only_second": round(float((~x & y).sum(1).mean()), 1), "genes": round(float(np.mean([len(set(D.T.gene[(x[i % len(x)] ^ y[i % len(y)])])) for i in range(50)])), 1)}
        r["forecast_log_rs"] = forecast(D, A); pick = {a: np.array([pk[np.arange(len(pk)), v[d][[B.CH.index(k) for k in ch]]] for d in range(20)]) for a, v in cho.items()}; r["loci_named_differently"] = {"SHARED - LITTLE": round(float((pick["SHARED"] != pick["LITTLE"]).mean()), 3), "SHARED - PUBLISHED": round(float((pick["SHARED"] != pk[:, 0]).mean()), 3), "SHARED - BODY": round(float((pick["SHARED"] != bp).mean()), 3)}
        if f == "l2g22":
            G = pd.read_parquet(B.OUT / "grid_l2g22.parquet"); W = np.vstack([[np.nan] * 3, G.to_numpy()]); r["mean_weights_position_variant_qtl"] = {a: np.nanmean(W[v.ravel()], 0).round(2).tolist() for a, v in cho.items()}; r["share_of_draws_choosing_the_published_model"] = {a: round(float((v == 0).mean()), 3) for a, v in cho.items()}
        res["sets"][nm] = r
    json.dump(res, open(B.OUT / "drug_counts.json", "w"), indent=1); print(json.dumps(res, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
