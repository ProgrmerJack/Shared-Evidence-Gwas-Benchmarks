"""v138_01 — Amendment 46: candidates, truth flags and colocalisation calls for the signals of v138_00, with the gated implementation of Amendment 44 (v136_01.coloc: every released pair reproduced). Probability on variants that are in no Open Targets
credible set, or not released (ARIC), is kept as one unnamed variant, so the sums of the formula are right; it can colocalise with nothing. Also: gate of the ARIC truncation on UKB-PPP and Sun 2018 sets whose best variant has PIP above 0.5.
Writes results/v138_replication/{loci,cand,calls}.parquet, coloc.parquet, gate_truncation.json, counts.json. Nothing is compared with a pick.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v138_replication/ (F65); amendments named in its code: Amendment 46, Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v125_qtl_new_labels, v136_real_errors.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/target, Data/ot_25_12/variant, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v138_replication/v138_01_build.py  (logged runtime 2 min, logs/v138/v138_01_build.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v138/v138_01_build.py
End of reproduction notes.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v138_replication"; OLD = REPO / "results/v136_real_errors"; sys.path[:0] = [str(REPO / "code/4_consequences/v136_real_errors"), str(REPO / "code/2_evidence_sharing/v117_v118_swap"), str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
import v136_00_loci as L0  # noqa: E402
import v136_01_features as F0  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402

KINDS = {"gtex": lambda C: (C.kind == "eqtl") & (C.project == "GTEx"), "eother": lambda C: (C.kind == "eqtl") & (C.project != "GTEx"), "eqtl": lambda C: C.kind.isin(["eqtl", "sceqtl"]), "sqtl": lambda C: C.kind.isin(["sqtl", "tuqtl", "scsqtl", "sctuqtl"])}


def calls(C, cand):
    C = C[C.cis & (C.h4 >= .8) & C.geneId.notna()]; k = set(cand.studyLocusId + "|" + cand.gene); C = C[(C.studyLocusId + "|" + C.geneId).isin(k)]; o = []
    for s, f in KINDS.items():
        g = C[f(C)].groupby("studyLocusId").geneId.agg(lambda v: sorted(set(v))).rename("genes").reset_index(); g["source_e"] = s; o.append(g)
    return pd.concat(o, ignore_index=True)


def candidates(S):
    g = genes_pc(); by = {c: x.sort_values("tss") for c, x in g.drop_duplicates("gene").groupby("chrom")}; o = []
    for s, c, p in zip(S.studyLocusId, S.chromosome.astype(str), S.position):
        x = by[c]; t = x.tss.to_numpy(); x = x.iloc[np.searchsorted(t, p - 500_000):np.searchsorted(t, p + 500_000, side="right")]; a, b = x.start.to_numpy(), x.end.to_numpy(); o.append(pd.DataFrame({"studyLocusId": s, "gene": x.gene.to_numpy(), "dbody": np.where((a <= p) & (p <= b), 0, np.minimum(np.abs(a - p), np.abs(b - p))), "dtss": np.abs(x.tss.to_numpy() - p)}))
    K = pd.concat(o, ignore_index=True).sort_values(["studyLocusId", "dbody", "dtss", "gene"]); K["rank"] = K.groupby("studyLocusId").cumcount(); return K.sort_values(["studyLocusId", "gene"]).reset_index(drop=True)


def main():
    S = pd.read_parquet(OUT / "signals.parquet").rename(columns={"set": "studyLocusId"}); V = pd.read_parquet(OUT / "var.parquet").rename(columns={"set": "studyLocusId"}); K = candidates(S); ok = set(K.studyLocusId + "|" + K.gene); S = S[(S.studyLocusId + "|" + S.gene).isin(ok)].reset_index(drop=True); K = K[K.studyLocusId.isin(set(S.studyLocusId))].reset_index(drop=True); V = V[V.studyLocusId.isin(set(S.studyLocusId))]
    tot = np.where(S.study.str.startswith("ARIC"), 1.0, S.pip_sum); rest = np.maximum(tot - S.studyLocusId.map(V.groupby("studyLocusId").pip.sum()).fillna(0), 0); R = pd.DataFrame({"studyLocusId": S.studyLocusId, "variantId": "rest|" + S.studyLocusId, "pip": rest})
    # truncation gate: UKB-PPP and Sun 2018 sets with a best variant above 0.5, cut to that variant as ARIC's are
    v = pd.read_parquet(OLD / "var.parquet"); l = pd.read_parquet(OLD / "loci.parquet", columns=["studyLocusId", "source"]); v = v[v.studyLocusId.isin(set(l.studyLocusId))]; t = v.sort_values("pip", ascending=False).drop_duplicates("studyLocusId"); t = t[t.pip > .5]; tr = pd.concat([t.assign(studyLocusId="T|" + t.studyLocusId), pd.DataFrame({"studyLocusId": "T|" + t.studyLocusId, "variantId": "rest|" + t.studyLocusId, "pip": 1 - t.pip})]); C = F0.annotate(F0.coloc(pd.concat([V, R, tr], ignore_index=True))); a = C[C.studyLocusId.str.startswith("T|")].copy(); C = C[~C.studyLocusId.str.startswith("T|")]; C.to_parquet(OUT / "coloc.parquet", index=False)
    k0 = pd.read_parquet(OLD / "cand.parquet", columns=["studyLocusId", "gene"]); a["studyLocusId"] = a.studyLocusId.str[2:]; n = calls(a, k0); o = pd.read_parquet(OLD / "calls.parquet", columns=["studyLocusId", "source_e", "genes"]); o = o[o.studyLocusId.isin(set(t.studyLocusId))]; m = o.merge(n, on=["studyLocusId", "source_e"], how="outer", suffixes=("_full", "_cut")); G = {"sets": len(t)}
    for s in KINDS:
        q = m[m.source_e == s]; f, c = [list(x) if isinstance(x, (list, np.ndarray)) else [] for x in q.genes_full], [list(x) if isinstance(x, (list, np.ndarray)) else [] for x in q.genes_cut]; one = [len(x) == 1 for x in f]; G[s] = {"loci with a call, full sets": sum(map(bool, f)), "cut sets": sum(map(bool, c)), "same genes": sum(x == y for x, y in zip(f, c)), "single calls, full": sum(one), "of these the same single call after the cut": sum(w and x == y for w, x, y in zip(one, f, c)), "another single gene after the cut": sum(w and len(y) == 1 and x != y for w, x, y in zip(one, f, c)), "single after the cut, not before": sum((not w) and len(y) == 1 for w, y in zip(one, c))}
    json.dump(G, open(OUT / "gate_truncation.json", "w"), indent=1); print(json.dumps(G, indent=1), flush=True)
    W = L0.consequences(set(V.variantId)); alt = W[[any(x in L0.ALTER for x in str(c).split("|")) for c in W.cons]][["variantId", "gene"]].drop_duplicates(); p = V.merge(alt, on="variantId").groupby(["studyLocusId", "gene"]).pip.sum().rename("pip_alter").reset_index(); K = K.merge(p, on=["studyLocusId", "gene"], how="left").fillna({"pip_alter": 0.0}); P = {}
    for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/target/*.parquet"))):
        for r in ds.dataset(f, format="parquet").to_table(columns=["id", "homologues"], filter=pc.field("biotype") == "protein_coding").to_pylist():
            P[r["id"]] = {h["targetGeneId"] for h in r["homologues"] or [] if h["speciesId"] == "9606" and "paralog" in h["homologyType"]}
    tg = dict(zip(S.studyLocusId, S.gene)); K["truth"] = K.gene == K.studyLocusId.map(tg); K["para"] = [g in P.get(tg[s], ()) for s, g in zip(K.studyLocusId, K.gene)]; S["cod_true"] = S.studyLocusId.map(K[K.truth].set_index("studyLocusId").pip_alter); S["rank_true"] = S.studyLocusId.map(K[K.truth].set_index("studyLocusId")["rank"]); q = S.sort_values(["chromosome", "position"]); S["block"] = ((q.chromosome != q.chromosome.shift()) | (q.position - q.position.shift() > 1_000_000)).cumsum().reindex(S.index)
    D = calls(C, K); D["single"] = D.genes.str.len() == 1; D["called"] = [x[0] if len(x) == 1 else None for x in D.genes]; D["truth"] = D.studyLocusId.map(tg); D["wrong"] = D.single & (D.called != D.truth); S.to_parquet(OUT / "loci.parquet", index=False); K.to_parquet(OUT / "cand.parquet", index=False); D.to_parquet(OUT / "calls.parquet", index=False); N = {}; d = D[D.source_e == "gtex"].merge(S, on="studyLocusId")
    for s, x in S.groupby("study"):
        y = d[d.study == s]; w = y[y.wrong]; N[s] = {"signals": len(x), "genes": int(x.gene.nunique()), "nearest_is_true_pct": round(100 * float((x.rank_true == 0).mean()), 1), "GTEx any call": len(y), "single": int(y.single.sum()), "wrong": len(w), "wrong, genes": int(w.gene.nunique()), "wrong, blocks": int(w.block.nunique()), "wrong, genes not in UKB-PPP": int(w.gene[~w.gene_in_UKB].nunique())}; print(s, json.dumps(N[s]), flush=True)
    json.dump(N, open(OUT / "counts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
