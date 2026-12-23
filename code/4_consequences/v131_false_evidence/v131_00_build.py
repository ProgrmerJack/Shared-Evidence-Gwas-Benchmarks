"""v131_00 — loci, candidates, labels and movable genes for Amendment 38. No method's pick is read and nothing is scored.
Labels: frozen v114 calls (pqtl = UKB-PPP, eqtl and sqtl = union of studies), v117 calls by source (gtex, eother, sun = Sun 2018), 26.12 calls by the v123 rule (pqtl26, eqtl26, sqtl26); single call among the candidates.
Reference: panel of Amendment 36 (burden, CRISPRi, Mendelian, metabolite; trait filter at most 25% coincidental labels by the strict, closed-form share), rows at the v102 loci of UKB and FinnGen.
Writes results/v131_false_evidence/{master,labels,reference}.parquet and counts.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v131_false_evidence/ (F48, F54, F57); amendments named in its code: Amendment 38, Amendment 36, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v122_second_method, v123_swap_2612, v129_true_value.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v131_false_evidence/v131_00_build.py  (logged runtime 30 s, logs/v131/v131_00_build.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/26_v131/v131_00_build.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v131_lib import KINDS, MODES, OUT, REPO, Mover  # noqa: E402
import v113_lib as T  # noqa: E402
import v117_lib as X  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402

K = {"pqtl": ["pqtl"], "eqtl": ["eqtl", "sceqtl"], "sqtl": ["sqtl", "tuqtl", "scsqtl", "sctuqtl"]}; TAU = 0.25


def qtl_genes():
    """Genes with a QTL credible set of their own that is not flagged trans, by kind and release."""
    f = lambda p, c, q=None: ds.dataset(sorted(glob.glob(str(p))), format="parquet").to_table(columns=c, filter=q).to_pandas()  # noqa: E731
    s = f(T.M.OT / "study_25.12/*.parquet", ["studyId", "studyType", "projectId", "geneId"], (pc.field("studyType") != "gwas") & pc.field("geneId").is_valid()).drop_duplicates("studyId").set_index("studyId")
    c = f(T.M.OT / "credible_set_25.12/*.parquet", ["studyId", "isTransQtl"], pc.field("studyType") != "gwas"); c = c[c.isTransQtl.ne(True)].drop_duplicates("studyId"); x = s.reindex(c.studyId).dropna(subset=["geneId"])
    G = {k: set(x.geneId[x.studyType.isin(v)]) for k, v in K.items()}; G["gtex"] = set(x.geneId[(x.studyType == "eqtl") & (x.projectId == "GTEx")]); G["any"] = G["pqtl"] | G["eqtl"] | G["sqtl"]
    D = REPO / "Data/ot_26_12"; s = f(D / "study/*.parquet", ["studyId", "studyType", "geneId"], (pc.field("studyType") != "gwas") & pc.field("geneId").is_valid()).drop_duplicates("studyId").set_index("studyId")
    t = ds.dataset(str(D / "credible_set/00000000.parquet")).to_table(columns=["studyId", "qualityControls"], filter=pc.field("studyType") != "gwas"); fl = t["qualityControls"].combine_chunks(); par = pc.list_parent_indices(fl).to_numpy(); tr = np.zeros(t.num_rows, bool); tr[par[pc.equal(pc.list_flatten(fl), "Trans QTL").to_numpy(zero_copy_only=False)]] = True
    x = s.reindex(pd.unique(t["studyId"].to_pandas()[~tr])).dropna(subset=["geneId"]); G.update({f"{k}26": set(x.geneId[x.studyType.isin(v)]) for k, v in K.items()}); return G


def main():
    G = qtl_genes(); gp = genes_pc().drop_duplicates("gene").set_index("gene"); print({k: len(v & set(gp.index)) for k, v in G.items()}, flush=True); P9 = pd.read_parquet(REPO / "results/v129_true_value/panel.parquet"); P9 = P9[(P9.type == "crispri") | (P9.trait_chance / P9.trait_labels <= TAU)]; P9 = P9[P9.groupby(["id", "trait"]).gene.transform("nunique") == 1]
    m26 = pd.read_parquet(REPO / "results/v123_swap_2612/map.parquet").set_index("studyLocusId").cs26; C = pd.read_parquet(REPO / "results/v123_swap_2612/coloc_max.parquet"); C = C[C.cis & (C.h4 >= .8)]; call26 = {f"{k}26": C[C.kind.isin(v) & ((k != "pqtl") | (C.cohort == "UKB_PPP_EUR"))].groupby("studyLocusId").geneId.agg(set).to_dict() for k, v in K.items()}; del C
    v117 = {"gtex": X.calls("eqtl")["A"], "eother": X.calls("eqtl")["B"], "sun": X.calls("pqtl")["B"]}; rows, refs, loc = [], [], []
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["studyLocusId", "efo", "chrom", "pos", "candidates", "nearest_body", "nearest1"]); q = pd.read_parquet(REPO / f"results/v114_l2g_matrix/qtl_calls_{u}.parquet").set_index("studyLocusId").loc[L.studyLocusId]; s26 = L.studyLocusId.map(m26); cs = [set(x) for x in L.candidates]
        for k in ("pqtl", "eqtl", "sqtl", "gtex", "eother", "sun", "pqtl26", "eqtl26", "sqtl26"):
            c = [list(x) if x is not None else [] for x in q[f"call_{k}_coloc"]] if k in K else [sorted(v117[k].get(s, set()) & a) for s, a in zip(L.studyLocusId, cs)] if k in v117 else [sorted(call26[k].get(s, set()) & a) if isinstance(s, str) else [] for s, a in zip(s26, cs)]
            i = np.array([len(x) == 1 for x in c]).nonzero()[0]; rows.append(pd.DataFrame({"u": u, "i": i, "label": k, "called": [c[j][0] for j in i]}))
        first = L.drop_duplicates("studyLocusId").reset_index(); r = P9.merge(first[["studyLocusId", "index"]].rename(columns={"studyLocusId": "id", "index": "i"}), on="id"); refs.append(pd.DataFrame({"u": u, "i": r.i, "label": r.type, "called": r.gene, "trait": r.trait, "chance": np.where(r.type == "crispri", 0.0, np.minimum(1, r.trait_chance / r.trait_labels))})); loc.append(L.assign(u=u, i=np.arange(len(L)), cs26=s26))
    L = pd.concat(loc, ignore_index=True); key = L.set_index(["u", "i"]); R, F = pd.concat(rows, ignore_index=True), pd.concat(refs, ignore_index=True)
    for d in (R, F):
        x = key.loc[pd.MultiIndex.from_frame(d[["u", "i"]])]; d["studyLocusId"], d["cs26"], d["chrom"], d["efo"] = x.studyLocusId.to_numpy(), x.cs26.to_numpy(), x.chrom.astype(str).to_numpy(), x.efo.to_numpy(); d["body"] = [sorted(v) for v in x.nearest_body]; d["tss"] = [sorted(v) for v in x.nearest1]
    F = F[[g in set(c) for g, c in zip(F.called, key.loc[pd.MultiIndex.from_frame(F[["u", "i"]])].candidates)]].drop_duplicates(["u", "studyLocusId", "trait", "label", "called"]).reset_index(drop=True)
    use = set(R.studyLocusId) | set(F.studyLocusId); e = L[L.studyLocusId.isin(use)].drop_duplicates("studyLocusId"); M = e[["studyLocusId", "pos", "candidates"]].explode("candidates").rename(columns={"candidates": "gene"}); g = gp.loc[M.gene]; a, b, p = g.start.to_numpy(), g.end.to_numpy(), M.pos.to_numpy(); M["dbody"] = np.where((a <= p) & (p <= b), 0, np.minimum(np.abs(a - p), np.abs(b - p))); M["dtss"] = np.abs(g.tss.to_numpy() - p)
    M = M.sort_values(["studyLocusId", "dbody", "dtss", "gene"]); M["rank"] = M.groupby("studyLocusId").cumcount(); M = M.sort_values(["studyLocusId", "gene"]).reset_index(drop=True)
    for k in KINDS:
        M[f"q_{k}"] = M.gene.isin(G[k])
    M.drop(columns="pos").to_parquet(OUT / "master.parquet", index=False); R.to_parquet(OUT / "labels.parquet", index=False); F.to_parquet(OUT / "reference.parquet", index=False)
    v = pd.read_parquet(REPO / "results/v122_second_method/rows.parquet", columns=["u", "i", "source", "called"]); chk = {}
    for a, b in (("gtex", "eqtl_gtex"), ("eother", "eqtl_other"), ("pqtl", "pqtl_coloc"), ("sqtl", "sqtl_coloc")):
        z = v[v.source == b].merge(R[R.label == a], on=["u", "i"], how="outer", suffixes=("", "_n"), indicator=True); chk[a] = {"rows_v122": int((v.source == b).sum()), "same": int((z.called == z.called_n).sum()), "only_one_side": int((z._merge != "both").sum())}
    V = Mover(M); kind = {"pqtl": "pqtl", "eqtl": "eqtl", "sqtl": "sqtl", "gtex": "gtex", "pqtl26": "pqtl26", "eqtl26": "eqtl26", "sqtl26": "sqtl26"}; o = {"label_gate_against_v122": chk, "master_rows": len(M), "loci": int(M.studyLocusId.nunique()), "labels": {}, "reference": {}}
    for (u, l), d in R.groupby(["u", "label"]):
        r = V.row(d.studyLocusId, d.called); x = {"rows": len(d), "genes": int(d.called.nunique())}
        if l in kind:
            for m in MODES:
                t = V.dest(m, kind[l], 0)[r]; ok = t != r; x[m] = {"movable": int(ok.sum()), "real_label_is_nearest_pct": round(100 * float((V.rank[r][ok] == 0).mean()), 1), "false_label_is_nearest_pct": round(100 * float((V.rank[t][ok] == 0).mean()), 1), "label_gene_flagged_pct": round(100 * float(V.elig[kind[l]][r].mean()), 1)}
        o["labels"][f"{u}|{l}"] = x; print(u, l, json.dumps(x), flush=True)
    for (u, l), d in F.groupby(["u", "label"]):
        o["reference"][f"{u}|{l}"] = {"rows": len(d), "genes": int(d.called.nunique()), "chance": round(float(d.chance.mean()), 3)}; print(u, l, o["reference"][f"{u}|{l}"])
    json.dump(o, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(chk))


if __name__ == "__main__":
    main()
