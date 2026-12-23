"""v141_02 — Amendment 49, label-free: supported target-indication pairs and how many rest only on a QTL-dependent L2G pick.
(a) Minikel 2024 (L2G 22.09 share, OTG loci): association rows placed on OTG 22.09 leads by v105 (same grouping key and year filter); at each
    lead, released top gene = highest y_proba_full_model, QTL-free top gene = highest y_proba_logo_molecularQTL (OTG's own model trained without the
    molecular-QTL feature group). Support as Minikel: similarity >= 0.8 (comb_norm) and, for OTG rows, L2G share >= 0.5; intOGen rows left out.
    merge2 is read ONLY through ti_uid, gene, indication_mesh_id, arow, assoc_source, comb_norm, l2g_share: no phase or launch column is read.
(b) Open Targets 26.12: GWAS credible sets whose released top gene has score >= 0.5 (Kohleick and Pietzner's threshold); target-disease pairs from the
    study's diseaseIds; QTL-dependent = top gene of the refit without QTL features differs (tops_2612.parquet); pQTL-driven = without pQTL differs.
Writes results/v141_released_l2g/supported.json and supported_pairs.parquet.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v141_released_l2g/ (F69); amendments named in its code: Amendment 49, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v105.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024/data, Data/ot_26_12/credible_set, Data/ot_26_12/study, Data/ot_gold_standards, Data/otg_22_09/l2g.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v141_released_l2g/v141_02_supported.py  (logged runtime 33 s, logs/v141/v141_02_supported.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v141/v141_02_supported.py
End of reproduction notes.
"""
import glob
import json
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v141_released_l2g"; MK = REPO / "Data/minikel2024/data"


def minikel():
    a = pd.read_csv(MK / "assoc.tsv.gz", sep="\t", low_memory=False, usecols=["arow", "gene", "source", "original_link", "pval", "af_gnomad_nfe", "beta", "odds_ratio", "year", "l2g_share", "l2g_rank"])
    a = a[(a.source == "OTG") & (a.year.between(2005, 2022) | a.year.isna())].copy(); a["study"] = a.original_link.str.rsplit("/", n=1).str[-1]
    a["gid"] = a.groupby(["study", "pval", "af_gnomad_nfe", "beta", "odds_ratio"], dropna=False).ngroup()
    L = pd.read_parquet(REPO / "results/v105/p2_loci.parquet", columns=["gid", "study", "lead", "placed"]); chk = a.drop_duplicates("gid").merge(L, on="gid", suffixes=("", "_v105"))
    gate = {"OTG association rows (years 2005-2022 or none)": len(a), "groups": int(a.gid.nunique()), "group study equals v105": bool((chk.study == chk.study_v105).all()), "groups placed": int(L.placed.sum())}
    L = L[L.placed & L.lead.notna()].copy(); x = L.lead.str.split("_", expand=True); L["chrom"], L["pos"], L["ref"], L["alt"] = x[0], x[1].astype(int), x[2], x[3]
    keys = set(zip(L.study, L.chrom, L.pos, L.ref, L.alt)); T = []
    for f in sorted(glob.glob(str(REPO / "Data/otg_22_09/l2g/*.parquet"))):
        t = pd.read_parquet(f, columns=["study_id", "chrom", "pos", "ref", "alt", "gene_id", "y_proba_full_model", "y_proba_logo_molecularQTL"]); t["chrom"] = t.chrom.astype(str)
        T.append(t[[k in keys for k in zip(t.study_id, t.chrom, t.pos, t.ref, t.alt)]])
    T = pd.concat(T, ignore_index=True); k5 = ["study_id", "chrom", "pos", "ref", "alt"]; T["share"] = T.y_proba_full_model / T.groupby(k5).y_proba_full_model.transform("sum")
    top = T.sort_values(k5 + ["y_proba_full_model", "gene_id"], ascending=[True] * 5 + [False, True]).drop_duplicates(k5).set_index(k5)
    noq = T.sort_values(k5 + ["y_proba_logo_molecularQTL", "gene_id"], ascending=[True] * 5 + [False, True]).drop_duplicates(k5).set_index(k5)
    L = L.set_index(["study", "chrom", "pos", "ref", "alt"]); L.index.names = k5; L["top"] = top.gene_id.reindex(L.index).to_numpy(); L["share_top"] = top.share.reindex(L.index).to_numpy(); L["top_noq"] = noq.gene_id.reindex(L.index).to_numpy()
    L["qtl_dependent"] = L.top != L.top_noq; L = L.reset_index()[["gid", "top", "share_top", "top_noq", "qtl_dependent"]]
    from v100_10_b1_benchmarks import genes_pc  # noqa: E402
    sym = genes_pc().drop_duplicates("gene").set_index("gene").symbol.to_dict(); L["top_sym"] = L.top.map(sym)
    a = a.merge(L, on="gid", how="left"); s = a[a.l2g_share >= .5]
    gate.update({"rows with share >= 0.5": len(s), "of these placed with 22.09 scores": int(s.top.notna().sum()), "Minikel gene = 22.09 top gene, %": round(100 * float((s.gene == s.top_sym)[s.top.notna()].mean()), 2),
                 "22.09 share of the top gene >= 0.5, %": round(100 * float((s.share_top >= .5)[s.top.notna()].mean()), 2)})
    dep = dict(zip(a.arow, a.qtl_dependent)); ok = dict(zip(a.arow, a.top.notna() & (a.gene == a.top_sym)))
    m = pd.read_csv(MK / "merge2.tsv.gz", sep="\t", low_memory=False, usecols=["ti_uid", "gene", "indication_mesh_id", "arow", "assoc_source", "comb_norm", "l2g_share"])
    m = m[(m.comb_norm >= .8) & (m.assoc_source != "intOGen") & ((m.assoc_source != "OTG") | (m.l2g_share >= .5))].copy()
    m["otg"] = m.assoc_source == "OTG"; m["dep"] = m.arow.map(dep); m["placed"] = m.arow.map(ok).fillna(False).astype(bool)
    g = m.groupby("ti_uid").agg(n=("arow", "size"), any_other=("otg", lambda v: (~v).any()), otg=("otg", "sum"), placed=("placed", "sum"), dep=("dep", lambda v: int((v == True).sum())))  # noqa: E712
    res = {"gate": gate, "supported T-I pairs (sim >= 0.8; OTG share >= 0.5; no intOGen)": len(g), "Minikel stats: T-I with sim >= 0.8 (all) / meeting default criteria": [2166, 749],
           "pairs with OTG support": int((g.otg > 0).sum()), "pairs supported by OTG alone": int(((g.otg > 0) & ~g.any_other).sum()),
           "OTG-alone pairs, every OTG row placed": int(((g.otg > 0) & ~g.any_other & (g.placed == g.otg)).sum()),
           "OTG-alone pairs resting ONLY on QTL-dependent picks (every OTG row placed and QTL-dependent)": int(((g.otg > 0) & ~g.any_other & (g.placed == g.otg) & (g.dep == g.otg)).sum()),
           "pairs with at least one QTL-dependent OTG row": int((g.dep > 0).sum())}
    return res, g.reset_index().assign(source="minikel")


def ot2612():
    T = pd.read_parquet(OUT / "tops_2612.parquet", columns=["credibleSetId", "gene_FULL", "score_rel", "gene_noQ", "gene_noP"]).rename(columns={"gene_FULL": "gene_rel"}); T = T[T.score_rel >= .5]  # ties by distance to the gene body
    cs = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_26_12/credible_set/*.parquet"))), format="parquet").to_table(columns=["id", "studyId", "studyType"], filter=pc.field("id").isin(T.credibleSetId.tolist())).to_pandas()
    st = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_26_12/study/*.parquet"))), format="parquet").to_table(columns=["studyId", "studyType", "diseaseIds"]).to_pandas(); st = st[st.studyType == "gwas"]
    T = T.merge(cs.rename(columns={"id": "credibleSetId"})[["credibleSetId", "studyId"]], on="credibleSetId").merge(st[["studyId", "diseaseIds"]], on="studyId")
    T = T.explode("diseaseIds").dropna(subset=["diseaseIds"]); T["dep"] = T.gene_noQ != T.gene_rel; T["depP"] = T.gene_noP != T.gene_rel
    g = T.groupby(["gene_rel", "diseaseIds"]).agg(n=("credibleSetId", "nunique"), dep=("dep", "sum"), depP=("depP", "sum"), rows=("dep", "size")).reset_index()
    res = {"GWAS credible sets with released top >= 0.5 and a disease": int(T.credibleSetId.nunique()), "target-disease pairs": len(g), "QTL-dependent credible sets, %": round(100 * float(T.drop_duplicates("credibleSetId").dep.mean()), 2),
           "pairs resting ONLY on QTL-dependent picks": int((g.dep == g.rows).sum()), "of these, every pick pQTL-driven": int(((g.dep == g.rows) & (g.depP == g.rows)).sum()),
           "pairs with at least one QTL-dependent pick": int((g.dep > 0).sum())}
    return res, g.rename(columns={"gene_rel": "gene", "diseaseIds": "disease"}).assign(source="ot2612")


def main():
    import sys
    sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline")); r1, g1 = minikel(); r2, g2 = ot2612()
    pd.concat([g1, g2], ignore_index=True).astype({c: str for c in ("ti_uid", "gene", "disease") if c in g1.columns or c in g2.columns}).to_parquet(OUT / "supported_pairs.parquet", index=False)
    json.dump({"minikel_2209": r1, "ot_2612": r2}, open(OUT / "supported.json", "w"), indent=1, default=int); print(json.dumps({"minikel_2209": r1, "ot_2612": r2}, indent=1, default=int))


if __name__ == "__main__":
    main()
