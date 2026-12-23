"""v124_00 - one table of element-gene links (significant expression DECREASE after CRISPRi) from public screens other than the ENCODE-rE2G K562 training set.
No method output is read. Each screen keeps its authors' own significance threshold. hg38; elements are 0-based half-open.
Columns: dataset, cell, chrom, start, end, gene (Ensembl, protein-coding GENCODE v38), effect (log2 fold change, or minus the fractional decrease), promoter
(element overlaps the 500-bp window of any protein-coding TSS, the ENCODE rule). Writes results/v124_crispr_labels/{links.parquet, elements.parquet, harmonise.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v124_crispr_labels/ (F40); amendments named in its code: Amendment 31, Amendment 32.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v124_crispr_labels/v124_00_harmonise.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/21_v124/v124_00_harmonise.py
End of reproduction notes.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))
from v100_10_b1_benchmarks import genes_pc  # noqa: E402

D, OUT = REPO / "Data", REPO / "results/v124_crispr_labels"
IG = D / "crispr_igvf_2026"


def region(s):
    m = s.astype(str).str.extract(r"^chr([0-9XY]+):(\d+)-(\d+)")
    return m[0], pd.to_numeric(m[1]), pd.to_numeric(m[2])


def frame(ds_, cell, reg, gene, symbol, effect, hit):
    c, a, b = region(reg)
    return pd.DataFrame({"dataset": ds_, "cell": cell, "chrom": c.to_numpy(), "start": a.to_numpy(), "end": b.to_numpy(), "gene": np.asarray(gene, object) if gene is not None else None,
                         "symbol": np.asarray(symbol, object) if symbol is not None else None, "effect": np.asarray(effect, float), "hit": np.asarray(hit, bool)})


def crc():
    d = pd.read_excel(D / "crispr_crc_law2026/72225217", header=None); h = d.index[d.apply(lambda r: r.astype(str).str.contains("TSS", case=False).any() and r.notna().sum() > 10, axis=1)][0]
    d.columns = d.loc[h]; d = d.loc[h + 1:].reset_index(drop=True); return d


def load():
    out = []
    d = crc(); out.append(("columns_crc", list(map(str, d.columns))))
    c = {k.lower(): k for k in map(str, d.columns)}; d.columns = list(map(str, d.columns))
    rc = next(k for k in d if d[k].astype(str).str.match(r"^chr[0-9XY]+[:\-_]\d+").mean() > .9)
    lf = next(v for k, v in c.items() if "fold" in k or "logfc" in k); gi = next((k for k in d if d[k].astype(str).str.match(r"^ENSG").mean() > .9), None)
    gs = next((v for k, v in c.items() if k in ("gene", "gene name", "gene_name", "gene symbol", "symbol")), None)
    out.append(frame("CRC_HT29", "HT29", d[rc].astype(str).str.replace(r"^(chr\w+)[:\-_](\d+)[\-_](\d+).*", r"\1:\2-\3", regex=True), d[gi].str.split(".").str[0] if gi else None, d[gs] if gs else None, d[lf], np.ones(len(d), bool)))
    for a, n, cell in (("IGVFFI1168JUYR", "CAD_SMC_TAP", "HCASMC"), ("IGVFFI3434YAPX", "CAD_SMC_9p21", "HCASMC"), ("IGVFFI0957PYTA", "K562_random_TAP", "K562"), ("IGVFFI4773CPYN", "WTC11_random_TAP", "WTC11 iPSC"),
                       ("IGVFFI9246AJEK", "EC_TAP", "iPSC-EC day 0"), ("IGVFFI7195XKBC", "EC_TAP", "iPSC-EC day 2"), ("IGVFFI6600VCYY", "EC_TAP", "iPSC-EC day 4")):
        d = pd.read_csv(IG / f"{a}.tsv.gz", sep="\t", low_memory=False); d = d[d.type != "positive control"]; e = pd.to_numeric(d.sceptre_log2_fc, errors="coerce")
        out.append(frame(n, cell, d.intended_target_name, d.gene_id, d.gene_symbol, e, (d.significant.astype(str).str.upper() == "TRUE") & (e < 0)))
    d = pd.read_csv(IG / "IGVFFI5903QAWP.tsv.gz", sep="\t"); out.append(frame("CRC_HCT116_TAP", "HCT116", d.name_hg38, d.TargetGeneID, d.TargetGene, -d["EnhancerEffect.noAux"], d.Significant.astype(str).str.upper().eq("TRUE") & (d["EnhancerEffect.noAux"] > 0)))
    d = pd.read_csv(IG / "IGVFFI6296RCJK.tsv.gz", sep="\t"); out.append(frame("HFF1_stiffness", "HFF-1 fibroblast", d.intended_target_name, d.ensembl_id, d.gene_symbol, d.avg_log2FC, (d.p_val_adj < .05) & (d.avg_log2FC < 0)))
    for a, n, cell in (("IGVFFI4728DVBQ", "K562_essential_DHS", "K562"), ("IGVFFI4093WUVB", "MHC", "K562"), ("IGVFFI9490RJAU", "MHC", "WTC11 iPSC"), ("IGVFFI4766SRSA", "MHC", "neural stem cell")):
        d = pd.read_csv(IG / f"{a}.tsv.gz", sep="\t"); out.append(frame(n, cell, d.intended_target_name, d.ensembl_id, d.gene_symbol, d.FRACTEL_effect_size, (d.FRACTEL_pval_fdr_corr < .1) & (d.FRACTEL_effect_size < 0)))
    d = pd.read_excel(D / "crispr_astro_2025/41593_2025_2154_MOESM5_ESM.xlsx", sheet_name="3A_EnhancerGenePairDE"); out.append(frame("ASTRO_NHA", "primary astrocyte", d.EnhancerCoord, d.GeneID, d.GeneSymbol, d.log2FC, d.Hit.astype(str).str.upper().eq("TRUE") & (d.log2FC < 0)))
    g = pd.read_excel(D / "crispr_tcell_aldacatalinas2024/13059_2024_3176_MOESM2_ESM.xlsx", header=2).drop_duplicates("target").set_index("target")
    d = pd.read_excel(D / "crispr_tcell_aldacatalinas2024/13059_2024_3176_MOESM3_ESM.xlsx", header=None); h = d.index[d[0].astype(str).str.fullmatch("pair_tgt|target")][0]; d.columns = d.loc[h].astype(str); d = d.loc[h + 1:]
    d = d[d.target.isin(g.index[~g["class"].isin(["TSS", "NT"])])]; r = d.target.map(lambda t: f"{g.target_chr[t]}:{int(g.target_start[t])}-{int(g.target_end[t])}")
    out.append(("columns_alda", list(d.columns))); gid = next(k for k in d if d[k].astype(str).str.match("^ENSG").mean() > .9)
    out.append(frame("TCELL_crisprQTL", "primary CD4 T cell", r, d[gid], None, pd.to_numeric(d.logFC_summary, errors="coerce"), (pd.to_numeric(d.FDR) < .05) & d.tier.isin(["high", "medium"]) & (d.direction == "down")))
    f = D / "crispr_tcell_ho2025/41588_2025_2301_MOESM4_ESM.xlsx"
    for a, b, n in (("19. scCRISPRi library 1", "21. scCRISPRi lib1 SCEPTRE", "lib1"), ("20. scCRISPRi library 2", "22. scCRISPRi lib2 SCEPTRE", "lib2")):
        rg = pd.read_excel(f, sheet_name=a).dropna(subset=["region"]).drop_duplicates("rsid").set_index("rsid").region; d = pd.read_excel(f, sheet_name=b); d = d[d.grna_target.isin(rg.index)]
        out.append(frame("TCELL_emVar", f"primary CD4 T cell {n}", d.grna_target.map(rg), d.response_id, d.response_gene, d.log_2_fold_change, (pd.to_numeric(d.significant) == 1) & (d.log_2_fold_change < 0)))
    f = D / "crispr_bmd_conery2025/13059_2025_3802_MOESM1_ESM.xlsx"; s = pd.read_excel(f, sheet_name="Table S3", header=1).dropna(subset=["Target Start"])
    from pyliftover import LiftOver
    lo = LiftOver(str(D / "ucsc_chain_hg19_hg38/hg19ToHg38.over.chain.gz")); s["k"] = s["sgRNA Group"].str.replace(r"[,_\s]+", "-", regex=True)
    s["p"] = [lo.convert_coordinate(c, int(a)) for c, a in zip(s["Target Chromosome"], s["Target Start"])]; s = s[s.p.str.len() > 0]; s["p"] = s.p.map(lambda x: x[0][1])
    # guides span the variant; CRISPRi acts over ~1 kb, the element is the guide span padded to at least 500 bp
    e = s.groupby("k").agg(c=("Target Chromosome", "first"), a=("p", "min"), b=("p", "max")); pad = ((500 - (e.b + 23 - e.a)).clip(lower=0) // 2); e["r"] = e.c + ":" + (e.a - pad).astype(int).astype(str) + "-" + (e.b + 23 + pad).astype(int).astype(str)
    d = pd.read_excel(f, sheet_name="Table S4", header=1); d["k"] = d["sgRNA Group"].str.replace(r"[,_\s]+", "-", regex=True); d = d[d.k.isin(e.index)]; tested = e.drop(index=d.k, errors="ignore")
    out.append(frame("BMD_hFOB", "fetal osteoblast", pd.concat([d.k.map(e.r), tested.r]), None, pd.concat([d.Gene, pd.Series([None] * len(tested))]), pd.concat([d["log2(Fold Change)"], pd.Series([np.nan] * len(tested))]), np.r_[(d["log2(Fold Change)"] < 0).to_numpy(), np.zeros(len(tested), bool)]))
    f = D / "crispr_breast_wang2025/13059_2025_3474_MOESM7_ESM.xlsx"
    for a, cell in (("MDAMB361", "MDA-MB-361"), ("MDAMB231", "MDA-MB-231")):
        d = pd.read_excel(f, sheet_name=f"{a}-local (filter)"); t = pd.read_excel(f, sheet_name=f"{a}-local (no filter)", usecols=["region"]).drop_duplicates(); t = t[~t.region.isin(d.region)]
        # text of the paper: significance score < -6.5, fold change > 25%
        h = (pd.to_numeric(d.Significance_score) < -6.5) & (pd.to_numeric(d.fc_by_rand_dist_cpm).between(1e-9, .75))
        out.append(frame("BREAST", cell, d.region, None, d.gene_names, np.log2(pd.to_numeric(d.fc_by_rand_dist_cpm).clip(lower=1e-3)), h)); out.append(frame("BREAST", cell, t.region, None, [None] * len(t), [np.nan] * len(t), np.zeros(len(t), bool)))
    return out


def main():
    G = genes_pc(); x = load(); meta = {k: v for k, v in [y for y in x if isinstance(y, tuple)]}; T = pd.concat([y for y in x if not isinstance(y, tuple)], ignore_index=True)
    t = ds.dataset(str(D / "ot_25_12/target"), format="parquet").to_table(columns=["id", "approvedSymbol", "symbolSynonyms", "obsoleteSymbols"]).to_pandas()
    # symbol -> Ensembl: former symbols (if unique), then synonyms (if unique) where no former symbol matches, then current symbols
    sym = {}
    for col in ("symbolSynonyms", "obsoleteSymbols"):
        z = {}
        for i, l in zip(t.id, t[col]):
            for s in (l if l is not None else []):
                z.setdefault(s["label"], set()).add(i)
        sym.update({k: next(iter(v)) for k, v in z.items() if len(v) == 1})
    ap = dict(zip(t.approvedSymbol, t.id)); sym.update(ap); sym.update(dict(zip(G.symbol, G.gene)))
    sym.update({"QARS": ap["QARS1"], "SARS": ap["SARS1"], "2024-09-04 00:00:00": ap["SEPTIN4"]})  # 2020 HGNC renamings; a symbol turned into a date by Excel
    T["symbol"] = T.symbol.map(lambda s: None if s is None or s != s else str(s)); na = T.gene.isna(); T.loc[na, "gene"] = T.symbol[na].map(sym); T["gene"] = T.gene.astype(str).str.split(".").str[0]
    meta["hits_without_gene_id"] = T[T.hit & (T.gene == "nan") | (T.hit & (T.gene == "None"))].groupby("dataset").symbol.agg(lambda s: sorted(map(str, s))[:40]).to_dict()
    meta["rows_without_region"] = int(T.start.isna().sum()); T = T.dropna(subset=["start"]); T[["start", "end"]] = T[["start", "end"]].astype(int)
    if not (T.end > T.start).all():
        raise RuntimeError("zero-width element")
    tss = {c: np.sort(g.tss.to_numpy()) for c, g in G.groupby("chrom")}
    n = lambda c, a, b: 0 if c not in tss else np.searchsorted(tss[c], b + 250, side="right") - np.searchsorted(tss[c], a - 250, side="left")  # noqa: E731
    E = T.drop_duplicates(["dataset", "cell", "chrom", "start", "end"])[["dataset", "cell", "chrom", "start", "end"]].copy(); E["promoter"] = [n(*r) > 0 for r in zip(E.chrom, E.start, E.end)]
    L = T[T.hit].merge(E, on=["dataset", "cell", "chrom", "start", "end"]); L["coding"] = L.gene.isin(set(G.gene))
    meta["per_dataset"] = {k: {"elements_tested": int(E[E.dataset == k].drop_duplicates(["chrom", "start", "end"]).shape[0]), "links": int(g.drop_duplicates(["chrom", "start", "end", "gene"]).shape[0]), "links_protein_coding": int(g[g.coding].drop_duplicates(["chrom", "start", "end", "gene"]).shape[0]),
                               "links_distal_protein_coding": int(g[g.coding & ~g.promoter].drop_duplicates(["chrom", "start", "end", "gene"]).shape[0]), "genes": int(g[g.coding].gene.nunique())} for k, g in L.groupby("dataset")}
    L.drop(columns="hit").reset_index(drop=True).to_parquet(OUT / "links.parquet", index=False); E.reset_index(drop=True).to_parquet(OUT / "elements.parquet", index=False)
    json.dump(meta, open(OUT / "harmonise.json", "w"), indent=1); print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
