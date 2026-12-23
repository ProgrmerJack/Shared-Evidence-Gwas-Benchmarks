"""Builds the label panel of the paper: results/v174_label_panel/{gwas_loci,protein_signals}.tsv and an example method (cS2G with and without its GTEx strategy).
gwas_loci.tsv        one row per GWAS credible set that carries a label assigned without QTL evidence (rare-variant burden, CRISPR interference, metabolite enzyme or transporter, Mendelian disease gene), with the genes that
                     colocalisation calls name there: the strongest call over all QTL types and studies, all called genes, and the strongest GTEx eQTL call (release 25.12 loci only).
protein_signals.tsv  one row per cis-pQTL signal where GTEx names exactly one gene, with the encoding gene, the GTEx call, the call of the other eQTL cohorts where they name one gene
                     (without the two Estonian Biobank projects, which share donors with eQTLGen, an input of cS2G), and the number of supporting cohorts (all projects).
block                independent region for the bootstrap: loci of one chromosome closer than 1 Mb, joined when they share a labelled or called gene (GWAS loci); signals closer than 1 Mb (protein signals).
The labels are those of the analyses; nothing is relabelled here. Checks: loci with a call, genes and called genes equal the stored counts.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v174_label_panel/.
  Inputs: results/{v139_gwas_same_loci,v164_new_loci,v169_several_calls,v172_cs2g_all_loci,v171_agreement,v136_real_errors,v138_replication}; Data/ot_25_12/target (gene symbols).
  Run: .venv/bin/python -P code/panel/build_panel.py
End of reproduction notes.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[2]; R = REPO / "results"; OUT = R / "v174_label_panel"; sys.path[:0] = [str(REPO / "code/1_core/v100_v104_corrected_pipeline"), str(REPO / "code/4_consequences/v152_second_source")]
join = lambda x: ";".join(x) if isinstance(x, (list, np.ndarray)) else ""  # noqa: E731


def blocks(D):
    from v102_lib import gene_clusters
    s = D.assign(i=range(len(D))).sort_values(["chromosome", "position"]); b = (s.chromosome != s.chromosome.shift()) | (s.position - s.position.shift() >= 1_000_000); r = pd.Series(b.cumsum().to_numpy(), index=s.i).sort_index(); return gene_clusters([[f"b{x}", y] + ([z] if z else []) for x, y, z in zip(r, D.qtl_free_gene, D.qtl_call_gene)])


def main():
    t = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/target/*.parquet")))).to_table(columns=["id", "approvedSymbol"]).to_pandas().set_index("id").approvedSymbol
    a = pd.read_parquet(R / "v139_gwas_same_loci/loci.parquet").assign(release="25.12"); b = pd.read_parquet(R / "v164_new_loci/calls.parquet").assign(release="26.12"); s = pd.read_parquet(R / "v169_several_calls/loci.parquet").set_index("id"); g = pd.read_parquet(R / "v172_cs2g_all_loci/labels.parquet").set_index("id"); D = pd.concat([a, b], ignore_index=True)
    G = pd.DataFrame({"locus_id": D.id, "open_targets_release": D.release, "study_id": D.studyId, "trait": D.trait_name, "chromosome": D.chromosome.astype(str), "position": D.pos.astype(int), "qtl_free_gene": D.gene, "qtl_free_type": D.type, "coincidental_share": D.share.astype(float).round(4)})
    G["qtl_call_gene"] = D.call_any.where(D.n_any == 1, D.id.map(s.callA)).fillna(""); G["all_called_genes"] = [c if n == 1 else join(s.called.get(i)) if n > 1 else "" for i, n, c in zip(D.id, D.n_any, D.call_any)]; G["n_called_genes"] = D.n_any; G["gtex_call_gene"] = D.id.map(g.callA).fillna(""); G["all_gtex_genes"] = [join(g.called.get(i)) for i in D.id]; G["nearest_gene"] = D.nearest; G["block"] = blocks(G)
    for c in ("qtl_free_gene", "qtl_call_gene", "gtex_call_gene", "nearest_gene"):
        G.insert(G.columns.get_loc(c) + 1, c.replace("gene", "symbol"), G[c].map(t).fillna(""))
    import v152_lib as V
    P = pd.read_parquet(R / "v171_agreement/support.parquet"); o = pd.concat([V.eligible(w)[0][["studyLocusId", "set", "other"]] for w in (0, 1)]).set_index(["set", "studyLocusId"]).other; k = pd.MultiIndex.from_arrays([P.set, P.studyLocusId])
    S = pd.DataFrame({"signal_id": P.studyLocusId, "protein_set": np.where(P.set.str.startswith("first"), "first", "replication"), "protein_study": P.study, "chromosome": P.chromosome.astype(str), "position": P.position.astype(int), "encoding_gene": P.gene, "gtex_call_gene": P.called, "other_cohorts_call_gene": o.reindex(k).fillna("").to_numpy(), "supporting_cohorts": P.support, "cohorts_naming_another_gene": P.dissent, "nearest_gene": P.nearest}); S["block"] = V.pooled_blocks(S.assign(chromosome=S.chromosome))
    for c in ("encoding_gene", "gtex_call_gene", "other_cohorts_call_gene", "nearest_gene"):
        S.insert(S.columns.get_loc(c) + 1, c.replace("gene", "symbol"), S[c].map(t).fillna(""))
    OUT.mkdir(exist_ok=True); (OUT / "examples").mkdir(exist_ok=True); G.sort_values(["chromosome", "position", "locus_id"]).to_csv(OUT / "gwas_loci.tsv", sep="\t", index=False); S.sort_values(["protein_set", "chromosome", "position", "signal_id"]).to_csv(OUT / "protein_signals.tsv", sep="\t", index=False)
    L = pd.read_parquet(R / "v139_gwas_same_loci/loci.parquet").sort_values("id", ignore_index=True); K = pd.read_parquet(R / "v139_gwas_same_loci/cand.parquet"); z = np.load(R / "v139_gwas_same_loci/picks.npz"); kg = K.gene.to_numpy(str); keep = (L.n_gtex >= 1).to_numpy()
    for nm, arm in (("with", "cS2G|FULL"), ("without", "cS2G|noGTEX")):
        p = z[arm]; x = pd.DataFrame({"locus_id": L.id, "gene": np.where(p >= 0, kg[p], "")})[keep]; x[x.gene != ""].to_csv(OUT / f"examples/cs2g_gwas_{nm}_gtex.tsv", sep="\t", index=False); y = []
        for d, s_ in (("v136_real_errors", "first"), ("v138_replication", "replication")):
            q = pd.read_parquet(R / d / "cand.parquet", columns=["studyLocusId", "gene"]).sort_values(["studyLocusId", "gene"], ignore_index=True); w = np.load(R / d / "picks_cs2g.npz"); a_ = "FULL" if nm == "with" else "noGTEX"; y.append(pd.DataFrame({"signal_id": w["sl"].astype(str), "protein_set": s_, "gene": np.where(w[a_ + "_answers"].astype(bool), q.gene.to_numpy(str)[w[a_]], "")}))
        y = pd.concat(y); y = y[y.signal_id.isin(set(S.signal_id)) & (y.gene != "")]; y[["signal_id", "gene"]].drop_duplicates("signal_id").to_csv(OUT / f"examples/cs2g_protein_{nm}_gtex.tsv", sep="\t", index=False)
    c = G.qtl_call_gene != ""; C = {"GWAS loci with a label assigned without QTL evidence": len(G), "their genes": int(G.qtl_free_gene.nunique()), "of which with a colocalisation call": int(c.sum()), "genes ": int(G.qtl_free_gene[c].nunique()), "with a GTEx call": int((G.gtex_call_gene != "").sum()), "genes  ": int(G.qtl_free_gene[G.gtex_call_gene != ""].nunique()), "label types": G.qtl_free_type.value_counts().to_dict(), "protein signals": len(S), "encoding genes": int(S.encoding_gene.nunique()), "signals where the other cohorts also name one gene": int((S.other_cohorts_call_gene != "").sum())}
    assert C["of which with a colocalisation call"] == 3328 and C["genes "] == 655 and C["with a GTEx call"] == 1564 and C["genes  "] == 401 and len(S) == 3789 and S.signal_id.is_unique and G.locus_id.is_unique; json.dump(C, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(C, indent=1))


if __name__ == "__main__":
    main()
