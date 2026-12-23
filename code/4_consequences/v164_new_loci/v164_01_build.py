"""v164_01 — does the overstatement found at GWAS loci (F63, F87) repeat at loci of studies that entered Open Targets after release 25.12? Calls, candidates, label-free counts and the forecast.
Design of the whole stage, fixed before any label of v164_00 was compared with a call or with a pick:
  loci      results/v164_new_loci/loci.parquet (v164_00, frozen; its checksum is tested here); studies of a protein's own level dropped by v139's pattern.
  calls     rule of v139 on the 26.12 tables: h4 >= 0.8 with a QTL credible set whose lead is within 1 Mb of the TSS of its gene, the gene is a candidate, union over tissues and studies; a
            locus counts when exactly one gene is named. Kinds as in v123/v131 for 26.12: eqtl = eqtl, sceqtl; sqtl = sqtl, tuqtl, scsqtl, sctuqtl; pqtl = pqtl of UKB-PPP; any = all three.
  model     L2G 26.12 of v119_lib: released training rows (train.parquet) and hyperparameters, leave-one-chromosome-out, seeds 101-120. PRIMARY cell: all features against no QTL feature
            (pQTL, trans-pQTL, eQTL and sQTL features out in training and scoring, as v119, v126_05 and v131). Secondary cells: calls of one kind against the model without that family
            (eQTL; sQTL; cis-pQTL, the trans-pQTL features stay, as v119 and v131). Sensitivity: both primary models refitted without the training rows of every study that is new since 25.12.
  measures  two co-primaries: top-1 accuracy (v139) and 100 x reciprocal rank of the gene (v163). A = credit with minus without the evidence on the called gene, B = the same on the
            little-shared label, O = A - B. Each labelled gene counts once; intervals of v139_02.interval (10,000 draws of blocks and of the 20 fits; blocks = leads within 1 Mb, chained, joined
            by a shared labelled or called gene). A measure 'replicates' when its interval of O lies above 0 on all new loci with a call; otherwise 'opposite' (below 0), 'null' (upper end below
            2 points) or 'undecided', v139's words. Both measures are reported whatever they show.
  key secondary  the same on loci whose labelled gene did not carry F63 (new_F63).
  also      genes that raise or lower O; O without the 5, 10 and 20 genes that favour it most; loci without a pQTL call; v139's correction for coincidental labels; label types; nearest gene
            right or wrong; fine-mapped (SuSiE) and other sets; each of the five publications with most loci left out; loci of studies without UK Biobank among their cohorts; B/A with its interval.
  built-in part  evidence moves picks towards the gene it names, so O is partly positive by construction. Reference: at every locus with one call, the 14 QTL features of the called gene and of one
            random other candidate are swapped before scoring (the other gene must have a QTL of its own somewhere, the 'bystander' rule of v131; fit j uses swap j); the call rebuilt from the
            moved evidence is the other gene. A, B and O are computed as before and set beside the real ones at the same loci.
  forecast  half-widths of F63/F87 times the square root of (genes there / genes here). The analysis runs whatever the forecast says.
  not done  cS2G: needs the variants of each credible set; the 26.12 table on disk holds lead variants only.
Steps: calls | counts | forecast. Writes results/v164_new_loci/{calls,cand}.parquet, build_counts.json, forecast.json. No pick is read, and no count says whether call and label agree.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v164_new_loci/.
  Inputs: results/v164_new_loci/loci.parquet; Data/ot_26_12/{colocalisation,credible_set,study}; results/v139_gwas_same_loci/{loci.parquet,analysis.json,posthoc.json}; results/v163_gwas_rank/analysis.json.
  Run: code/4_consequences/v164_new_loci/run_build.sh calls counts forecast (memory cap 5 GB).
End of reproduction notes.
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v164_new_loci"; D26 = REPO / "Data/ot_26_12"; sys.path[:0] = [str(REPO / "code" / d) for d in ("4_consequences/v139_gwas_same_loci", "1_core/v100_v104_corrected_pipeline")]
SRC = ["eqtl", "sqtl", "pqtl", "any"]; KIND = {"eqtl": "eqtl", "sceqtl": "eqtl", "sqtl": "sqtl", "tuqtl": "sqtl", "scsqtl": "sqtl", "sctuqtl": "sqtl", "pqtl": "pqtl"}


def qtl_sets(flt=None):
    """QTL credible sets of 26.12 with their gene, cohort, lead and the release's 'Trans QTL' flag."""
    st = ds.dataset(sorted(glob.glob(str(D26 / "study/*.parquet")))).to_table(columns=["studyId", "studyType", "projectId", "geneId"], filter=(pc.field("studyType") != "gwas") & pc.field("geneId").is_valid()).to_pandas().drop_duplicates("studyId").set_index("studyId")
    f = pc.field("studyType") != "gwas"; t = ds.dataset(str(D26 / "credible_set/00000000.parquet")).to_table(columns=["id", "studyId", "leadVariantId", "qualityControls"] if flt is not None else ["studyId", "qualityControls"], filter=f & flt if flt is not None else f)
    q = t["qualityControls"].combine_chunks(); trans = np.zeros(t.num_rows, bool); trans[pc.list_parent_indices(q).to_numpy()[pc.equal(pc.list_flatten(q), "Trans QTL").to_numpy(zero_copy_only=False)]] = True; x = t.drop_columns(["qualityControls"]).to_pandas(); x["trans"] = trans
    if flt is None:
        x = x[~x.trans].drop_duplicates("studyId")
    return x.join(st, on="studyId", how="inner")


def calls():
    import v139_00_build as B0
    from v100_10_b1_benchmarks import genes_pc
    from v102_lib import gene_clusters
    L = pd.read_parquet(OUT / "loci.parquet"); h = hashlib.sha256("\n".join(L.id + "|" + L.gene).encode()).hexdigest()
    if h != json.load(open(OUT / "counts.json"))["sha256 of loci (id, gene)"]:
        sys.exit("STOP: loci.parquet is not the frozen file")
    prot = np.array([bool(B0.PROT.search(str(a)) or B0.PROT.search(str(b))) for a, b in zip(L.traitFromSource, L.trait_name)]); n = {"frozen loci": len(L), "protein level studies dropped": int(prot.sum())}; L = L[~prot].sort_values("id", ignore_index=True)
    ids = pa.array(L.id.tolist()); files = sorted(glob.glob(str(D26 / "colocalisation/*.parquet"))); assert len(files) == 200; parts, any_row = [], set()
    for f in files:
        t = ds.dataset(f).to_table(columns=["leftLocusId", "rightLocusId", "rightStudyType", "h4"], filter=(pc.field("rightStudyType") != "gwas") & pc.field("leftLocusId").isin(ids)); any_row |= set(pc.unique(t["leftLocusId"]).to_pylist()); parts.append(t.filter(pc.greater_equal(t["h4"], 0.8)))
    m = pa.concat_tables(parts); n["loci with any QTL colocalisation row"] = len(any_row); q = qtl_sets(pc.field("id").isin(pc.unique(m["rightLocusId"]).cast(pa.large_string()))); g = genes_pc().drop_duplicates("gene").set_index("gene"); q = q[q.geneId.isin(g.index)]; v = q.leadVariantId.str.split("_", n=2, expand=True)
    q = q[(v[0] == q.geneId.map(g.chrom).astype(str)) & ((v[1].astype(int) - q.geneId.map(g.tss)).abs() <= 1_000_000)]; n["sets within 1 Mb that the release flags as trans"] = int(q.trans.sum()); m = m.to_pandas(); n["kinds seen"] = m.rightStudyType.value_counts().to_dict(); assert set(m.rightStudyType) <= set(KIND)
    m = m.merge(q[["id", "geneId", "projectId"]].rename(columns={"id": "rightLocusId", "geneId": "gene"}), on="rightLocusId").merge(L[["id", "cand"]].explode("cand").rename(columns={"id": "leftLocusId", "cand": "gene"}), on=["leftLocusId", "gene"]); m["k"] = m.rightStudyType.map(KIND); n["pqtl rows of other cohorts, not used"] = int(((m.k == "pqtl") & (m.projectId != "UKB_PPP_EUR")).sum()); m = m[(m.k != "pqtl") | (m.projectId == "UKB_PPP_EUR")]
    for s in SRC:
        c = (m if s == "any" else m[m.k == s]).groupby("leftLocusId").gene.agg(lambda x: sorted(set(x))); L[f"n_{s}"] = L.id.map(c.str.len()).fillna(0).astype(int); L[f"call_{s}"] = L.id.map(c[c.str.len() == 1].str[0])
    # candidates in order of distance (v139_00.loci)
    K = L[["id", "pos", "cand"]].explode("cand").rename(columns={"cand": "gene"}); a, b, t = (K.gene.map(g[c]).to_numpy(float) for c in ("start", "end", "tss")); x = K.pos.to_numpy(float); K["dbody"] = np.where((a <= x) & (x <= b), 0, np.minimum(abs(a - x), abs(b - x))); K["dtss"] = abs(t - x); K = K.sort_values(["id", "dbody", "dtss", "gene"]); K["rank"] = K.groupby("id").cumcount(); L["nearest"] = L.id.map(K[K["rank"] == 0].set_index("id").gene)
    K["own_qtl"] = K.gene.isin(set(qtl_sets().geneId)); K.drop(columns="pos").sort_values(["id", "gene"], ignore_index=True).to_parquet(OUT / "cand.parquet", index=False)
    # blocks (v139_00.loci): leads closer than 1 Mb, chained, joined when they share a labelled or called gene
    o = L.assign(i=range(len(L))).sort_values(["chromosome", "pos"]); new = (o.chromosome != o.chromosome.shift()) | (o.pos - o.pos.shift() >= 1_000_000); L.loc[o.i.to_numpy(), "bp"] = new.cumsum().to_numpy(); L["block"] = gene_clusters([[f"b{b}", r, *[v for v in c if isinstance(v, str)]] for b, r, c in zip(L.bp.astype(int), L.gene, L[[f"call_{s}" for s in SRC]].to_numpy())])
    st = ds.dataset(sorted(glob.glob(str(D26 / "study/*.parquet")))).to_table(columns=["studyId", "cohorts"], filter=pc.field("studyId").isin(pa.array(sorted(set(L.studyId)), pa.large_string()))).to_pandas().drop_duplicates("studyId").set_index("studyId").cohorts; L["cohorts"] = L.studyId.map(lambda s: "+".join(sorted(st[s])) if st[s] is not None else ""); L["ukb"] = L.cohorts.str.contains("UKB")
    L[["id", "studyId", "pubmedId", "chromosome", "pos", "susie", "trait", "traitFromSource", "trait_name", "gene", "type", "share", "new_F63", "cohorts", "ukb", *[f"{p}_{s}" for s in SRC for p in ("n", "call")], "nearest", "block"]].to_parquet(OUT / "calls.parquet", index=False); json.dump(n, open(OUT / "build_counts.json", "w"), indent=1); print(json.dumps(n, indent=1))


def counts():
    n = json.load(open(OUT / "build_counts.json")); L = pd.read_parquet(OUT / "calls.parquet"); K = pd.read_parquet(OUT / "cand.parquet"); o = pd.read_parquet(REPO / "results/v139_gwas_same_loci/loci.parquet"); o = o[o.call_any.notna()]
    u = lambda m: {"loci": int(m.sum()), "genes": int(L.gene[m].nunique()), "blocks": int(L.block[m].nunique())}  # noqa: E731
    near = o[["chromosome", "gene", "pos"]].merge(L[["id", "chromosome", "gene", "pos"]], on=["chromosome", "gene"]); near = set(near.id[(near.pos_x - near.pos_y).abs() <= 500_000]); call = L.call_any.notna(); mv = K.merge(L.loc[call, ["id", "call_any"]], on="id"); mv = set(mv.id[mv.own_qtl & (mv.gene != mv.call_any)])
    n["loci used"] = u(L.gene.notna()); n["single call"] = {s: u(L[f"call_{s}"].notna()) for s in SRC}; n["any call, one or more genes"] = {s: int((L[f"n_{s}"] > 0).sum()) for s in SRC}; w = L[call]
    n["primary"] = {"all": u(call), "largest block": int(w.block.value_counts().max()), "labelled gene did not carry F63": u(call & L.new_F63), "without a pQTL call": u(call & (L.n_pqtl == 0)), "studies without UK Biobank": u(call & ~L.ukb), "fine-mapped (SuSiE)": u(call & L.susie), "by type": {t: u(call & (L.type == t)) for t in ("metabolite", "mendelian", "burden")},
                    "by publication (largest eight)": {p: u(call & (L.pubmedId == p)) for p in w.pubmedId.value_counts().index[:8]}, "within 500 kb of an F63 locus with the same labelled gene": u(call & L.id.isin(near)), "a swap partner exists": u(call & L.id.isin(mv))}
    json.dump(n, open(OUT / "build_counts.json", "w"), indent=1); print(json.dumps(n["primary"] | {"single call": n["single call"]}, indent=1))


def forecast():
    n = json.load(open(OUT / "build_counts.json"))["primary"]; a = json.load(open(REPO / "results/v139_gwas_same_loci/analysis.json"))["cells"]["L2G, all QTL"]["registered"]; p = json.load(open(REPO / "results/v139_gwas_same_loci/posthoc.json"))["primary, loci without a pQTL call"]; r = json.load(open(REPO / "results/v163_gwas_rank/analysis.json"))["cells"]["L2G, all QTL"]; hw = lambda c: (c["O"]["ci"][1] - c["O"]["ci"][0]) / 2; R = {}  # noqa: E731
    for m, al, no in (("top-1 accuracy", a, p), ("reciprocal rank x 100", r["all"], r["loci without a pQTL call"])):
        R[m] = {}
        for k, c in (("all", al), ("labelled gene did not carry F63", al), ("without a pQTL call", no)):
            h = hw(c) * (c["genes"] / n[k]["genes"]) ** .5; e = c["O"]["est"]; R[m][k] = {**n[k], "earlier estimate": round(e, 2), "earlier half-width": round(hw(c), 2), "earlier genes": c["genes"], "expected half-width": round(h, 2), "earlier estimate / expected half-width": round(e / h, 2), "half of it / expected half-width": round(e / 2 / h, 2)}
    json.dump(R, open(OUT / "forecast.json", "w"), indent=1); print(json.dumps(R, indent=1))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"calls": calls, "counts": counts, "forecast": forecast}[s]()
