"""v112_01 — Amendment 19 build: labels and rater picks for the all-cohort SuSiE loci (v112_00). No correctness is computed.
Candidates: GENCODE v38 protein-coding, TSS within +-500 kb of the lead (v102). Calls per locus:
  burden      OT 25.12 gene_burden evidence, ALL projects, same EFO, synonymous-variant masks removed; union over projects
              (a gene-trait pair reported by several projects counts once); burden_genebass = the Genebass part alone
  crispri     K562 training set (published Regulated pairs, 471) element (BED half-open) containing a credible-set variant
  crispri_ho  ENCODE-rE2G held-out set (190 Regulated pairs, 5 cell types), same rule
  coding_ind  coding variant with PIP > 0.5 in ANOTHER credible set of the SAME study within +-500 kb sharing no variant
Picks: nearest TSS, nearest gene body, OT L2G 25.12 top candidate; cS2G top (v102 rule, labelled loci only).
Writes results/v112/loci.parquet, cs_variants.parquet (labelled loci), build_meta.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v112/ (F5, F6); amendments named in its code: Amendment 19, Amendment 21, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v112_independent_labels/v112_01_build.py  (logged runtime 5 min, logs/A21/v112_01.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/14_v112/v112_01_build.py
End of reproduction notes.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import OT, W, coding_variant_genes, mismapped_burden, pds  # noqa: E402
from v102_01_build import cs2g_idpos, cs2g_table  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v112"
CR = REPO / "Data/encode_re2g_crispr"
SRC = ["burden", "burden_genebass", "crispri", "crispri_ho", "coding_ind"]


def burden_pairs():
    t = pds(REPO / "Data/genebass/ot_25_12_evidence_gene_burden", ["targetId", "diseaseId", "projectId", "statisticalMethod", "diseaseFromSource"])
    syn = t.statisticalMethod.isin(["synonymous", "syn"])  # Genebass, AstraZeneca (Amendment 20: "syn" was missed)
    meta = {"rows": int(len(t)), "synonymous_rows_removed": int(syn.sum()),
            "pairs_supported_only_by_synonymous_masks": int(len(t[syn][["targetId", "diseaseId"]].drop_duplicates().merge(
                t[~syn][["targetId", "diseaseId"]].drop_duplicates(), how="left", indicator=True).query("_merge == 'left_only'")))}
    mis = mismapped_burden(t); meta["rows_with_mismatched_trait_removed"] = int((mis & ~syn).sum()); t = t[~syn & ~mis]  # Amendment 21
    f = lambda x: x.groupby("diseaseId").targetId.agg(set).to_dict()  # noqa: E731
    meta["pairs_all"] = int(len(t[["targetId", "diseaseId"]].drop_duplicates()))
    return f(t), f(t[t.projectId == "Genebass"]), meta


def elements(fn):
    d = pd.read_csv(CR / fn, sep="\t", low_memory=False)
    d = d[d.Regulated.astype(str).str.upper() == "TRUE"]
    return {c: (g.chromStart.to_numpy(), g.chromEnd.to_numpy(), g.measuredGeneEnsemblId.to_numpy()) for c, g in d.groupby(d.chrom.str[3:])}, int(len(d))


def read_sets(ids, pip=None):
    """studyLocusId, variantId, pip for the given credible sets (streamed per file); pip: keep only variants above it."""
    ids = pa.array(sorted(ids)); out = []
    for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))):
        t = pq.read_table(f, columns=["studyLocusId", "locus"], filters=pc.field("studyLocusId").isin(ids))
        if not len(t):
            continue
        l = t["locus"].combine_chunks(); par = pc.list_parent_indices(l); s = pc.list_flatten(l)
        v, p = pc.struct_field(s, "variantId"), pc.fill_null(pc.struct_field(s, "posteriorProbability"), 0.0)
        r = pa.table({"studyLocusId": t["studyLocusId"].combine_chunks().take(par), "variantId": v, "pip": p})
        out.append(r.filter(pc.greater(r["pip"], pip)) if pip is not None else r)
    return pa.concat_tables(out).to_pandas()


def main():
    K = pd.read_parquet(OUT / "leads.parquet"); genes = genes_pc()
    by = {c: g.sort_values("tss").reset_index(drop=True) for c, g in genes.groupby("chrom")}
    bu, bg, meta = burden_pairs(); e1, n1 = elements("EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz")
    e2, n2 = elements("EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz")
    if (n1, n2) != (471, 190):
        raise RuntimeError("CRISPR positives differ from the published counts")
    rec = []
    for r in K.itertuples(index=False):
        g = by.get(r.chromosome)
        if g is None:
            rec.append(([], [], [], -1, 0)); continue
        t = g.tss.to_numpy(); s = g.iloc[np.searchsorted(t, r.position - W):np.searchsorted(t, r.position + W, side="right")]
        if not len(s):
            rec.append(([], [], [], -1, 0)); continue
        C = s.gene.to_numpy(); d = np.abs(s.tss.to_numpy() - r.position); a, b = s.start.to_numpy(), s.end.to_numpy()
        gb = np.where((a <= r.position) & (r.position <= b), 0, np.minimum(np.abs(a - r.position), np.abs(b - r.position)))
        rec.append((C.tolist(), C[d == d.min()].tolist(), C[gb == gb.min()].tolist(), int(d.min()), len(C)))
    for j, c in enumerate(["candidates", "nearest1", "nearest_body", "d_nearest_tss", "n_candidates"]):
        K[c] = [x[j] for x in rec]
    meta["loci_without_candidates"] = int((K.n_candidates == 0).sum())
    K = K[K.n_candidates > 0].reset_index(drop=True); cand = [set(c) for c in K.candidates]
    K["call_burden"] = [sorted(bu.get(e, set()) & c) for e, c in zip(K.efo, cand)]
    K["call_burden_genebass"] = [sorted(bg.get(e, set()) & c) for e, c in zip(K.efo, cand)]
    # independent-set coding: other significant SuSiE sets of the same study
    st = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "chromosome", "position", "pValueMantissa", "pValueExponent", "confidence"],
             pc.field("studyId").isin(list(set(K.studyId))))
    st = st[st.confidence.str.startswith("SuSiE") & (np.log10(st.pValueMantissa.clip(lower=1e-300)) + st.pValueExponent <= np.log10(5e-8))]
    hi = read_sets(set(st.studyLocusId), pip=0.5); cod = coding_variant_genes(set(hi.variantId))
    hi = hi[hi.variantId.isin(cod)]; cg = hi.groupby("studyLocusId").variantId.agg(lambda v: set().union(*[cod[x] for x in v])).to_dict()
    st = st[st.studyLocusId.isin(cg)]
    nb = {k: (g.position.to_numpy(), g.studyLocusId.to_numpy()) for k, g in st.groupby(["studyId", "chromosome"])}
    near = []
    for r in K.itertuples(index=False):
        p = nb.get((r.studyId, r.chromosome))
        near.append([] if p is None else [x for x in p[1][np.abs(p[0] - r.position) <= W] if x != r.studyLocusId])
    V = read_sets(set(K.studyLocusId)); vs = V.groupby("studyLocusId").variantId.agg(set)
    nv = read_sets({x for n in near for x in n}).groupby("studyLocusId").variantId.agg(set)
    K["call_coding_ind"] = [sorted(set().union(*[cg[x] for x in n if not (nv[x] & vs[s])]) & c) if n else []
                            for n, s, c in zip(near, K.studyLocusId, cand)]
    del nv, hi, st
    V["chrom"] = V.variantId.str.split("_").str[0]; V["pos"] = pd.to_numeric(V.variantId.str.split("_").str[1], errors="coerce")
    pos = {k: np.sort(x.to_numpy()) for k, x in V.dropna(subset=["pos"]).groupby("studyLocusId").pos}
    for nm, E in (("crispri", e1), ("crispri_ho", e2)):
        out = []
        for s, ch, c in zip(K.studyLocusId, K.chromosome, cand):
            t, p = E.get(ch), pos.get(s)
            if t is None or p is None:
                out.append([]); continue
            hit = np.searchsorted(p, t[1], side="right") > np.searchsorted(p, t[0], side="right")  # start < pos <= end
            out.append(sorted(set(t[2][hit]) & c))
        K[f"call_{nm}"] = out
    l = pds(OT, ["studyLocusId", "geneId", "score"], pc.field("studyLocusId").isin(list(set(K.studyLocusId))))
    lg = {k: (g.geneId.to_numpy(), g.score.to_numpy()) for k, g in l.groupby("studyLocusId")}
    top = []
    for s, c in zip(K.studyLocusId, cand):
        x = lg.get(s); m = np.isin(x[0], list(c)) if x is not None else np.array([])
        top.append(sorted(x[0][m][x[1][m] == x[1][m].max()].tolist()) if m.any() else [])
    K["l2g_top"] = top
    lab = np.any([K[f"call_{s}"].str.len() > 0 for s in SRC], axis=0); ids = set(K.studyLocusId[lab])
    V = V[V.studyLocusId.isin(ids)].dropna(subset=["pos"]); V["pos"] = V.pos.astype(int)
    V[["studyLocusId", "variantId", "pip"]].to_parquet(OUT / "cs_variants.parquet", index=False)
    from pyliftover import LiftOver
    lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); need, m19 = {}, {}
    for ch, p in V[["chrom", "pos"]].drop_duplicates().itertuples(index=False):
        q = lo.convert_coordinate(f"chr{ch}", p)
        if q:
            m19[(ch, p)] = int(q[0][1]); need.setdefault(ch, set()).add(int(q[0][1]))
    tab = cs2g_table(need, cs2g_idpos(need)); s2g = genes.drop_duplicates("symbol").set_index("symbol").gene.to_dict()
    score = {}
    for s, ch, p, w in V[["studyLocusId", "chrom", "pos", "pip"]].itertuples(index=False):
        for sym, x in tab.get((ch, m19.get((ch, p))), []):
            g = s2g.get(sym)
            if g:
                score.setdefault(s, {}); score[s][g] = score[s].get(g, 0.0) + w * x
    cs = []
    for s, c, ok in zip(K.studyLocusId, cand, lab):
        x = {g: v for g, v in score.get(s, {}).items() if g in c and v > 0} if ok else {}
        cs.append(sorted(g for g, v in x.items() if v == max(x.values())) if x else [])
    K["cs2g_top"] = cs; K["labelled"] = lab
    K.to_parquet(OUT / "loci.parquet", index=False)
    # regression against v102 on loci both builds hold (same EFO and credible set)
    for u in ("UKB", "FinnGen"):
        o = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet"); c2 = pd.read_parquet(REPO / f"results/v102/cs2g_picks_{u}.parquet")
        o["cs2g_top"] = c2.cs2g_top.to_numpy(); m = K.merge(o, on=["efo", "studyLocusId"], suffixes=("", "_o"))
        eq = lambda a, b, k=slice(None): float(np.mean([sorted(x) == sorted(y) for x, y in zip(m[a][k], m[b][k])]))  # noqa: E731
        meta[f"same_as_v102_{u}"] = {"shared_loci": int(len(m)), **{c: eq(c, c + "_o") for c in ("candidates", "nearest1", "nearest_body", "l2g_top", "call_crispri")},
                                     "cs2g_top_on_labelled": eq("cs2g_top", "cs2g_top_o", m.labelled)}
    meta.update({"loci": int(len(K)), "labelled_loci_any": int(lab.sum()), "loci_with_l2g": int((K.l2g_top.str.len() > 0).sum())})
    json.dump(meta, open(OUT / "build_meta.json", "w"), indent=1); print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
