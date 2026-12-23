"""v123_00 — evidence swap in L2G 26.12 (analysis notes, Amendment 30): per-cohort colocalisation maxima from the raw 26.12 tables, the feature gate,
and counts for candidate source pairs. No model is fitted and no rater is read.
Steps: map (every v102 locus to its 26.12 credible set: study, lead variant, method), agg (per credible set, gene, QTL type, cohort, cis flag: maximum
clpp and h4 over QTL sets not flagged trans), gate (all cohorts together must give the 12 released features exactly), counts.
Writes results/v123_swap_2612/{map.parquet, coloc_max.parquet, gate.json, counts.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v123_swap_2612/ (F42); amendments named in its code: Amendment 30.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v119_external.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v123_swap_2612/v123_00_build.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v123/v123_00_build.py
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
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/2_evidence_sharing/v117_v118_swap"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
import v119_lib as B  # noqa: E402
from v117_01_features import features  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402

OUT = REPO / "results/v123_swap_2612"
KINDS = {"pQtl": ["pqtl"], "eQtl": ["eqtl", "sceqtl"], "sQtl": ["sqtl", "tuqtl", "scsqtl", "sctuqtl"]}
COHORT = {"INTERVAL_RNA": "INTERVAL", "INTERVAL_RNA_WGS": "INTERVAL"}  # the same donors
INT, NEW5 = ("INTERVAL",), ("MacroMap", "AFR_LCL", "Nassiri_2025", "GAinS", "MAGE")
PAIRS = {"eqtl: INTERVAL vs other new bulk": ("eqtl", INT, NEW5), "sqtl: INTERVAL vs other new bulk": ("sqtl", INT, NEW5), "sceqtl: FinnGen multiome vs IBDverse": ("sceqtl", ("FINNGEN_MULTIOME_V1",), ("IBDverse",)),
         "eqtl: GTEx v10 vs all new bulk": ("eqtl", ("GTEx_v10",), INT + NEW5), "sqtl: GTEx v10 vs all new bulk": ("sqtl", ("GTEx_v10",), INT + NEW5),
         "eqtl: blood-derived (INTERVAL, GAinS) vs cell lines and macrophages": ("eqtl", ("INTERVAL", "GAinS"), ("MacroMap", "AFR_LCL", "MAGE")), "sqtl: blood-derived (INTERVAL, GAinS) vs cell lines and macrophages": ("sqtl", ("INTERVAL", "GAinS"), ("MacroMap", "AFR_LCL", "MAGE"))}


def loci(u):
    return pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet")


def step_map():
    ids = sorted(set().union(*[set(loci(u).studyLocusId) for u in ("UKB", "FinnGen")])); m = []
    for f in sorted(glob.glob(str(B.T.M.OT / "credible_set_25.12/*.parquet"))):
        m.append(ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "studyId", "variantId", "finemappingMethod"], filter=pc.field("studyLocusId").isin(ids)).to_pandas())
    m = pd.concat(m, ignore_index=True); n = B.credible26(["id", "studyId", "leadVariantId", "fineMappingMethod"], pc.field("studyId").isin(sorted(set(m.studyId))))
    m["mk"] = B.method_key(m.finemappingMethod); n["mk"] = B.method_key(n.fineMappingMethod); n = n.rename(columns={"leadVariantId": "variantId"}); n = n[~n.duplicated(["studyId", "variantId", "mk"], keep=False)]
    m = m.merge(n[["studyId", "variantId", "mk", "id"]], on=["studyId", "variantId", "mk"], how="left", validate="one_to_one").rename(columns={"id": "cs26"})
    m[["studyLocusId", "cs26"]].to_parquet(OUT / "map.parquet", index=False); print("map", len(ids), int(m.cs26.notna().sum()), flush=True)


def step_agg():
    files = sorted(glob.glob(str(B.D26 / "colocalisation/*.parquet")))
    if len(files) != 200:
        raise RuntimeError("colocalisation incomplete")
    tr, _ = B.splits(); left = pa.array(sorted(set(pd.read_parquet(OUT / "map.parquet").cs26.dropna()) | set(tr.credibleSetId)))
    s = lambda t, c: t.set_column(t.schema.get_field_index(c), c, t[c].cast(pa.string()))  # noqa: E731
    st = ds.dataset(sorted(glob.glob(str(B.D26 / "study/*.parquet"))), format="parquet").to_table(columns=["studyId", "studyType", "projectId", "geneId"], filter=(pc.field("studyType") != "gwas") & pc.field("geneId").is_valid()).to_pandas()
    st["cohort"] = st.projectId.astype(str).replace(COHORT); st = st.drop_duplicates("studyId").set_index("studyId"); G = genes_pc().drop_duplicates("gene").set_index("gene")
    q = ds.dataset(str(B.D26 / "credible_set/00000000.parquet")).to_table(columns=["id", "studyId", "leadVariantId", "qualityControls"], filter=pc.field("studyType") != "gwas")
    trans = np.zeros(q.num_rows, bool); fl = q["qualityControls"].combine_chunks(); par = pc.list_parent_indices(fl).to_numpy(); trans[par[pc.equal(pc.list_flatten(fl), "Trans QTL").to_numpy(zero_copy_only=False)]] = True
    q = q.drop_columns(["qualityControls"]).to_pandas()[~trans]; q = q[q.studyId.isin(st.index)]; v = q.leadVariantId.str.split("_", n=2, expand=True)
    g = q.studyId.map(st.geneId); q = pa.table({"rightLocusId": pa.array(q.id, pa.string()), "geneId": pa.array(g.astype(str), pa.string()), "kind": pa.array(q.studyId.map(st.studyType).astype(str), pa.string()), "cohort": pa.array(q.studyId.map(st.cohort).astype(str), pa.string()),
        "cis": pa.array(((v[0] == g.map(G.chrom).astype(str)) & ((v[1].astype(float) - g.map(G.tss).astype(float)).abs() <= 1e6)).to_numpy())}); del v, g, st
    print("QTL credible sets (not trans)", q.num_rows, "flagged trans", int(trans.sum()), flush=True); key = ["leftLocusId", "geneId", "kind", "cohort", "cis"]; parts = []
    for i, f in enumerate(files):
        t = ds.dataset(f, format="parquet").to_table(columns=["leftLocusId", "rightLocusId", "clpp", "h4", "colocalisationMethod"], filter=(pc.field("rightStudyType") != "gwas") & pc.field("leftLocusId").isin(left))
        if set(pc.unique(t["colocalisationMethod"]).to_pylist()) - {"COLOC_PIP_ECAVIAR"}:
            raise RuntimeError("unexpected colocalisation method")
        parts.append(t.drop_columns(["colocalisationMethod"]).join(q, "rightLocusId", join_type="inner").group_by(key).aggregate([("clpp", "max"), ("h4", "max")]))
        if i % 50 == 49:
            parts = [pa.concat_tables(parts).group_by(key).aggregate([("clpp_max", "max"), ("h4_max", "max")]).rename_columns([*key, "clpp_max", "h4_max"])]; print(i + 1, parts[0].num_rows, flush=True)
    t = parts[0] if len(parts) == 1 else pa.concat_tables(parts).group_by(key).aggregate([("clpp_max", "max"), ("h4_max", "max")])
    pq.write_table(t.rename_columns(["studyLocusId", "geneId", "kind", "cohort", "cis", "clpp", "h4"]), OUT / "coloc_max.parquet"); print("rows", t.num_rows, flush=True)


def coloc():
    return pd.read_parquet(OUT / "coloc_max.parquet").astype({"kind": "category", "cohort": "category"})


def step_gate():
    C = coloc(); m = pd.read_parquet(OUT / "map.parquet").set_index("studyLocusId").cs26; tr, _ = B.splits(); res = {}
    for nm, ids in (("training", set(tr.credibleSetId)), ("UKB", set(m.reindex(loci("UKB").studyLocusId).dropna())), ("FinnGen", set(m.reindex(loci("FinnGen").studyLocusId).dropna()))):
        s = sorted(ids); acc = {}; n = 0
        for k in range(0, len(s), 15_000):  # blocks keep memory low
            fm = B.feature_matrix(set(s[k:k + 15_000])).rename(columns={"credibleSetId": "studyLocusId"}); n += len(fm); c = C[C.studyLocusId.isin(set(s[k:k + 15_000]))]
            for pre, kinds in KINDS.items():
                g = features(fm, c, c.kind.isin(kinds), pre)
                for x in g:
                    d = np.abs(g[x].to_numpy(float) - fm[x].to_numpy(float)); a = acc.setdefault(x, [0, 0.0, 0]); a[0] += int((d > 0).sum()); a[1] = max(a[1], float(d.max())); a[2] += int((fm[x] > 0).sum())
        res[nm] = {"rows": n, "credible_sets": len(s), "features": {x: {"n_diff": a, "max_abs_diff": b, "released_nonzero": z} for x, (a, b, z) in acc.items()}}
        print(nm, n, {x: (a, b) for x, (a, b, z) in acc.items()}, flush=True)
    res["passes"] = all(v["n_diff"] == 0 for r in res.values() if isinstance(r, dict) for v in r["features"].values())
    json.dump(res, open(OUT / "gate.json", "w"), indent=1); print("GATE", "PASS" if res["passes"] else "NOT EXACT", flush=True)


def calls(C, mod, cohorts):
    """{26.12 credible set: set of genes} by the v102 rule: h4 >= 0.8, QTL lead within 1 Mb of the gene's TSS; union over the cohorts."""
    x = C[(C.kind == mod) & C.cohort.isin(cohorts) & C.cis & (C.h4 >= .8)]; return x.groupby("studyLocusId", observed=True).geneId.agg(set).to_dict()


def panel(u, mod, A, B_, C, mp):
    """Rows as v117_lib.panel: reference A, B (one called candidate) or R (frozen burden / CRISPRi), with the stratum given by the other source."""
    L = loci(u); g = {"A": calls(C, mod, A), "B": calls(C, mod, B_)}; n = lambda x: len(x) if x is not None else 0; rows = []  # noqa: E731
    for r in L.itertuples(index=True):
        s = mp.get(r.studyLocusId)
        if not isinstance(s, str):
            continue
        cand = set(r.candidates); k_ = {k: g[k].get(s, set()) & cand for k in "AB"}
        for k, o in (("A", "B"), ("B", "A")):
            if len(k_[k]) == 1:
                c = next(iter(k_[k])); rows.append((u, r.Index, k, c, "own_only" if not k_[o] else "mixed" if len(k_[o]) > 1 else "same" if c in k_[o] else "different", s, str(r.chrom), r.efo))
        for src, col in (("burden", r.call_burden), ("crispri", r.call_crispri)):
            if n(col) == 1:
                rows.append((u, r.Index, "R", col[0], src, s, str(r.chrom), r.efo))
    P = pd.DataFrame(rows, columns=["u", "i", "ref", "called", "stratum", "studyLocusId", "chrom", "efo"])
    P["cands"] = [list(x) for x in L.candidates.iloc[P.i]]; P["body"] = [sorted(x) for x in L.nearest_body.iloc[P.i]]; P["tss"] = [sorted(x) for x in L.nearest1.iloc[P.i]]; P["old_id"] = L.studyLocusId.to_numpy()[P.i]
    return P


def step_counts():
    C = coloc(); m = pd.read_parquet(OUT / "map.parquet").set_index("studyLocusId").cs26.to_dict(); V = B.T.V; out = {"loci": {u: {"v102": len(loci(u)), "mapped": int(loci(u).studyLocusId.map(m).notna().sum())} for u in ("UKB", "FinnGen")}, "pairs": {}}
    for nm, (mod, A, B_) in PAIRS.items():
        out["pairs"][nm] = {}
        for u in ("UKB", "FinnGen"):
            P = panel(u, mod, A, B_, C, m); P["cl"] = V.gene_clusters([sorted({c}.union(b, t)) for c, b, t in zip(P.called, P.body, P.tss)]); r = {}
            for k in "AB":
                x = P[P.ref == k]; r[k] = {"rows": len(x), "genes": int(x.called.nunique()), "strata": x.stratum.value_counts().to_dict()}
            d = P[P.stratum == "different"]; r["disagreement_loci"] = int((d.ref == "A").sum()); r["disagreement_clusters"] = int(d.cl.nunique()); w = d[d.ref == "A"].cl.value_counts(); r["disagreement_effective_clusters"] = round(float(w.sum() ** 2 / (w ** 2).sum()), 1) if len(w) else 0
            a, b = d[d.ref == "A"].set_index("i").called, d[d.ref == "B"].set_index("i").called; R = P[P.ref == "R"]; R = R[R.i.isin(a.index)]
            r["third_reference_at_disagreement"] = {"rows": len(R), "gene_clusters": int(R.cl.nunique()), "names_A_gene": int((R.called == R.i.map(a)).sum()), "names_B_gene": int((R.called == R.i.map(b)).sum())}
            r["third_reference_rows"] = int((P.ref == "R").sum())
            if mod in ("eqtl", "sqtl"):  # were these loci also disagreement loci of v117 with the same pair of genes?
                o = pd.read_parquet(REPO / f"results/v117_swap/rows_{mod}.parquet"); o = o[(o.u == u) & (o.stratum == "different")]; r["of_them_disagreement_loci_in_v117"] = int(a.index.isin(o.i).sum())
            out["pairs"][nm][u] = r
            print(nm, u, json.dumps(r), flush=True)
    json.dump(out, open(OUT / "counts.json", "w"), indent=1)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); B.configure()
    for s in sys.argv[1:]:
        {"map": step_map, "agg": step_agg, "gate": step_gate, "counts": step_counts}[s]()
