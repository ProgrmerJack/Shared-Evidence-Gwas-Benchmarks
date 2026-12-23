"""v127_01 — rows for the selection-cost test (analysis notes, Amendment 34). Labels are read from frozen files; nothing is scored.
One row = one credible set with exactly one called gene of one label type. Writes results/v127_selection_cost/{rows.parquet, links.parquet, build.json}.
Types. Shared with GTEx eQTL evidence: GTEX. Same kind, other data: EQTL_OTHER (called by other cohorts only). Shared with the Exon strategy: CODING_OWN. QTL types for L2G: SQTL, PQTL.
Little shared: BURDEN, CRISPRI (K562 and the new screens), METAB; CODING_IND (shares with Exon). Apart: PROTEIN (in effect cis-pQTL labels, review of v125).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v127_selection_cost/ (F49, F51); amendments named in its code: Amendment 34, Amendment 7.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v114_l2g_matrix, v117_swap, v121_where_which, v122_second_method, v124_crispr_labels, v125_qtl_new_labels, v129_true_value.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12/variant and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v127_selection_cost/v127_01_build.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v127/v127_01_build.py
End of reproduction notes.
"""
import glob
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; MAIN = REPO / "results/v127_selection_cost"; FILT = "--filtered" in sys.argv; OUT = MAIN / "filtered" if FILT else MAIN
sys.path[:0] = [str(REPO / "code" / d) for d in ("2_evidence_sharing/v122_second_method", "3_label_value/v121_where_which", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v112_independent_labels")]
import v121_01_build as B  # noqa: E402
from v102_01_build import CS2G, cs2g_idpos  # noqa: E402
from v122_lib import K, W, score_rows  # noqa: E402


def one(df, calls, typ):
    k = np.array([len(x) == 1 for x in calls]); d = df[k][["studyLocusId", "chromosome", "position"]].copy(); d["gene"] = [x[0] for x in calls if len(x) == 1]; d["type"] = typ; return d


def labels():
    L = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "chromosome", "position", "call_burden", "call_crispri", "call_coding_ind"]); P = []
    for c, t in (("call_burden", "BURDEN"), ("call_crispri", "CRISPRI"), ("call_coding_ind", "CODING_IND")):
        P.append(one(L, [list(x) for x in L[c]], t).assign(src=c))
    n = pd.read_parquet(REPO / "results/v124_crispr_labels/labels.parquet"); P.append(n[["studyLocusId", "chromosome", "position", "gene"]].assign(type="CRISPRI", src="new_screens"))
    m = pd.read_parquet(REPO / "results/v125_qtl_new_labels/panel.parquet"); m = m[m["set"].isin(["protein", "metabolite"])]; P.append(m[["studyLocusId", "chromosome", "position", "gene"]].assign(type=m["set"].map({"protein": "PROTEIN", "metabolite": "METAB"}), src="panel"))
    U = pd.read_parquet(REPO / "results/v102/loci_UKB.parquet", columns=["studyLocusId", "chrom", "pos", "candidates", "call_coding_own"]).rename(columns={"chrom": "chromosome", "pos": "position"}); P.append(one(U, [list(x) for x in U.call_coding_own], "CODING_OWN").assign(src="v102"))
    e = pd.read_parquet(REPO / "results/v117_swap/qtl_calls.parquet"); e = e[(e.ty == "eqtl") & e.sl.isin(set(U.studyLocusId))]; G, O = ({k: v for k, v in x.groupby("sl").gene.agg(set).items()} for x in (e[e.proj == "GTEx"], e[e.proj != "GTEx"])); D = U.drop_duplicates("studyLocusId")
    g = [sorted(G.get(s, set()) & set(c)) for s, c in zip(D.studyLocusId, D.candidates)]; o = [sorted(O.get(s, set()) & set(c)) if not a else [] for s, c, a in zip(D.studyLocusId, D.candidates, g)]; P += [one(D, g, "GTEX").assign(src="v117"), one(D, o, "EQTL_OTHER").assign(src="v117")]
    q = pd.read_parquet(REPO / "results/v114_l2g_matrix/qtl_calls_UKB.parquet").drop_duplicates("studyLocusId").set_index("studyLocusId").loc[D.studyLocusId]
    for c, t in (("call_eqtl_coloc", "EQTL"), ("call_sqtl_coloc", "SQTL"), ("call_pqtl_coloc", "PQTL")):
        P.append(one(D, [list(x) for x in q[c]], t).assign(src="v114"))
    P = pd.concat(P, ignore_index=True); P["chromosome"] = P.chromosome.astype(str); n0 = P.type.value_counts().to_dict()
    # the same credible set under several traits, or in both CRISPRi sources, is one row; two different genes for one set within a type: dropped
    P = P.drop_duplicates(["type", "studyLocusId", "gene"]); bad = P.duplicated(["type", "studyLocusId"], keep=False); return P[~bad].reset_index(drop=True), {"before_dedup": n0, "dropped_conflicting": P[bad].type.value_counts().to_dict()}


def coding_variants(ids):
    """Credible-set variants with a coding consequence for any gene (rule of v101 coding_variant_genes), one file and one row group at a time to stay within memory."""
    from v101_01_coverage import CODING
    out, want = set(), pa.array(sorted(ids))
    for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/variant/*.parquet"))):
        h = pq.ParquetFile(f)
        for i in range(h.num_row_groups):
            for b in h.iter_batches(batch_size=20_000, row_groups=[i], columns=["variantId", "transcriptConsequences"], use_threads=False):
                b = b.filter(pc.is_in(b.column(0), want))
                for v, tc in zip(b.column(0).to_pylist(), b.column(1).to_pylist()):
                    if any(set(x["variantFunctionalConsequenceIds"] or []) & CODING and x["targetId"] for x in tc or []):
                        out.add(v)
    return out


def labels_filtered():
    """Note 34a: burden, metabolite and CRISPRi labels of the frozen v129 panel, traits with a coincidental share of at most 25%; the other types as in the main run."""
    import hashlib
    h = dict(reversed(x.split()) for x in open(REPO / "audit/2026-12-11/LABEL_HASHES_V129.txt") if not x.startswith("#")); f = "results/v129_true_value/panel.parquet"
    if hashlib.sha256((REPO / f).read_bytes()).hexdigest() != h[f]:
        raise SystemExit("HOLD: v129 panel differs from its frozen hash")
    D = pd.read_parquet(REPO / f); D = D[D.type.isin(["burden", "metabolite", "crispri"]) & ((D.type == "crispri") | (D.trait_chance / D.trait_labels <= 0.25))]; D = D[D.groupby(["id", "trait"]).gene.transform("nunique") == 1]; n0 = D.groupby("type").gene.agg(["size", "nunique"]).to_dict("index")
    D = D.rename(columns={"id": "studyLocusId", "pos": "position"})[["studyLocusId", "chromosome", "position", "gene", "type"]].assign(src="v129"); D["type"] = D.type.map({"burden": "BURDEN", "metabolite": "METAB", "crispri": "CRISPRI"}); M = pd.read_parquet(MAIN / "rows.parquet", columns=["studyLocusId", "chromosome", "position", "gene", "type", "src"])
    P = pd.concat([D, M[M.type.isin(["GTEX", "EQTL_OTHER", "EQTL", "SQTL", "PQTL", "CODING_OWN"])]], ignore_index=True); P["chromosome"] = P.chromosome.astype(str); P = P.drop_duplicates(["type", "studyLocusId", "gene"]); bad = P.duplicated(["type", "studyLocusId"], keep=False); return P[~bad].reset_index(drop=True), {"filtered_before_dedup": n0, "dropped_conflicting": P[bad].type.value_counts().to_dict()}


def main():
    OUT.mkdir(parents=True, exist_ok=True); import v113_lib as T; T.require_frozen("matrix", None); P, meta = labels_filtered() if FILT else labels(); by = {c: g.sort_values("tss").reset_index(drop=True) for c, g in B.genes_pc().groupby("chrom")}; geo = {}
    for r in P.drop_duplicates("studyLocusId").itertuples(index=False):
        g = by[r.chromosome]; t = g.tss.to_numpy(); s = g.iloc[np.searchsorted(t, r.position - B.W):np.searchsorted(t, r.position + B.W, side="right")]; a, b = s.start.to_numpy(), s.end.to_numpy(); d = np.where((a <= r.position) & (r.position <= b), 0, np.minimum(abs(a - r.position), abs(b - r.position)))
        geo[r.studyLocusId] = (s.gene.tolist(), dict(zip(s.gene, d)), s.gene.to_numpy()[d == d.min()].tolist() if len(s) else [])
    P["cands"] = [geo[s][0] for s in P.studyLocusId]; P["body"] = [geo[s][2] for s in P.studyLocusId]; ok = [g in c for g, c in zip(P.gene, P.cands)]; meta["called_gene_not_candidate"] = P[~np.array(ok)].type.value_counts().to_dict(); P = P[ok].reset_index(drop=True)
    P["d_called"] = [int(geo[s][1][g]) for s, g in zip(P.studyLocusId, P.gene)]; P["rank"] = [sum(x < geo[s][1][g] for x in geo[s][1].values()) for s, g in zip(P.studyLocusId, P.gene)]
    from pyliftover import LiftOver
    V = B.read_sets(set(P.studyLocusId)); print("variants", len(V), V.columns.tolist(), flush=True); cod = coding_variants(set(V.variantId)); print('coding', len(cod), flush=True); P["coding_in_set"] = P.studyLocusId.map(V.assign(c=V.variantId.isin(cod)).groupby("studyLocusId").c.any())
    if P.coding_in_set.isna().any():
        raise RuntimeError("credible set without variants")
    lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); hg, need = {}, {}
    for v in V.variantId.unique():
        c, p = v.split("_")[:2]; r = lo.convert_coordinate(f"chr{c}", int(p)) if p.isdigit() else None
        if r:
            hg[v] = int(r[0][1]); need.setdefault(c, set()).add(hg[v])
    pip = "pip" if "pip" in V else "posteriorProbability"; V = V.assign(chrom=V.variantId.str.split("_").str[0], pos=V.variantId.map(hg)).dropna(subset=["pos"]); V["pos"] = V.pos.astype("int64"); V = V.rename(columns={pip: "pip"})[["studyLocusId", "chrom", "pos", "pip"]]; V["pip"] = V.pip.fillna(0.0); V["vid"] = np.arange(len(V)); ids = cs2g_idpos(need); sym = B.genes_pc().drop_duplicates("symbol").set_index("symbol").gene.to_dict(); parts = []; ix = {k: i for i, k in enumerate(K)}; worst = 0.0
    for c in [str(i) for i in range(1, 23)]:
        rows, pub, last, g = [], [], None, -1; nd = need.get(c, set()); keep = False
        with gzip.open(CS2G / f"cS2G.{c}.SGscore.gz", "rt") as fh:
            fh.readline()
            for line in fh:
                s, gene, sc, info = line.rstrip("\n").split("\t")
                if s != last:
                    g += 1; last = s; q = s.split(":")[1].split("_")[0] if ":" in s else None; p = (int(q) if q.isdigit() else -1) if q is not None else ids.get(s, -1); keep = p in nd
                if keep:
                    v = [0.0] * 7
                    for a in info.strip("|").split("|"):
                        k, x = a.split("="); v[ix[k]] = float(x)
                    rows.append((g, p, gene, *v)); pub.append(float(sc))
        R = pd.DataFrame(rows, columns=["snp", "pos", "symbol", *K]); worst = max(worst, float(np.abs(score_rows(R[K].to_numpy(), R.snp.to_numpy(), W) - np.array(pub)).max())); m = V[V.chrom == c].merge(R, on="pos"); m["snp"] = c + ":" + m.snp.astype(str); parts.append(m.drop(columns=["chrom", "pos"])); print("chromosome", c, len(m), flush=True)
    X = pd.concat(parts, ignore_index=True); X["gene"] = X.symbol.map(sym); X = X.drop(columns="symbol").astype({k: "float32" for k in K}); X.to_parquet(OUT / "links.parquet", index=False)
    meta["gate_published_score_max_diff"] = worst; P.to_parquet(OUT / "rows.parquet", index=False); meta["rows"] = P.groupby("type").agg(rows=("gene", "size"), genes=("gene", "nunique"), nearest=("rank", lambda x: float((x == 0).mean())), coding=("coding_in_set", "mean")).round(3).to_dict("index")
    json.dump(meta, open(OUT / "build.json", "w"), indent=1); gate(P, X, meta)


def gate(P, X, meta):
    """Published weights must give the stored cS2G gene: v102 picks file (after Amendment 7) for the v102 loci, v112 for its labelled loci (it stores none for the others)."""
    from v122_lib import Locus
    S = Locus(X); a = P.drop_duplicates("studyLocusId").rename(columns={"cands": "candidates"}); mine = dict(zip(a.studyLocusId, S.restrict(a, W))); meta["gate_stored_pick"] = {}
    v2 = pd.read_parquet(REPO / "results/v102/cs2g_picks_UKB.parquet", columns=["studyLocusId", "cs2g_top"]); v12 = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "cs2g_top", "labelled"]); v12 = v12[v12.labelled]
    for n, d in (("v102", v2), ("v112_labelled", v12)):
        d = d.drop_duplicates("studyLocusId"); d = d[d.studyLocusId.isin(mine)]; meta["gate_stored_pick"][n] = {"compared": len(d), "identical": int(sum(sorted(x) == mine[s] for s, x in zip(d.studyLocusId, d.cs2g_top)))}
    json.dump(meta, open(OUT / "build.json", "w"), indent=1); print(json.dumps(meta["gate_stored_pick"]))
    if any(v["compared"] != v["identical"] for v in meta["gate_stored_pick"].values()) or meta["gate_published_score_max_diff"] > 0.00051:
        raise SystemExit("GATE FAILED")


if __name__ == "__main__":
    sys.exit(gate(pd.read_parquet(OUT / "rows.parquet"), pd.read_parquet(OUT / "links.parquet"), json.load(open(OUT / "build.json"))) if "--gate" in sys.argv else main())
