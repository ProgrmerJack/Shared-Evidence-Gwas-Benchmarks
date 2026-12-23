"""v132_01 — label rows, variant links and movable genes for Amendment 39. No pick of a method is read and nothing is scored.
Types. Little shared, filtered (frozen v129 panel, coincidental share at most 25%): BURDEN, CRISPRI, METAB, MENDEL (new type, no earlier use in v127). QTL-built, UKB loci (v102 / v114 / v117): EQTL, SQTL, PQTL, GTEX. QTL-built, loci of other cohorts (v126; none was used in v127 or its review; studies of a protein's own level left out): XE, XS, XP, XG.
QTL-built types: at most 6 random loci per gene. For every little-shared row also the gene called by eQTL, sQTL and pQTL colocalisation at the same locus, where exactly one is called (two judges, same loci).
Writes results/v132_training_cost/{rows,links,master}.parquet, build.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v132_training_cost/ (F59, F60); amendments named in its code: Amendment 39, Amendment 38, Amendment 34, Amendment 41.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v114_l2g_matrix, v117_swap, v121_where_which, v122_second_method, v123_swap_2612, v124_crispr_labels, v125_qtl_new_labels, v126_headline, v127_selection_cost, v129_true_value, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target and 5 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v132_training_cost/v132_01_rows.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v132/v132_01_rows.py
End of reproduction notes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v132_training_cost"; CAPQ = 6; QCOL = ("q_e", "q_s", "q_p")
sys.path[:0] = [str(REPO / "code" / d) for d in ("4_consequences/v127_selection_cost", "4_consequences/v131_false_evidence")]
import v127_01_build as A  # noqa: E402


def labels():
    import hashlib
    h = dict(reversed(x.split()) for x in open(REPO / "audit/2026-12-11/LABEL_HASHES_V129.txt") if not x.startswith("#")); f = "results/v129_true_value/panel.parquet"
    if hashlib.sha256((REPO / f).read_bytes()).hexdigest() != h[f]:
        raise SystemExit("HOLD: v129 panel differs from its frozen hash")
    D = pd.read_parquet(REPO / f); D = D[(D.type == "crispri") | (D.trait_chance / D.trait_labels <= .25)]; D = D[D.groupby(["id", "trait"]).gene.transform("nunique") == 1]; D = D.rename(columns={"id": "studyLocusId", "pos": "position"})[["studyLocusId", "chromosome", "position", "gene", "type"]].assign(src="v129"); D["type"] = D.type.map({"burden": "BURDEN", "metabolite": "METAB", "crispri": "CRISPRI", "mendelian": "MENDEL"})
    M = pd.read_parquet(A.MAIN / "rows.parquet", columns=["studyLocusId", "chromosome", "position", "gene", "type"]); M = M[M.type.isin(["EQTL", "SQTL", "PQTL", "GTEX"])].assign(src="UKB"); X = pd.read_parquet(REPO / "results/v126_headline/labels.parquet"); X = X[X.label.isin(["eqtl_coloc", "sqtl_coloc", "pqtl_coloc", "eqtl_gtex"]) & ~X.protein_trait.astype(bool) & X.in_candidates.astype(bool)]; X = X.assign(type=X.label.map({"eqtl_coloc": "XE", "sqtl_coloc": "XS", "pqtl_coloc": "XP", "eqtl_gtex": "XG"}), src="other")[["studyLocusId", "chromosome", "position", "gene", "type", "src"]]
    P = pd.concat([D, M, X], ignore_index=True); P["chromosome"] = P.chromosome.astype(str); P = P.drop_duplicates(["type", "studyLocusId", "gene"]); bad = P.duplicated(["type", "studyLocusId"], keep=False); P = P[~bad]; r = np.random.default_rng(20261421); P["z"] = r.random(len(P)); q = P.src != "v129"; P = pd.concat([P[~q], P[q].sort_values("z").groupby(["type", "gene"]).head(CAPQ)]).drop(columns="z").sort_values(["type", "studyLocusId"]).reset_index(drop=True); return P, {"dropped_conflicting": int(bad.sum())}


def second_judge():
    """One gene called by eQTL, sQTL, pQTL colocalisation at a locus (None otherwise): v114 for UKB loci, v126 for other cohorts."""
    o = {}
    for u in ("UKB", "FinnGen"):
        q = pd.read_parquet(REPO / f"results/v114_l2g_matrix/qtl_calls_{u}.parquet").drop_duplicates("studyLocusId")
        for c, k in zip(("call_eqtl_coloc", "call_sqtl_coloc", "call_pqtl_coloc"), QCOL):
            o.setdefault(k, {}).update({s: x[0] for s, x in zip(q.studyLocusId, q[c]) if x is not None and len(x) == 1})
    X = pd.read_parquet(REPO / "results/v126_headline/labels.parquet"); X = X[X.in_candidates.astype(bool)]
    for c, k in zip(("eqtl_coloc", "sqtl_coloc", "pqtl_coloc"), QCOL):
        y = X[X.label == c].groupby("studyLocusId").gene.agg(lambda v: sorted(set(v))); o[k].update({s: v[0] for s, v in y.items() if len(v) == 1})
    return o


def master(P):
    """One row per locus x candidate: distances to body and TSS, rank, and whether the gene has a QTL of its own (bystander rule of Amendment 38)."""
    import v131_00_build as B
    from v131_lib import KINDS
    G = B.qtl_genes(); gp = B.genes_pc().drop_duplicates("gene").set_index("gene"); e = P.drop_duplicates("studyLocusId"); M = e[["studyLocusId", "position", "cands"]].explode("cands").rename(columns={"cands": "gene"}); g = gp.loc[M.gene]; a, b, p = g.start.to_numpy(), g.end.to_numpy(), M.position.to_numpy(); M["dbody"] = np.where((a <= p) & (p <= b), 0, np.minimum(abs(a - p), abs(b - p))); M["dtss"] = abs(g.tss.to_numpy() - p); M = M.sort_values(["studyLocusId", "dbody", "dtss", "gene"]); M["rank"] = M.groupby("studyLocusId").cumcount(); M = M.sort_values(["studyLocusId", "gene"]).reset_index(drop=True)
    for k in KINDS:
        M[f"q_{k}"] = M.gene.isin(G[k])
    M.drop(columns="position").to_parquet(OUT / "master.parquet", index=False); print("master", len(M), "genes with a QTL of their own, share of candidates: any", round(M.q_any.mean(), 3), "gtex", round(M.q_gtex.mean(), 3), flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); A.OUT, A.FILT, A.labels_filtered = OUT, True, labels; A.main(); P = pd.read_parquet(OUT / "rows.parquet"); J = second_judge()
    for k in QCOL:
        x = P.studyLocusId.map(J[k]); ok = np.array([isinstance(g, str) and g in set(c) for g, c in zip(x, P.cands)]); P[k] = np.where(ok & (P.src == "v129"), x, None)
    P.to_parquet(OUT / "rows.parquet", index=False); q = P[P.src == "v129"]; h = q[list(QCOL)].notna().any(axis=1); print(q.assign(two=h).groupby("type").agg(rows=("gene", "size"), two_judges=("two", "sum")), q[h].groupby("type").gene.nunique()); master(P)
