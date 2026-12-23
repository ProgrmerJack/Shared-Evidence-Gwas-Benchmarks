"""v126_02 — cS2G picks (full, and without its GTEx, both eQTL, or Promoter strategies) for the labelled loci of v126_00; arithmetic of v122_lib. No label is read.
Gate: full picks equal the cS2G gene stored in results/v112/loci.parquet wherever that file has one. Writes results/v126_headline/cs2g.parquet.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v122_second_method, v124_crispr_labels, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_02_cs2g.py  (logged runtime 24 s, logs/v126/v126_02_cs2g.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_02_cs2g.py
End of reproduction notes.
"""
from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v126_headline"
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v126_headline"), str(REPO / "code/2_evidence_sharing/v122_second_method"), str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v102_01_build import CS2G, cs2g_idpos  # noqa: E402
from v122_lib import K, W, Locus  # noqa: E402
from v126_00_universe import variants  # noqa: E402


def main():
    from pyliftover import LiftOver
    L = pd.read_parquet(OUT / "labels.parquet").drop_duplicates("studyLocusId"); V = variants(set(L.studyLocusId)).to_pandas(); lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); m = {}
    for v in V.variantId.unique():
        c, p = v.split("_")[:2]; r = lo.convert_coordinate(f"chr{c}", int(p)) if p.isdigit() else None; m[v] = int(r[0][1]) if r else -1
    V["pos"] = V.variantId.map(m); V["chrom"] = V.variantId.str.split("_").str[0]; V = V[V.pos > 0].reset_index(drop=True); V["vid"] = np.arange(len(V)); need = {c: set(g.pos) for c, g in V.groupby("chrom")}; ids = cs2g_idpos(need); sym = genes_pc().drop_duplicates("symbol").set_index("symbol").gene.to_dict(); P = []; print("variants", len(V), flush=True)
    for c in map(str, range(1, 23)):
        w = need.get(c, set()); R = []; last = None; g = -1
        with gzip.open(CS2G / f"cS2G.{c}.SGscore.gz", "rt") as fh:
            fh.readline()
            for line in fh:
                s, rest = line.split("\t", 1)
                if s != last:
                    g += 1; last = s; q = s.split(":")[1].split("_")[0] if ":" in s else None; p = (int(q) if q.isdigit() else -1) if q is not None else ids.get(s, -1); use = p in w
                if use:
                    gene, _, info = rest.rstrip("\n").split("\t"); d = dict(a.split("=") for a in info.strip("|").split("|")); R.append((g, p, gene, *[float(d.get(k, 0)) for k in K]))
        x = V[V.chrom == c].merge(pd.DataFrame(R, columns=["snp", "pos", "symbol", *K]), on="pos"); x["snp"] = c + ":" + x.snp.astype(str); P.append(x[["studyLocusId", "pip", "vid", "snp", "symbol", *K]])
    X = pd.concat(P, ignore_index=True); X["gene"] = X.symbol.map(sym); S = Locus(X); k = S.mask(L); z = lambda *n: np.where(np.isin(K, n), 0.0, W)  # noqa: E731
    arms = {"FULL": W, "noGTEX": z("GTeX_Finemapped"), "noEQTL": z("GTeX_Finemapped", "eQTLGen_Finemapped"), "noPROMOTER": z("Promoter")}; out = L[["studyLocusId"]].copy()
    for a, w in arms.items():
        t = S.picks(w, None, k); out[a] = [t.get(s, []) for s in out.studyLocusId]
    v = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "cs2g_top", "labelled"]).drop_duplicates("studyLocusId"); v = v[v.labelled].merge(out[["studyLocusId", "FULL"]], on="studyLocusId"); same = [sorted(a) == list(b) for a, b in zip(v.cs2g_top, v.FULL)]; print("gate: loci", len(v), "identical", sum(same), "with a pick", int((v.FULL.str.len() > 0).sum()))
    if not all(same):
        raise SystemExit("GATE FAILED")
    out.to_parquet(OUT / "cs2g.parquet", index=False); print({a: {"silent": float((out[a].str.len() == 0).mean()), "differs": float(np.mean([list(x) != list(y) for x, y in zip(out[a], out.FULL)]))} for a in arms})


if __name__ == "__main__":
    main()
