"""v131_08 — Note 38b: position-calibrated decoys. In every locus with a label of the kind, the labelled gene swaps its evidence with a carrier drawn with the probability that real evidence of the kind has at that position, the own
gene included (conditional logit on distance, fitted on the other half of the chromosomes; definition and code of Amendment 42, v135_lib.weighted_swaps). The registered scoring scripts run unchanged on these maps, FULL models only;
their picks with true evidence must equal the stored ones. No label is compared with a pick. Steps: cs2g_flames | l2g25 | l2g26 (.venv_xgb341). Writes results/v131_false_evidence/calibrated/picks_*.npz.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v131_false_evidence/ (F48, F54, F57); amendments named in its code: Amendment 38, Amendment 36, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v119_external, v122_second_method, v123_swap_2612, v124_crispr_labels, v128_third_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_26_12/l2g_feature_matrix, Data/ot_gold_standards and 2 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v131_false_evidence/v131_08_calibrated.py cs2g_flames  (logged runtime 53 s, logs/v131/v131_08_cs2g_flames.log)
  Run: .venv/bin/python code/4_consequences/v131_false_evidence/v131_08_calibrated.py l2g25  (logged runtime 3 min, logs/v131/v131_08_l2g25.log)
  Run: .venv_xgb341/bin/python code/4_consequences/v131_false_evidence/v131_08_calibrated.py l2g26  (logged runtime 11 min, logs/v131/v131_08_l2g26.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/26_v131/v131_08_calibrated.py
End of reproduction notes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1] / "6_remedies/v135_remedy")]
import v131_lib as L  # noqa: E402

BASE_OUT = L.OUT; CAL = BASE_OUT / "calibrated"; BaseMover = L.Mover


class CalMover(BaseMover):
    """Mover whose only mode is 'calibrated'; maps are made once per evidence kind from the label rows (UKB and FinnGen together)."""

    def __init__(self, M=None):
        super().__init__(pd.read_parquet(BASE_OUT / "master.parquet") if M is None else M); self.maps = {}; self.R = pd.read_parquet(BASE_OUT / "labels.parquet", columns=["studyLocusId", "label", "called", "chrom"]); c = self.R.drop_duplicates("studyLocusId").set_index("studyLocusId").chrom; self.ch = c.reindex(self.sl).fillna("0").astype(str).to_numpy()

    def dest(self, mode, kind, draw):
        if mode != "calibrated":
            return super().dest(mode, kind, draw) if len(L.MODES) == 3 else np.arange(self.n)  # while scoring, the variant with all families moved is not used: left unmoved
        if kind not in self.maps:
            import v135_lib as Q
            q = self.R[self.R.label == kind].drop_duplicates("studyLocusId"); r = self.row(q.studyLocusId, q.called); self.maps[kind] = Q.weighted_swaps(self, r[r >= 0], kind, self.ch)
        return self.maps[kind][draw]


def only_full(a):
    return S.job_(a) if a[0] == "FULL" else (a, {})


def check(f):
    a, b = np.load(CAL / f), np.load(BASE_OUT / f); k = [x for x in a.files if "|real|" in x]; same = sum(np.array_equal(a[x], b[x]) for x in k); print(f, "picks with true evidence equal to the stored ones:", same, "of", len(k), flush=True)
    if same != len(k):
        raise SystemExit("GATE FAILED")


if __name__ == "__main__":
    step = sys.argv[1]; sys.argv = sys.argv[:1]; CAL.mkdir(exist_ok=True)
    for f in ("master.parquet", "labels.parquet", "reference.parquet"):
        if not (CAL / f).exists():
            (CAL / f).symlink_to(Path("..") / f)
    L.MODES, L.OUT, L.Mover = ("calibrated",), CAL, CalMover
    if step == "cs2g_flames":
        import v131_03_cs2g_flames as S
        V = CalMover(); S.cs2g(V); S.flames(V); check("picks_cs2g.npz"); check("picks_flames.npz"); import v131_07_flames2; check("picks_flames2.npz")  # noqa: E401, F401
    elif step == "l2g25":
        import v131_01_l2g25 as S
        V = CalMover(); [V.dest("calibrated", k, 0) for k in ("pqtl", "eqtl", "sqtl")]; L.Mover = S.Mover = lambda: V; S.SRC = {}; S.job_, S.job = S.job, only_full; S.main(); check("picks_l2g25.npz")
    elif step == "l2g26":
        import v131_02_l2g2612 as S
        V = CalMover(); [V.dest("calibrated", k, 0) for k in ("pqtl26", "eqtl26", "sqtl26")]; L.Mover = S.Mover = lambda: V; S.DROP = {"FULL": ()}; S.main(); check("picks_l2g26.npz")
