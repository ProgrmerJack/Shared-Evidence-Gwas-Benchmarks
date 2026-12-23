"""v136_04 — Amendment 44, SECONDARY and NOT the published method: FLAMES's evidence score at cis-pQTL loci with a GTEx call. MAGMA gene scores need the full statistics of every protein and are not on disk: they are set to 0 (on the authors' loci
this changes the top gene at 32%), and the GTEx tissues are weighted equally because the tissue weights come from MAGMA. Annotation code of v128_02, unchanged, on these loci. With and without the GTEx feature, and without both features that hold GTEx.
Writes results/v136_real_errors/{flames/,picks_flames.npz}. No pick is compared with the truth.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v136_real_errors/ (F61, F62); amendments named in its code: Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v122_second_method, v123_swap_2612, v124_crispr_labels, v128_third_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v136_real_errors/v136_04_flames.py  (logged runtime 14 min, logs/v136/v136_04_flames.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/30_v136/v136_04_flames.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v136_real_errors"; W = OUT / "flames"; sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "code/2_evidence_sharing/v128_third_method"), str(REPO / "code/1_core/v100_v104_corrected_pipeline"), str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits")]
import v128_01_inputs as I  # noqa: E402
import v128_02_annotate as A  # noqa: E402
import v128_03_matrix as M  # noqa: E402
from v136_02_picks import Cand  # noqa: E402


class One(dict):
    def __missing__(self, k):
        return 1.0


C = ("CLPP_GTEX_tissue_weighted_eQTL_sum", "mean_CLPP_eQTL_eQTLCatalog_max"); D = pd.read_parquet(OUT / "calls.parquet"); use = sorted(set(D.studyLocusId[D.source_e == "gtex"])); W.mkdir(exist_ok=True); (W / "pops/P").mkdir(parents=True, exist_ok=True); pd.DataFrame({"GENE": ["none"], "ZSTAT": [0.0]}).to_csv(W / "pops/P/magma.genes.out", sep=" ", index=False)
A.labelled = lambda: pd.DataFrame({"efo": "P", "studyLocusId": use}); A.OUT, A.POPS, A.TRAITS = W, W / "pops", ["P"]; load = A.json.load


class J:
    """json with equal tissue weights in place of tissue.json."""
    load = staticmethod(lambda f: {"P": One()}); dumps, dump = json.dumps, json.dump


A.json = J; A.step_variants(); (W / "tissue.json").write_text("{}"); A.step_annotate(); M.OUT = W; (W / "inputs.json").write_text((REPO / "results/v128_third_method/inputs.json").read_text()); T = M.flames_table(); K = Cand(); r = K.row(T.sl, T.ensg); k = r >= 0; print("rows", len(T), "candidates", int(k.sum()), "loci", T.sl[k].nunique(), "of", len(use), flush=True); o = {}
for nm, cols in (("FULL", ()), ("noGTEX", C[:1]), ("noGTEXcopies", C)):
    x = T.copy()
    for c in cols:
        x[c] = 0.0; x["rel_" + c] = 0.0
    s = np.full(len(K.K), -np.inf); s[r[k]] = I.score(x)[k]; p, n = K.one(s); o[nm] = p; o[nm + "_tied"] = n > 1
m = o["FULL"] >= 0; np.savez_compressed(OUT / "picks_flames.npz", sl=K.sl, **o); print("loci scored", int(m.sum()), "tied %", round(100 * float(o["FULL_tied"][m].mean()), 2), "pick differs without GTEx %", round(100 * float((o["FULL"] != o["noGTEX"])[m].mean()), 1))
