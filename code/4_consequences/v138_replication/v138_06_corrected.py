"""v138_06 — Note 46a, fixed before any outcome was opened. Functions of v138_04, registered output unchanged. (1) Olink assays that stand for more than one gene are left out (the registered code gave them one arbitrary gene). (2) The row "never measured
in UKB-PPP" by the study table of UKB-PPP; the registered row of that name means "no cis signal in the set of F61". (3) Leaving one study out is judged by the word, not by the sign. Writes results/v138_replication/corrected.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v138_replication/ (F65); amendments named in its code: Amendment 46, Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v122_second_method, v136_real_errors.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/pqtl_epic.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v138_replication/v138_06_corrected.py  (logged runtime 2 s, logs/v138/v138_06_corrected.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v138/v138_06_corrected.py
End of reproduction notes.
"""
import glob
import json
import re
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.argv = sys.argv[:1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v138_04_analysis as M  # noqa: E402

OUT, OLD, REPO, P = M.OUT, M.OLD, M.REPO, M.P; P.OUT = OUT; K = P.Cand(); L = pd.read_parquet(OUT / "loci.parquet"); D = pd.read_parquet(OUT / "calls.parquet"); Z = {"cs2g": {a: v for a, v in np.load(OUT / "picks_cs2g.npz").items()}}
t = pd.read_csv(glob.glob(str(REPO / "Data/pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); n = t.groupby("OlinkID").ensembl_gene_id.nunique(); multi = set(n.index[n > 1]); ph = set(t.pheno[t.OlinkID.isin(multi)]); st = ds.dataset(sorted(glob.glob(str(Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction/study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "geneId", "projectId", "traitFromSource"], filter=pc.field("projectId") == "UKB_PPP_EUR").to_pandas(); measured = set(st.geneId.dropna())
multi |= {re.search(r"(OID\d+)", s)[1] for s, tr in zip(st.studyId, st.traitFromSource) if "_" in str(tr).split(":")[0]}  # e.g. DEFB4A_DEFB4B
ph |= {p for p, o in zip(t.pheno, t.OlinkID) if o in multi}; L["multi"] = L.assay.isin(multi | ph); L["measured"] = L.gene.isin(measured)
Q = M.__dict__; alt = K.K[K.K.pip_alter >= .5]; enc = dict(zip(L.studyLocusId, L.gene)); tr_alt = set(K.K.studyLocusId[K.K.truth & (K.K.pip_alter > .01)]); pairs = {(enc[s], g) for s, g in zip(alt.studyLocusId, alt.gene) if g != enc[s] and s not in tr_alt}; o = pd.read_parquet(OLD / "cand.parquet", columns=["studyLocusId", "gene", "pip_alter", "truth"]); oe = dict(zip(o.studyLocusId[o.truth], o.gene[o.truth])); ot = set(o.studyLocusId[o.truth & (o.pip_alter > .01)]); x = o[(o.pip_alter >= .5) & ~o.truth]; pairs |= {(oe[s], g) for s, g in zip(x.studyLocusId, x.gene) if s not in ot}
D = D[(D.source_e == "gtex") & D.single].merge(L[["studyLocusId", "study", "gene", "block", "rank_true", "multi", "measured"]], on="studyLocusId"); D["li"] = np.searchsorted(K.sl, D.studyLocusId.to_numpy(str)); D["rt"] = K.row(D.studyLocusId, D.truth); D["rc"] = K.row(D.studyLocusId, D.called); D["named"] = [(a, b) in pairs for a, b in zip(D.gene, D.called)]; k1, k2 = "silence filled by the nearest gene (fixed in advance)", "silence earns nothing"; pr = D[D.study.isin(M.ALL4) & ~D.named]; assert len(pr) == 2224; c = pr[~pr.multi]; res = {"assays that stand for several genes": len(multi), "signals left out for it": int(pr.multi.sum())}
for nm, q in (("CORRECTED PRIMARY: several-gene assays left out", c), ("proteins never measured in UKB-PPP", c[~c.measured]), ("proteins measured in UKB-PPP", c[c.measured]), *[(f"without {s}", c[c.study != s]) for s in M.ALL4], ("UKB-PPP in-sample, not independent", D[(D.study == "UKB_INSAMPLE") & ~D.named & ~D.multi])):
    q = q.reset_index(drop=True); res[nm] = {k1: M.cell(Z, q, "cs2g", "FULL", "noGTEX"), k2: M.cell(Z, q, "cs2g", "FULL", "noGTEX", False)}
res["words when one study is left out"] = {s: res[f"without {s}"][k1]["word"] for s in M.ALL4}; json.dump(res, open(OUT / "corrected.json", "w"), indent=1); print("finished")
