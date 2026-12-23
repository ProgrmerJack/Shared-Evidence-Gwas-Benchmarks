"""v156 shared definitions: do the known-truth results hold for proteins that are not secreted?
Annotation (fixed before any outcome by stratum): Human Protein Atlas 26.0 (Data/hpa_v26/proteinatlas.tsv.zip), column 'Secretome location'. SECRETED = the location starts with 'Secreted' (to blood, to extracellular matrix,
in brain, in other tissues, unknown location, ...) or is 'Immunoglobulin genes'; NOT SECRETED = every other HPA gene (no secretome location, or 'Intracellular and membrane'); encoding genes absent from HPA (by Ensembl id) are
left out of both strata and counted. Signals: the single GTEx calls of each known-truth set (v152_lib.gtex_single: first set 1,568, replication 2,221); PRIMARY unit = both sets pooled (each gene weight 1 per set, blocks rebuilt
over the pooled signals, v152_lib.pooled_blocks); each set also alone.
Quantities by stratum, as in v136/v138: (1) share of single GTEx calls that are wrong; (2) where GTEx is wrong and the other bulk cohorts (stored calls, source 'eother') name one gene, share naming the same wrong gene;
(3) cS2G overstatement = gain from the GTEx strategy on the call-built label minus gain by the encoding gene, same signals (silence filled by the nearest gene body; v152_lib.judges). Difference between strata = not secreted minus secreted,
paired draws of one bootstrap over all signals.
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v156_secreted"; HPA = REPO / "Data/hpa_v26/proteinatlas.tsv.zip"
sys.path.insert(0, str(REPO / "code/4_consequences/v152_second_source"))
import v152_lib as V  # noqa: E402

A = V.A; SETS = V.SETS


def hpa():
    t = pd.read_csv(zipfile.ZipFile(HPA).open("proteinatlas.tsv"), sep="\t", usecols=["Ensembl", "Secretome location", "Protein class"], low_memory=False).dropna(subset=["Ensembl"]).drop_duplicates("Ensembl")
    loc = t["Secretome location"].fillna(""); t["secreted"] = loc.str.startswith("Secreted") | (loc == "Immunoglobulin genes"); return t.set_index("Ensembl")


def signals(which, H):
    """Single GTEx calls of set `which` with stratum, wrong flag, other-cohort calls and the three per-signal cS2G gains (rows x seeds)."""
    out, K, D = V.gtex_single(which); Z = V.picks(out); D["stratum"] = np.where(~D.truth.isin(H.index), "not in HPA", np.where(D.truth.map(H.secreted).fillna(False).astype(bool), "secreted", "not secreted")); D["wrong"] = D.called != D.truth
    e = pd.read_parquet(out / "calls.parquet", columns=["studyLocusId", "source_e", "genes"]); e = e[e.source_e == "eother"].set_index("studyLocusId").genes; g = [list(e.get(s, [])) for s in D.studyLocusId]
    D["o_one"] = [len(x) == 1 for x in g]; D["o_same"] = [len(x) == 1 and x[0] == c for x, c in zip(g, D.called)]; D["set"] = SETS[which]; J = V.judges(D.assign(rg=D.rc, ro=D.rc), Z); D = D.drop(columns=["li", "rt", "rc", "rg"], errors="ignore"); return D, J["G"] - J["T"]


def both(H):
    a, b = signals(0, H), signals(1, H); P = pd.concat([a[0], b[0]], ignore_index=True); P["gene_set"], P["block_set"] = P.gene, P.block; P["gene"] = P.set + "|" + P.gene; P["block"] = V.pooled_blocks(P); return P, np.concatenate([a[1], b[1]])
