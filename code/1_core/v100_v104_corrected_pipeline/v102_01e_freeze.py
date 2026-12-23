"""v102_01e — Amendment 21: final label definitions, then FROZEN. In results/v102/loci_<U>.parquet it recomputes call_burden
(mismatched trait mappings dropped) and call_chembl (single proteins; complexes only when every member is the recorded binding
target) and adds two SENSITIVITY columns that no primary analysis reads:
  sens_coding_ind_same_study  coding_ind with the neighbouring credible set taken from the lead's own study only
  sens_crispri_blood          call_crispri at loci of blood-cell traits only (name rule BLOOD, below); empty elsewhere
The previous definitions are recomputed first and must reproduce the stored columns exactly. --write saves (atomic rename) the
loci files, burden_pairs_corrected.parquet, chembl_pairs_corrected.parquet and freeze_meta.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v102/ (F10, F11, F25, F29, F30); amendments named in its code: Amendment 7, Amendment 6, Amendment 17, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_01e_freeze.py --write  (logged runtime 7 min, logs/A21/v102_01e_write.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v102_01e_freeze.py
End of reproduction notes.
"""
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "1_core/v112_independent_labels")]
from v101_01_coverage import CHEMBL, OT, OTL, W, chembl_pairs, coding_variant_genes, mismapped_burden, pds, trait_relation  # noqa: E402
from v112_01_build import read_sets  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v102"
BLOOD = re.compile(r"erythrocyte|reticulocyte|corpuscular|^hemoglobin measurement$|hematocrit|platelet (count|volume|crit|component)|leukocyte|lymphocyte|neutrophil|monocyte|eosinophil|basophil"
                   r"|granulocyte|red cell|red blood cell|polycythemia|myeloproliferative", re.I)
NOT_BLOOD = re.compile(r"^level of|receptor|antigen|factor|protein|hba1c", re.I)


def is_blood(name):
    return bool(BLOOD.search(name) and not NOT_BLOOD.search(name))


def chembl_genes(pairs):
    a2g = {}
    for r in pds(OTL / "target", ["id", "proteinIds"]).itertuples(index=False):
        for p in (r.proteinIds if r.proteinIds is not None else []):
            if p["source"] in ("uniprot_swissprot", "uniprot_trembl"):
                a2g.setdefault(p["id"], set()).add(r.id)
    x = pairs.assign(geneId=pairs.acc.map(lambda a: sorted(a2g.get(a, ()))), diseaseId=pairs.efo.str.replace(":", "_", regex=False)).explode("geneId")
    return x.dropna(subset=["geneId"])[["geneId", "diseaseId"]].drop_duplicates().sort_values(["diseaseId", "geneId"]).reset_index(drop=True)


def same_study(L):
    """coding_ind with neighbours from the lead's own study (the v112_01 rule)."""
    sid = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId"], pc.field("studyLocusId").isin(sorted(set(L.studyLocusId)))).set_index("studyLocusId").studyId
    study = L.studyLocusId.map(sid)
    st = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "chromosome", "position", "pValueMantissa", "pValueExponent", "confidence"], pc.field("studyId").isin(sorted(set(study))))
    st = st[st.confidence.str.startswith("SuSiE") & (np.log10(st.pValueMantissa.clip(lower=1e-300)) + st.pValueExponent <= np.log10(5e-8))]
    hi = read_sets(set(st.studyLocusId), pip=0.5); cod = coding_variant_genes(set(hi.variantId)); hi = hi[hi.variantId.isin(cod)]
    cg = hi.groupby("studyLocusId").variantId.agg(lambda v: set().union(*[cod[x] for x in v])).to_dict(); st = st[st.studyLocusId.isin(cg)]
    nb = {k: (g.position.to_numpy(), g.studyLocusId.to_numpy()) for k, g in st.groupby(["studyId", "chromosome"])}; near = []
    for s, c, p, sl in zip(study, L.chrom.astype(str), L.pos, L.studyLocusId):
        q = nb.get((s, c)); near.append([] if q is None else [x for x in q[1][np.abs(q[0] - p) <= W] if x != sl])
    vs = read_sets({s for s, n in zip(L.studyLocusId, near) if n} | {x for n in near for x in n}).groupby("studyLocusId").variantId.agg(set)
    return [sorted(set().union(*[cg[x] for x in n if not (vs[x] & vs[s])]) & set(c)) if n else [] for n, s, c in zip(near, L.studyLocusId, L.candidates)]


def main():
    write = "--write" in sys.argv; after = "--after" in sys.argv
    b = pds(REPO / "Data/genebass/ot_25_12_evidence_gene_burden", ["targetId", "diseaseId", "projectId", "statisticalMethod", "diseaseFromSource"])
    b = b[(b.projectId == "Genebass") & (b.statisticalMethod != "synonymous")].rename(columns={"targetId": "geneId"}); mis = mismapped_burden(b)
    con = sqlite3.connect(f"file:{CHEMBL}?mode=ro", uri=True); rel = trait_relation()
    P = {"burden": [x[["geneId", "diseaseId"]].drop_duplicates() for x in (b, b[~mis])], "chembl": [chembl_genes(chembl_pairs(con, r)) for r in (False, True)]}
    M = {k: [p.groupby("diseaseId").geneId.agg(set).to_dict() for p in v] for k, v in P.items()}
    nm = pds(OTL / "disease", ["id", "name"]).set_index("id").name
    meta = {"pairs": {k: {"old": len(v[0]), "new": len(v[1])} for k, v in P.items()},
            "burden_phenotypes_dropped": {f"{nm[d]} <- {s}": int(g.geneId.nunique()) for (d, s), g in b[mis].groupby(["diseaseId", "diseaseFromSource"])}, "write": write}
    V2 = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["efo", "studyLocusId", "call_coding_ind"])
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(OUT / f"loci_{u}.parquet"); C = [set(c) for c in L.candidates]; meta[u] = {}

        def lab(k, j):
            if k == "burden":
                return [sorted(M[k][j].get(e, set()) & c) for e, c in zip(L.efo, C)]
            z = {e: set().union(*[M[k][j].get(d, set()) for d in rel.get(e, {e})]) for e in L.efo.unique()}
            return [sorted(z[e] & c) for e, c in zip(L.efo, C)]
        for k in ("burden", "chembl"):
            o, n = lab(k, 0), lab(k, 1)
            if (n if after else o) != [sorted(x) for x in L[f"call_{k}"]]:
                raise RuntimeError(f"{u} {k}: stored calls not reproduced")
            meta[u][k] = {"single_old": sum(len(x) == 1 for x in o), "single_new": sum(len(x) == 1 for x in n), "loci_changed": sum(x != y for x, y in zip(o, n)),
                          "single_lost": sum(len(x) == 1 and len(y) != 1 for x, y in zip(o, n)), "single_gained": sum(len(x) != 1 and len(y) == 1 for x, y in zip(o, n))}
            L[f"call_{k}"] = n
        s1 = same_study(L); s2 = [list(x) if is_blood(str(nm.get(e, ""))) else [] for e, x in zip(L.efo, L.call_crispri)]
        if after and ([list(x) for x in L.sens_coding_ind_same_study] != s1 or [list(x) for x in L.sens_crispri_blood] != s2):
            raise RuntimeError(f"{u}: stored sensitivity columns not reproduced")
        L["sens_coding_ind_same_study"], L["sens_crispri_blood"] = s1, s2
        m = L.merge(V2, on=["efo", "studyLocusId"], suffixes=("", "_v112")); eq = float(np.mean([sorted(a) == sorted(c) for a, c in zip(m.sens_coding_ind_same_study, m.call_coding_ind_v112)]))
        one = lambda c: int((L[c].str.len() == 1).sum())  # noqa: E731
        meta[u]["coding_ind"] = {"single_registered": one("call_coding_ind"), "single_same_study": one("sens_coding_ind_same_study"), "equal_to_v112_on_shared_loci": [eq, len(m)]}
        meta[u]["crispri"] = {"single_registered": one("call_crispri"), "single_blood_traits": one("sens_crispri_blood"),
                              "blood_traits": sorted({str(nm.get(e)) for e, x in zip(L.efo, s2) if x})}
        if eq != 1.0:
            raise RuntimeError(f"{u}: same-study calls differ from v112 ({eq})")
        if write:
            tmp = OUT / f"loci_{u}.parquet.tmp"; L.to_parquet(tmp, index=False); os.replace(tmp, OUT / f"loci_{u}.parquet")
    if write:
        for k in P:
            P[k][1].sort_values(["diseaseId", "geneId"]).to_parquet(OUT / f"{k}_pairs_corrected.parquet", index=False)
        json.dump(meta, open(OUT / "freeze_meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
