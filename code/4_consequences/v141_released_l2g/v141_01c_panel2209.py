"""v141_01c — Amendment 49, known-truth loci in OTG 22.09 (the release Minikel used). Same label rules as v141_01 (protein: trait names exactly one
protein-coding gene, study in a protein/proteomic paper; metabolite: Rhea/ChEBI rule of v121_00), applied to OTG 22.09 studies and L2G loci.
Candidates = genes with an L2G row at the lead. Released top = highest y_proba_full_model (share = score / sum at the lead); QTL-free top = highest
y_proba_logo_molecularQTL. In 22.09 the molecular-QTL group mixes pQTL with eQTL and sQTL, so at protein loci a QTL-dependent pick can share evidence
with the label: metabolite loci are the clean 22.09 measurement; protein loci are given separately. training_gs/training_fold are kept as flags.
Writes results/v141_released_l2g/panel_2209.parquet. No pick is compared with a label here.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v141_released_l2g/ (F69); amendments named in its code: Amendment 49, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): v112, v121_where_which.
  Raw inputs named in this file or its imports: Data/ot_25_12/target, Data/ot_25_12_study/study.parquet, Data/otg_22_09/l2g, Data/otg_22_09/lut/study-index, Data/rhea_metabolite_labels.
  Run: .venv/bin/python code/4_consequences/v141_released_l2g/v141_01c_panel2209.py  (logged runtime 5 s, logs/v141/v141_01c_panel2209.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v141/v141_01c_panel2209.py
End of reproduction notes.
"""
import glob
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v141_released_l2g"; sys.path[:0] = [str(REPO / "code/3_label_value/v121_where_which")]
import v121_00_metabolite_labels as ML  # noqa: E402

nz = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()  # noqa: E731
nm = lambda t: nz(re.sub(r"\b(protein )?levels?\b.*$", "", re.sub(r"\(X[\d._]+\)", "", t)))  # noqa: E731


def main():
    st = ds.dataset(sorted(glob.glob(str(REPO / "Data/otg_22_09/lut/study-index/*"))), format="parquet").to_table(columns=["study_id", "pub_title", "trait_reported"]).to_pandas().dropna(subset=["trait_reported"])
    m = {}
    for r in ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/target/*.parquet"))), format="parquet").to_table(columns=["id", "approvedName", "approvedSymbol", "biotype", "nameSynonyms"]).to_pandas().itertuples(index=False):
        if r.biotype == "protein_coding":
            for x in [r.approvedName, r.approvedSymbol] + [d["label"] for d in (r.nameSynonyms if r.nameSynonyms is not None else [])]:
                m.setdefault(nz(x), set()).add(r.id)
    pr = st[st.pub_title.fillna("").str.contains(r"protein|proteom", case=False)].copy(); pr["g"] = pr.trait_reported.map(lambda t: m.get(nm(t), set())); pr = pr[pr.g.str.len() == 1]
    lab = {s: ("protein", next(iter(g))) for s, g in zip(pr.study_id, pr.g)}
    names, ph, chem = ML.metabolite_genes(); me = st[~st.study_id.isin(lab)].copy(); me["metabolite"] = me.trait_reported.map({t: ML.trait_name(t) for t in me.trait_reported.unique()}); me = me.dropna(subset=["metabolite"])
    for n in me.metabolite.unique():
        ids = names.get(n, set()) | names.get("l-" + n, set()); s = set().union(*[chem.get(ph.get(i, i), set()) | chem.get(i, set()) for i in ids]) if ids else set()
        if 0 < len(s) <= ML.CAP:
            for sid in me.study_id[me.metabolite == n]:
                lab[sid] = ("metabolite", s)
    T = []
    for f in sorted(glob.glob(str(REPO / "Data/otg_22_09/l2g/*.parquet"))):
        t = pd.read_parquet(f, columns=["study_id", "chrom", "pos", "ref", "alt", "gene_id", "training_gs", "y_proba_full_model", "y_proba_logo_molecularQTL"]); T.append(t[t.study_id.isin(lab)])
    T = pd.concat(T, ignore_index=True); T["chrom"] = T.chrom.astype(str); k5 = ["study_id", "chrom", "pos", "ref", "alt"]; T["share"] = T.y_proba_full_model / T.groupby(k5).y_proba_full_model.transform("sum")
    top = T.sort_values(k5 + ["y_proba_full_model", "gene_id"], ascending=[True] * 5 + [False, True]).drop_duplicates(k5).set_index(k5); noq = T.sort_values(k5 + ["y_proba_logo_molecularQTL", "gene_id"], ascending=[True] * 5 + [False, True]).drop_duplicates(k5).set_index(k5)
    cand = T.groupby(k5).gene_id.apply(set); rec = []
    for k, c in cand.items():
        kind, g = lab[k[0]]
        if kind == "protein":
            if g in c:
                rec.append((*k, "protein", g))
        else:
            h = sorted(g & c)
            if len(h) == 1:
                rec.append((*k, "metabolite", h[0]))
    P = pd.DataFrame(rec, columns=k5 + ["sub", "gene"]).set_index(k5); P["gene_rel"] = top.gene_id; P["share_rel"] = top.share; P["score_rel"] = top.y_proba_full_model; P["gene_noQ"] = noq.gene_id
    P["training_gs"] = top.training_gs; P = P.reset_index(); P["credibleSetId"] = P[k5].astype(str).agg("_".join, axis=1); P["panel"] = "A2209"; P.to_parquet(OUT / "panel_2209.parquet", index=False)
    print(P.groupby("sub").agg(loci=("gene", "size"), genes=("gene", "nunique"), share_ge_05=("share_rel", lambda v: int((v >= .5).sum()))).to_string())
    print("QTL-dependent at share >= 0.5:", P[P.share_rel >= .5].groupby("sub").apply(lambda x: int((x.gene_noQ != x.gene_rel).sum())).to_dict())


if __name__ == "__main__":
    main()
