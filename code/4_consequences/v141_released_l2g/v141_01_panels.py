"""v141_01 — Amendment 49, truth panels (labels only; no pick is read or compared here).
A (known truth): GWAS credible sets of protein or metabolite levels with released L2G predictions.
  protein:    studies in protein/proteomic papers whose trait names exactly one protein-coding gene (rule of v121_01.protein_rows); label = that gene,
              if it is a protein-coding candidate of the credible set (feature matrix). Applied to EVERY credible set of the release (SuSiE and PICS).
  metabolite: rule of v121_00 / v125 (Rhea, ChEBI): label = the only candidate whose protein handles the metabolite (at most 50 human genes per metabolite).
B (truth with error): the panel of Amendment 36 (v129: tau 0.25, PICS kept, conflicts removed; burden, mendelian, metabolite, CRISPRi), mapped from
  25.12 to 26.12 by study, lead variant and fine-mapping method (as v119).
Flags: credible set in the released training rows (in-sample score); labelled gene a positive of the released training rows.
Writes results/v141_released_l2g/panels_<release>.parquet and counts_panels.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v141_released_l2g/ (F69); amendments named in its code: Amendment 49, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): v112, v121_where_which, v129_true_value.
  Raw inputs named in this file or its imports: Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/target, Data/ot_25_12_study, Data/ot_25_12_study/study.parquet, Data/ot_26_12/credible_set, Data/ot_26_12/l2g_feature_matrix, Data/ot_26_12/l2g_prediction, Data/ot_26_12/study, Data/ot_26_12/target, Data/ot_l2g_model_25_12/train.parquet, Data/ot_l2g_model_26_12/test.parquet, Data/ot_l2g_model_26_12/train.parquet and 1 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v141_released_l2g/v141_01_panels.py  (logged runtime 57 s, logs/v141/v141_01_panels.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v141/v141_01_panels.py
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
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v141_released_l2g"; sys.path[:0] = [str(REPO / "code/3_label_value/v121_where_which")]
import v121_00_metabolite_labels as ML  # noqa: E402

NB = os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ot_25_12_l2g_prediction"
REL = {"2612": dict(key="credibleSetId", cs=REPO / "Data/ot_26_12/credible_set", cs_id="id", study=REPO / "Data/ot_26_12/study", fm=REPO / "Data/ot_26_12/l2g_feature_matrix", target=REPO / "Data/ot_26_12/target",
                    train=[REPO / "Data/ot_l2g_model_26_12/train.parquet", REPO / "Data/ot_l2g_model_26_12/test.parquet"]),
       "2512": dict(key="studyLocusId", cs=Path(NB) / "credible_set_25.12", cs_id="studyLocusId", study=REPO / "Data/ot_25_12_study", fm=REPO / "Data/ot_25_12/l2g_feature_matrix", target=REPO / "Data/ot_25_12/target",
                    train=[REPO / "Data/ot_l2g_model_25_12/train.parquet"])}
nz = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()  # noqa: E731
nm = lambda t: nz(re.sub(r"\b(protein )?levels?\b.*$", "", re.sub(r"\(X[\d._]+\)", "", t)))  # noqa: E731


def rd(path, cols, flt=None):
    return ds.dataset(sorted(glob.glob(str(path / "*.parquet"))), format="parquet").to_table(columns=cols, filter=flt).to_pandas()


def candidates(R, ids):
    out = [ds.dataset(f, format="parquet").to_table(columns=[R["key"], "geneId"], filter=pc.field(R["key"]).isin(sorted(ids)) & (pc.field("isProteinCoding") == 1)).to_pandas() for f in sorted(glob.glob(str(R["fm"] / "*.parquet")))]
    return pd.concat(out, ignore_index=True).groupby(R["key"]).geneId.apply(set).to_dict()


def panel_a(R, rel):
    st = rd(R["study"], ["studyId", "studyType", "traitFromSource", "publicationTitle"]); st = st[st.studyType == "gwas"].dropna(subset=["traitFromSource"])
    m = {}
    for r in rd(R["target"], ["id", "approvedName", "approvedSymbol", "biotype", "nameSynonyms"]).itertuples(index=False):
        if r.biotype == "protein_coding":
            for x in [r.approvedName, r.approvedSymbol] + [d["label"] for d in (r.nameSynonyms if r.nameSynonyms is not None else [])]:
                m.setdefault(nz(x), set()).add(r.id)
    pr = st[st.publicationTitle.fillna("").str.contains(r"protein|proteom", case=False)].copy(); pr["g"] = pr.traitFromSource.map(lambda t: m.get(nm(t), set())); pr = pr[pr.g.str.len() == 1]
    lab = {s: ("protein", next(iter(g)), t) for s, g, t in zip(pr.studyId, pr.g, pr.traitFromSource)}
    names, ph, chem = ML.metabolite_genes(); me = st[~st.studyId.isin(lab)].copy(); me["metabolite"] = me.traitFromSource.map({t: ML.trait_name(t) for t in me.traitFromSource.unique()}); me = me.dropna(subset=["metabolite"]); gs = {}
    for n in me.metabolite.unique():
        ids = names.get(n, set()) | names.get("l-" + n, set()); s = set().union(*[chem.get(ph.get(i, i), set()) | chem.get(i, set()) for i in ids]) if ids else set()
        if 0 < len(s) <= ML.CAP:
            gs[n] = s
    me = me[me.metabolite.isin(gs)]
    cs = rd(R["cs"], [R["cs_id"], "studyId"], pc.field("studyId").isin(sorted(set(lab) | set(me.studyId)))).rename(columns={R["cs_id"]: R["key"]})
    pred = set(rd(Path(NB) if rel == "2512" else REPO / "Data/ot_26_12/l2g_prediction", [R["key"]], pc.field(R["key"]).isin(sorted(cs[R["key"]]))).iloc[:, 0]); cs = cs[cs[R["key"]].isin(pred)]
    cand = candidates(R, set(cs[R["key"]])); rec = []; mm = dict(zip(me.studyId, me.metabolite))
    for k, s in zip(cs[R["key"]], cs.studyId):
        c = cand.get(k, set())
        if s in lab:
            if lab[s][1] in c:
                rec.append((k, s, "protein", lab[s][1], lab[s][2], len(c)))
        else:
            h = sorted(gs[mm[s]] & c)
            if len(h) == 1:
                rec.append((k, s, "metabolite", h[0], mm[s], len(c)))
    return pd.DataFrame(rec, columns=[R["key"], "studyId", "sub", "gene", "trait", "n_cand"]).assign(panel="A"), {"protein studies": len(lab), "metabolite studies": int(me.studyId.nunique()), "credible sets of these studies with released predictions": len(cs)}


def panel_b(R, rel):
    P = pd.read_parquet(REPO / "results/v129_true_value/panel.parquet"); ok = (P.type == "crispri") | (P.trait_chance / P.trait_labels <= .25); Q = P[ok].copy(); n = Q.groupby(["id", "trait"]).gene.transform("nunique"); Q = Q[n == 1].reset_index(drop=True)
    Q["chance"] = np.where(Q.type == "crispri", 0.0, Q.trait_chance / Q.trait_labels); info = {"v129 panel rows (registered 3,795)": len(Q)}
    if rel == "2512":
        Q = Q.rename(columns={"id": R["key"]}); return Q[[R["key"], "studyId", "type", "gene", "trait", "chance"]].rename(columns={"type": "sub"}).assign(panel="B"), info
    mk = lambda s: s.astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True)  # noqa: E731
    m = rd(Path(NB) / "credible_set_25.12", ["studyLocusId", "studyId", "variantId", "finemappingMethod"], pc.field("studyLocusId").isin(sorted(set(Q.id)))); m["mk"] = mk(m.finemappingMethod)
    k = rd(R["cs"], ["id", "studyId", "leadVariantId", "fineMappingMethod"], pc.field("studyId").isin(sorted(set(m.studyId)))).rename(columns={"leadVariantId": "variantId"}); k["mk"] = mk(k.fineMappingMethod); k = k[~k.duplicated(["studyId", "variantId", "mk"], keep=False)]
    M = m.merge(k[["studyId", "variantId", "mk", "id"]], on=["studyId", "variantId", "mk"], how="left"); mp = dict(zip(M.studyLocusId, M.id)); Q[R["key"]] = Q.id.map(mp)
    info.update({"credible sets mapped to 26.12": int(Q[R["key"]].notna().sum()), "rows": len(Q)}); Q = Q.dropna(subset=[R["key"]])
    return Q[[R["key"], "studyId", "type", "gene", "trait", "chance"]].rename(columns={"type": "sub"}).assign(panel="B"), info


def main():
    OUT.mkdir(exist_ok=True); counts = {}
    for rel, R in REL.items():
        A, ia = panel_a(R, rel); B, ib = panel_b(R, rel); X = pd.concat([A, B], ignore_index=True)
        tr = pd.concat([pd.read_parquet(f, columns=[c for c in pq.read_schema(f).names if c in (R["key"], "studyLocusId", "credibleSetId", "geneId", "goldStandardSet")]) for f in R["train"]], ignore_index=True)
        tk = "credibleSetId" if "credibleSetId" in tr.columns else "studyLocusId"; X["in_training"] = X[R["key"]].isin(set(tr[tk])); X["gene_training_positive"] = X.gene.isin(set(tr.geneId[tr.goldStandardSet == 1]))
        X.to_parquet(OUT / f"panels_{rel}.parquet", index=False)
        counts[rel] = {"A": ia, "B": ib, "rows": X.groupby(["panel", "sub"]).agg(rows=("gene", "size"), genes=("gene", "nunique"), in_training=("in_training", "sum"), gene_training_positive=("gene_training_positive", "sum")).reset_index().to_dict("records")}
    json.dump(counts, open(OUT / "counts_panels.json", "w"), indent=1, default=int); print(json.dumps(counts, indent=1, default=int))


if __name__ == "__main__":
    main()
