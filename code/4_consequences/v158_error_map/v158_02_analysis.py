"""v158_02 — overlap of the error map with GWAS credible sets of Open Targets 25.12, the L2G top gene of those sets, and named examples (rules and go/no-go in v158_lib, fixed before this step).
Streams the 200 credible-set files (studyType gwas only; the 'locus' variants), then the 200 L2G prediction files (only the GWAS sets found). Writes results/v158_error_map/{gwas_overlap.tsv, examples.tsv, analysis.json}.
Run: RUN_LOG_DIR=logs/v158 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v158_02_analysis .venv/bin/python code/4_consequences/v158_error_map/v158_02_analysis.py
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v158_lib as M  # noqa: E402


def gwas_hits(var):
    """GWAS credible sets whose locus holds an error-map variant: gwas studyLocusId, studyId, variantId (the matched one), gwas lead."""
    want = pa.array(sorted(set(var.variantId))); out = []
    for f in sorted(glob.glob(str(M.OTX / "credible_set_25.12/*.parquet"))):
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "studyId", "variantId", "locus"], filter=pc.field("studyType") == "gwas")
        if not len(t):
            continue
        l = t["locus"].combine_chunks(); par = pc.list_parent_indices(l).to_numpy(); v = pc.struct_field(pc.list_flatten(l), "variantId"); k = pc.is_in(v, value_set=want).to_numpy(zero_copy_only=False)
        if k.any():
            i = par[k]; out.append(pd.DataFrame({"gwas_set": t["studyLocusId"].to_numpy()[i], "gwas_study": t["studyId"].to_numpy()[i], "gwas_lead": t["variantId"].to_numpy()[i], "variantId": v.to_numpy(zero_copy_only=False)[k]}))
    return pd.concat(out, ignore_index=True).drop_duplicates()


def l2g(sets):
    want = pa.array(sorted(sets)); o = [ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "geneId", "score"], filter=pc.field("studyLocusId").isin(want)).to_pandas() for f in sorted(glob.glob(str(M.OTX / "*.parquet")))]
    P = pd.concat(o, ignore_index=True); top = P.sort_values(["studyLocusId", "score", "geneId"], ascending=[True, False, True]).drop_duplicates("studyLocusId").set_index("studyLocusId"); return P.set_index(["studyLocusId", "geneId"]).score, top


def main():
    X = pd.read_csv(M.OUT / "error_map.tsv", sep="\t"); var = pd.read_parquet(M.OUT / "variants.parquet"); H = gwas_hits(var); H = H.merge(var, on="variantId"); print("hits", len(H), flush=True)
    st = pd.read_parquet(M.REPO / "Data/ot_25_12_study/study.parquet", columns=["studyId", "traitFromSource", "diseaseIds", "projectId", "pubmedId"]).set_index("studyId"); H["trait"] = H.gwas_study.map(st.traitFromSource); H["diseaseIds"] = H.gwas_study.map(st.diseaseIds).map(lambda v: list(v) if v is not None and not isinstance(v, float) else [])
    sc, top = l2g(set(H.gwas_set)); H = H.merge(X[["set", "studyLocusId", "encoding gene", "encoding symbol", "called gene", "called symbol", "lead variant"]], on=["set", "studyLocusId"]); H["L2G top gene"] = H.gwas_set.map(top.geneId); H["L2G top score"] = H.gwas_set.map(top.score)
    H["L2G score, called gene"] = [float(sc.get((s, g), np.nan)) for s, g in zip(H.gwas_set, H["called gene"])]; H["L2G score, encoding gene"] = [float(sc.get((s, g), np.nan)) for s, g in zip(H.gwas_set, H["encoding gene"])]
    G = H.groupby(["gwas_set", "set", "studyLocusId"], as_index=False).agg(gwas_study=("gwas_study", "first"), trait=("trait", "first"), diseaseIds=("diseaseIds", "first"), via_lead=("is_lead", "any"), matched_variants=("variantId", lambda v: ";".join(sorted(set(v)))), **{c: (c, "first") for c in ("encoding gene", "encoding symbol", "called gene", "called symbol", "L2G top gene", "L2G top score", "L2G score, called gene", "L2G score, encoding gene")})
    G["L2G top is the called (wrong) gene"] = G["L2G top gene"] == G["called gene"]; G["L2G top is the encoding gene"] = G["L2G top gene"] == G["encoding gene"]; res = {}
    for nm, k in (("PRIMARY: GWAS credible sets containing an error-map lead variant", G.via_lead), ("GWAS credible sets containing any variant of an error-map pQTL credible set", np.ones(len(G), bool))):
        g = G[k]; u = g.drop_duplicates("gwas_set"); has = g["L2G top gene"].notna()
        res[nm] = {"GWAS credible sets": int(g.gwas_set.nunique()), "GWAS studies": int(g.gwas_study.nunique()), "error-map signals hit": int(g[["set", "studyLocusId"]].drop_duplicates().shape[0]), "(GWAS set, error-map signal) pairs": len(g), "pairs with an L2G prediction": int(has.sum()),
                   "pairs where the L2G top gene is the wrongly called gene": int(g["L2G top is the called (wrong) gene"].sum()), "pairs where the L2G top gene is the encoding gene": int(g["L2G top is the encoding gene"].sum()), "GWAS sets where the L2G top gene is a wrongly called gene of a signal they contain": int(g[g["L2G top is the called (wrong) gene"]].gwas_set.nunique()), "GWAS sets where the L2G top gene is the encoding gene of a signal they contain": int(g[g["L2G top is the encoding gene"]].gwas_set.nunique()), "distinct GWAS sets with an L2G prediction": int(u["L2G top gene"].notna().sum())}
    # named examples
    D = M.disease_areas(); area = lambda ids: {a for i in ids for a in (D.therapeuticAreas.get(i, []) if i in D.index else [])} - M.GENERIC  # noqa: E731
    E = M.evidence(set(G["encoding gene"])); E["areas"] = E.diseaseId.map(lambda i: area([i])); Y = G[G.via_lead].copy(); Y["gwas_areas"] = Y.diseaseIds.map(area); ex = []
    for _, r in Y.iterrows():
        if not r.gwas_areas:
            continue
        e = E[(E.targetId == r["encoding gene"]) & E.areas.map(lambda a: bool(a & r.gwas_areas))]
        for _, q in e.iterrows():
            ex.append({"gwas_set": r.gwas_set, "gwas_study": r.gwas_study, "trait": r.trait, "gwas diseaseIds": ";".join(r.diseaseIds), "set": r.set, "studyLocusId": r.studyLocusId, "encoding gene": r["encoding gene"], "encoding symbol": r["encoding symbol"], "called gene": r["called gene"], "called symbol": r["called symbol"],
                       "L2G top gene": r["L2G top gene"], "L2G top score": r["L2G top score"], "shared areas": ";".join(sorted(q.areas & r.gwas_areas)), "evidence id": q.id, "datasourceId": q.datasourceId, "diseaseId": q.diseaseId, "disease name": D.name.get(q.diseaseId), "diseaseFromSource": q.diseaseFromSource, "score": q.score, "confidence": q.get("confidence")})
    Z = pd.DataFrame(ex)
    if len(Z):  # post hoc (added after the first run): strict match = evidence disease is a GWAS disease of the set or its ancestor or descendant in the disease ontology; L2G top gene named
        dd = pd.read_parquet(glob.glob(str(M.EV / "disease/*.parquet"))[0], columns=["id", "ancestors", "descendants"]).set_index("id"); fam = lambda ids: {x for i in ids if i in dd.index for x in [i, *dd.ancestors[i], *dd.descendants[i]]}  # noqa: E731
        Z["post hoc: strict ontology match"] = [q in fam(g.split(";")) for q, g in zip(Z.diseaseId, Z["gwas diseaseIds"])]; sym = M.symbols(); Z["L2G top symbol"] = Z["L2G top gene"].map(sym); Z["L2G top is the called gene"] = Z["L2G top gene"] == Z["called gene"]; Z["L2G top is the encoding gene"] = Z["L2G top gene"] == Z["encoding gene"]
    nloc = int(Z.assign(d=Z["gwas diseaseIds"]).drop_duplicates(["set", "studyLocusId", "d"]).shape[0]) if len(Z) else 0; res["named examples"] = {"distinct (error-map signal, GWAS trait) loci meeting the rules": nloc, "evidence rows": len(Z), "go (at least 3 loci)": bool(nloc >= 3), "encoding genes": int(Z["encoding gene"].nunique()) if len(Z) else 0}
    if len(Z):
        s = Z[Z["post hoc: strict ontology match"]]; res["named examples"]["post hoc: loci with a strict ontology match"] = int(s.drop_duplicates(["set", "studyLocusId", "gwas diseaseIds"]).shape[0]); res["named examples"]["post hoc: encoding genes with a strict ontology match"] = sorted(set(s["encoding symbol"]))
        res["named examples"]["loci where the L2G top gene is the wrongly called gene"] = int(Z[Z["L2G top is the called gene"]].drop_duplicates(["set", "studyLocusId", "gwas diseaseIds"]).shape[0]); res["named examples"]["loci where the L2G top gene is the encoding gene"] = int(Z[Z["L2G top is the encoding gene"]].drop_duplicates(["set", "studyLocusId", "gwas diseaseIds"]).shape[0])
    G["post hoc: GWAS trait in a non-generic therapeutic area"] = G.diseaseIds.map(lambda v: bool(area(v)))
    for nm, k in (("post hoc: disease GWAS (trait in a non-generic therapeutic area), lead variant", G.via_lead & G["post hoc: GWAS trait in a non-generic therapeutic area"]),):
        g = G[k]; res[nm] = {"GWAS credible sets": int(g.gwas_set.nunique()), "GWAS studies": int(g.gwas_study.nunique()), "error-map signals hit": int(g[["set", "studyLocusId"]].drop_duplicates().shape[0]), "(GWAS set, error-map signal) pairs": len(g), "pairs where the L2G top gene is the wrongly called gene": int(g["L2G top is the called (wrong) gene"].sum()), "pairs where the L2G top gene is the encoding gene": int(g["L2G top is the encoding gene"].sum()), "GWAS sets where the L2G top gene is a wrongly called gene of a signal they contain": int(g[g["L2G top is the called (wrong) gene"]].gwas_set.nunique())}
    G.assign(diseaseIds=G.diseaseIds.map(";".join)).to_csv(M.OUT / "gwas_overlap.tsv", sep="\t", index=False); (Z if len(Z) and nloc >= 3 else pd.DataFrame(columns=["no named examples: fewer than 3 loci met the rules"])).to_csv(M.OUT / "examples.tsv", sep="\t", index=False)
    json.dump(res, open(M.OUT / "analysis.json", "w"), indent=1); print(json.dumps(res, indent=1)); print("finished")


if __name__ == "__main__":
    main()
