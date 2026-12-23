"""v158_03 — separate recomputation of v158_01 / v158_02. Imports nothing from v158, v152, v138 or v136 code.
Own steps: wrong single GTEx calls rebuilt from coloc.parquet (GTEx bulk eQTL, h4 >= 0.8, cis, candidate genes; own set filters) and compared with error_map.tsv (signal, encoding gene, called gene); lead variants and pQTL credible-set
variants from loci / var tables; GWAS credible sets scanned again (pandas explode of the 'locus' lists, file by file); L2G top gene (highest score, ties to the gene id); named examples by the stage rules (Open Targets 26.12 evidence,
score >= 0.5, ClinGen classes Refuted / Disputed / No Known Disease Relationship / Limited dropped, shared non-generic therapeutic area). Compares every count of analysis.json (primary, secondary, named examples) exactly.
Writes results/v158_error_map/verify.json; exit 1 if not verified.
Run: RUN_LOG_DIR=logs/v158 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v158_03_verify .venv/bin/python code/4_consequences/v158_error_map/v158_03_verify.py
"""
import glob
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

R = Path(__file__).resolve().parents[3]; O = R / "results/v158_error_map"; A1 = R / "results/v136_real_errors"; A2 = R / "results/v138_replication"; NEWBIO = Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis"))); OTX = NEWBIO / "data/external/ot_25_12_l2g_prediction"; EV = R / "Data/ot_26_12_evidence"
GEN = {"EFO_0001444", "EFO_0000651", "GO_0008150", "OTAR_0000018", "EFO_0002571", "MONDO_0005583"}; SETN = ("first protein set (UKB-PPP, Sun 2018)", "replication (ARIC, MESA, EPIC)")


def wrong(which):
    folder = A1 if which == 0 else A2; K = pd.read_parquet(folder / "cand.parquet"); L = pd.read_parquet(folder / "loci.parquet"); c = pd.read_parquet(folder / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4"])
    c = c[(c.kind == "eqtl") & (c.project == "GTEx") & c.cis & (c.h4 >= 0.8)].merge(K[["studyLocusId", "gene"]].rename(columns={"gene": "geneId"}), on=["studyLocusId", "geneId"]); n = c.groupby("studyLocusId").geneId.agg(lambda x: sorted(set(x))); n = n[n.str.len() == 1].str[0]
    L = L[~L.seen] if which == 0 else L[L.study.isin(["ARIC_EA", "ARIC_AA", "MESA_ALL", "EPIC"])]; X = L[L.studyLocusId.isin(n.index)].copy(); X["call"] = X.studyLocusId.map(n)
    if which == 1:
        bad = set()
        for f in (A2 / "cand.parquet", A1 / "cand.parquet"):
            q = pd.read_parquet(f, columns=["studyLocusId", "gene", "pip_alter", "truth"]); e = q[q.truth].set_index("studyLocusId"); ok = set(e.index[e.pip_alter <= .01]); x = q[~q.truth & (q.pip_alter >= .5) & q.studyLocusId.isin(ok)]; bad |= set(zip(x.studyLocusId.map(e.gene), x.gene))
        t = pd.read_csv(glob.glob(str(R / "Data/pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); many = set(t.groupby("OlinkID").ensembl_gene_id.nunique().loc[lambda s: s > 1].index)
        st = ds.dataset(sorted(glob.glob(str(OTX / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "projectId", "traitFromSource"], filter=pc.field("projectId") == "UKB_PPP_EUR").to_pandas()
        many |= {re.search(r"(OID\d+)", a).group(1) for a, b in zip(st.studyId, st.traitFromSource) if "_" in str(b).split(":")[0]}; X = X[[(a, b) not in bad for a, b in zip(X.gene, X.call)] & ~X.assay.isin(many | set(t.pheno[t.OlinkID.isin(many)]))]
        v = pd.read_parquet(folder / "var.parquet").rename(columns={"set": "studyLocusId"}); top = v.sort_values("pip", ascending=False).drop_duplicates("studyLocusId").set_index("studyLocusId").variantId; X["leadv"] = X.lead.fillna(X.studyLocusId.map(top))
    else:
        v = pd.read_parquet(folder / "var.parquet"); X["leadv"] = X.variantId
    X = X[X.call != X.gene]; X["setn"] = SETN[which]; return X[["setn", "studyLocusId", "gene", "call", "leadv"]].reset_index(drop=True), v[v.studyLocusId.isin(set(X.studyLocusId))][["studyLocusId", "variantId"]].assign(setn=SETN[which])


def main():
    W, Vv = zip(*(wrong(w) for w in (0, 1))); W = pd.concat(W, ignore_index=True); Vv = pd.concat(Vv, ignore_index=True); M = pd.read_csv(O / "error_map.tsv", sep="\t"); res = {}
    a = set(zip(W.setn, W.studyLocusId, W.gene, W.call, W.leadv)); b = set(zip(M.set, M.studyLocusId, M["encoding gene"], M["called gene"], M["lead variant"])); res["error map rows equal (signal, encoding, called, lead)"] = bool(a == b); res["rows (own, stored)"] = [len(W), len(M)]
    lead = W.rename(columns={"leadv": "variantId"})[["setn", "studyLocusId", "variantId"]].assign(lead=True); allv = pd.concat([Vv.assign(lead=False), lead]).groupby(["setn", "studyLocusId", "variantId"], as_index=False).lead.any(); want = set(allv.variantId); hits = []
    for f in sorted(glob.glob(str(OTX / "credible_set_25.12/*.parquet"))):
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "studyId", "locus"], filter=pc.field("studyType") == "gwas").to_pandas()
        if len(t):
            e = t.explode("locus").dropna(subset=["locus"]); e["v"] = [d["variantId"] for d in e.locus]; e = e[e.v.isin(want)]; hits.append(e[["studyLocusId", "studyId", "v"]])
    H = pd.concat(hits).drop_duplicates().rename(columns={"studyLocusId": "gs", "studyId": "gst", "v": "variantId"}).merge(allv, on="variantId"); P = H.groupby(["gs", "setn", "studyLocusId"], as_index=False).agg(gst=("gst", "first"), via_lead=("lead", "any"))
    ids = set(P.gs); l2 = pd.concat([ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "geneId", "score"]).to_pandas().pipe(lambda d: d[d.studyLocusId.isin(ids)]) for f in sorted(glob.glob(str(OTX / "*.parquet")))])
    top = l2.sort_values(["studyLocusId", "score", "geneId"], ascending=[True, False, True]).drop_duplicates("studyLocusId").set_index("studyLocusId").geneId; P = P.merge(W.rename(columns={"gene": "enc"}), on=["setn", "studyLocusId"]); P["top"] = P.gs.map(top)
    S = json.load(open(O / "analysis.json")); ok = res["error map rows equal (signal, encoding, called, lead)"]
    for nm, k in (("PRIMARY: GWAS credible sets containing an error-map lead variant", P.via_lead), ("GWAS credible sets containing any variant of an error-map pQTL credible set", pd.Series(True, index=P.index))):
        g = P[k]; own = {"GWAS credible sets": g.gs.nunique(), "GWAS studies": g.gst.nunique(), "error-map signals hit": g[["setn", "studyLocusId"]].drop_duplicates().shape[0], "(GWAS set, error-map signal) pairs": len(g), "pairs where the L2G top gene is the wrongly called gene": int((g.top == g.call).sum()), "pairs where the L2G top gene is the encoding gene": int((g.top == g.enc).sum())}
        cmpd = {x: [int(y), S[nm][x]] for x, y in own.items()}; m = all(v[0] == v[1] for v in cmpd.values()); ok &= m; res[nm] = {"counts (own, stored)": cmpd, "match": bool(m)}
    dz = pd.read_parquet(glob.glob(str(EV / "disease/*.parquet"))[0], columns=["id", "therapeuticAreas"]); ta = {i: set(x) - GEN for i, x in zip(dz.id, dz.therapeuticAreas)}; st = pd.read_parquet(R / "Data/ot_25_12_study/study.parquet", columns=["studyId", "diseaseIds"]).set_index("studyId").diseaseIds
    ev = []
    for s in ("evidence_gene_burden", "evidence_clingen", "evidence_gene2phenotype", "evidence_orphanet", "evidence_genomics_england", "evidence_uniprot_variants"):
        for f in glob.glob(str(EV / s / "*.parquet")):
            cols = ["targetId", "diseaseId", "score", "datasourceId"] + (["confidence"] if "confidence" in pd.read_parquet(f).columns else []); x = pd.read_parquet(f, columns=cols); x = x[x.targetId.isin(set(W.gene)) & (x.score.fillna(0) >= .5)]
            if "confidence" in x:
                x = x[~((x.datasourceId == "clingen") & x.confidence.isin(["Refuted", "Disputed", "No Known Disease Relationship", "Limited"]))]
            ev.append(x[["targetId", "diseaseId"]])
    ev = pd.concat(ev); garea = {g: set().union(*[ta.get(d, set()) for d in grp.diseaseId]) for g, grp in ev.groupby("targetId")} if len(ev) else {}
    loci = set(); rows = 0; per = {g: [ta.get(d, set()) for d in grp.diseaseId] for g, grp in ev.groupby("targetId")}
    for r in P[P.via_lead].itertuples():
        d = list(st.get(r.gst, [])) if st.get(r.gst) is not None else []; ga = set().union(*[ta.get(x, set()) for x in d]) if d else set()
        if ga and r.enc in garea and garea[r.enc] & ga:
            loci.add((r.setn, r.studyLocusId, ";".join(d))); rows += sum(bool(a & ga) for a in per[r.enc])
    own = {"distinct (error-map signal, GWAS trait) loci meeting the rules": len(loci), "evidence rows": rows}; cmpd = {x: [y, S["named examples"][x]] for x, y in own.items()}; m = all(v[0] == v[1] for v in cmpd.values()); ok &= m; res["named examples"] = {"counts (own, stored)": cmpd, "match": bool(m)}
    res["verified"] = bool(ok); json.dump(res, open(O / "verify.json", "w"), indent=1); print(json.dumps(res, indent=1)); print("VERIFIED" if ok else "NOT VERIFIED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
