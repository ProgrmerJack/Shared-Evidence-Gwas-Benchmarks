"""v142_00 — Amendment 50: published gene claims at metabolite loci whose gene is known (v129 strict metabolite labels). Matches every association of four papers to the truth loci and records the claim and its stated basis.
THIS STEP NEVER READS THE TRUTH GENE: the truth table is loaded without its gene column. Writes results/v142_published_claims/{claims.parquet,counts.json}. Run with python -P.
Match rule (fixed before counting): same paper (PubMed id of the GWAS Catalog study behind the truth locus), same metabolite (normalised name; for Schlosser also the same matrix, plasma or urine), and the paper's lead variant lies in the truth credible set (hg38; Schlosser b37 via liftover of the credible set).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v142_published_claims/ (F66); amendments named in its code: Amendment 50.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v124_crispr_labels, v125_qtl_new_labels, v126_headline, v129_true_value.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/5_published_claims/v142_published_claims/v142_00_claims.py  (logged runtime 16 s, logs/v142/v142_00d.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/33_v142/v142_00_claims.py
End of reproduction notes.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v142_published_claims"; D = R / "Data"; sys.path[:0] = [str(R / "code/2_evidence_sharing/v126_headline"), str(R / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(R / "code/1_core/v100_v104_corrected_pipeline")]
PAPERS = {"36635386": "Chen 2023", "37277652": "Schlosser 2023", "39528826": "Wang 2024", "38448586": "Karjalainen 2024"}
norm = lambda s: re.sub(r"[^a-z0-9]", "", re.sub(r"^(cerebrospinal fluid|urine|plasma)\s+|\s+levels?( in chronic kidney disease)?$|\*", "", str(s).strip().lower()))  # noqa: E731


def truth():
    P = pd.read_parquet(R / "results/v129_true_value/panel.parquet", columns=["id", "studyId", "trait", "gene", "type", "susie", "trait_chance", "trait_labels", "traitFromSource", "trait_name", "pubmedId", "chromosome", "pos"])
    P = P[(P.type == "metabolite") & P.susie.astype(bool) & (P.trait_chance / P.trait_labels <= .25)]; P = P[P.groupby(["id", "trait"]).gene.transform("nunique") == 1]
    P = P.drop(columns=["gene"]).drop_duplicates(["id", "traitFromSource"]).reset_index(drop=True)  # the truth gene is NOT kept here
    P["matrix"] = np.where(P.traitFromSource.str.lower().str.startswith("urine"), "urine", "plasma"); P["met"] = P.traitFromSource.map(norm); return P


def variants(P):
    from pyliftover import LiftOver
    from v126_00_universe import variants as V
    v = V(set(P.id)).to_pandas(); lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); v["c"] = v.variantId.str.split("_").str[0]; v["p38"] = v.variantId.str.split("_").str[1].astype(int)
    v["p19"] = [(lambda r: int(r[0][1]) if r else -1)(lo.convert_coordinate(f"chr{c}", p)) for c, p in zip(v.c, v.p38)]; return v


def sheet(f, s, head):
    ws = openpyxl.load_workbook(f, read_only=True)[s]; R_ = list(ws.iter_rows(values_only=True)); c, seen = [], {}
    for x in R_[head]:
        x = str(x); seen[x] = seen.get(x, 0) + 1; c.append(x if seen[x] == 1 else f"{x}.{seen[x]}")
    return pd.DataFrame(R_[head + 1:], columns=c)


def claims():
    out = []
    c = sheet(D / "chen2023_metab_supp/MOESM4.xlsx", "ST5", 2); c = c[c.SNP.notna() & c.CHR.notna() & c.Metabolite.notna()]
    for r in c.itertuples(index=False):
        ch, p = str(r.CHR), int(r._6); gl = lambda x: sorted({g.strip() for g in re.split(r"[;,/ ]+", str(x)) if g.strip() and g.strip() not in ("-", "None", "nan", "NA")})  # noqa: E731
        out.append({"paper": "36635386", "met": norm(r.Metabolite), "matrix": "plasma", "chrom": ch, "pos": int(p), "build": 38, "lead": r.SNP, "named": gl(r._28), "basis": "effector gene: biological relevance AND eQTL/sQTL colocalisation", "qtl_list": gl(r._26), "bio_list": gl(r._27), "nearest": gl(r._25), "raw": f"effector={r._28}; expression relevant (colocalized)={r._26}; biological={r._27}; closest={r._25}"})
    s = sheet(D / "schlosser2023_supp/MOESM6.xlsx", "ST11", 2); s = s[s["Index SNP"].notna()]
    for r in s.itertuples(index=False):
        a, sc = str(r[1]), str(r[7]); code = dict(re.findall(r"([^;()]+)\(([^)]*)\)", sc)); k = code.get(a, "")
        out.append({"paper": "37277652", "met": norm(r[6]), "matrix": str(r[0]).lower(), "chrom": str(r[4]), "pos": int(r[5]), "build": 19, "lead": r[3], "named": [a], "basis": f"score letters of the named gene: {k or 'none'}", "code": k, "qtl_list": sorted(g for g, x in code.items() if "E" in x), "bio_list": [], "nearest": [], "raw": f"alias={a}; scores={sc}"})
    w = sheet(D / "wang2024_csf_supp/MOESM4.xlsx", "ST5", 1); w = w[w.Metabolite.notna()]
    for r in w.to_dict("records"):
        out.append({"paper": "39528826", "met": norm(r["Metabolite"]), "matrix": "plasma", "chrom": str(r["chr"]), "pos": int(r["pos_GRCh38"]), "build": 38, "lead": r["signal_lead_rsID"], "named": [str(r["effector_gene"])], "basis": f"rationale: {r['rationale']}", "qtl_list": [], "bio_list": [], "nearest": [str(r["nearest_proteinCoding_gene"])], "raw": f"rationale={r['rationale']}; eQTL_sum={r['eQTL_sum']}; IMPACT={r['IMPACT']}; metabolism={r['metabolism']}"})
    k = sheet(D / "karjalainen2024_supp/MOESM6.xlsx", "TableS4_276_associated_regions", 1); k = k[k.Region_ID.notna()]
    for r in k.to_dict("records"):
        ch, p = str(r["Lead variant (chr:pos:alleles)"]).split(":")[:2]
        out.append({"paper": "38448586", "met": norm(r["Lead metabolite"]), "matrix": "plasma", "chrom": ch, "pos": int(p), "build": 38, "lead": r["Rsid"], "named": [str(r["Candidate gene"])], "basis": f"basis: {r['Assigned to candidate gene based on']}", "qtl_list": [], "bio_list": [], "nearest": [str(r["Nearest gene"])], "raw": "", "any_met": True})
    return pd.DataFrame(out)


def main():
    T = truth(); V = variants(T); C = claims(); C["any_met"] = C["any_met"].eq(True) if "any_met" in C else False; rows = []
    sets = {(i, b): set(zip(g.c, g[f"p{b}"])) for b in (19, 38) for i, g in V.groupby("studyLocusId")}
    for t in T.itertuples(index=False):
        q = C[(C.paper == t.pubmedId) & ((C.met == t.met) | C.any_met) & ((C.matrix == t.matrix) | (C.paper != "37277652"))]
        for c in q.itertuples(index=False):
            if (str(c.chrom).removesuffix(".0"), int(c.pos)) in sets[(t.id, c.build)]:
                rows.append({"truth_id": t.id, "studyId": t.studyId, "trait": t.traitFromSource, **c._asdict()})
    M = pd.DataFrame(rows); M.to_parquet(O / "claims.parquet", index=False)
    n = {"truth loci (v129 strict metabolite, credible sets x trait)": len(T), "of them from the four papers": int(T.pubmedId.isin(PAPERS).sum()), "by paper": {PAPERS.get(p, p): int(x) for p, x in T.pubmedId.value_counts().items()},
         "associations read per paper": C.paper.map(PAPERS).value_counts().to_dict(), "matched claims": len(M), "matched truth loci": int(M.truth_id.nunique()) if len(M) else 0, "matched per paper": M.paper.map(PAPERS).value_counts().to_dict() if len(M) else {}}
    if len(M):
        n["claims naming a gene, per paper"] = M[M.named.str.len() > 0].paper.map(PAPERS).value_counts().to_dict(); n["Chen: associations with a QTL-only list (expression relevant genes)"] = int((M[M.paper == "36635386"].qtl_list.str.len() > 0).sum())
        s = M[M.paper == "37277652"]; n["Schlosser: named gene carries E (eQTL colocalisation)"] = int(s.code.fillna("").str.contains("E").sum()); n["Schlosser: named gene carries m (missense)"] = int(s.code.fillna("").str.contains("m").sum()); n["Schlosser: named gene carries neither"] = int((~s.code.fillna("").str.contains("E|m")).sum())
        n["Wang: rationale"] = M[M.paper == "39528826"].basis.value_counts().to_dict(); n["Karjalainen: basis"] = M[M.paper == "38448586"].basis.value_counts().to_dict()
    json.dump(n, open(O / "counts.json", "w"), indent=1); print(json.dumps(n, indent=1))


if __name__ == "__main__":
    main()
