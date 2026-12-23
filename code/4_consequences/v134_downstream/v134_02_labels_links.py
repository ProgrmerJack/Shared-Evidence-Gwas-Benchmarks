"""v134_02 — Amendment 41: disease-gene labels, the validated loci, and cS2G links. No pick of a method is read.
 approved   a gene whose protein is the target of an approved drug (ChEMBL phase 4, single proteins; v101_01 chembl_pairs) for the trait of the locus or its direct parent or any descendant in the OT disease index; one candidate named
 mendelian  the frozen v129 labels (monogenic disease genes matched to the trait)
 Both: traits whose coincidental share is at most 25% by the upper (closed-form) estimate, as v129; rows where the trait measures the gene's own product dropped (v129 rule).
 validated  Gazal 2022 Supplementary Table 12: 25 SNP-gene pairs at 17 loci, curated by those authors from functional experiments. For each locus the fine-mapped v112 credible set that holds a listed SNP with the highest probability; a trait of the listed kind is preferred (TRAIT).
 links      the seven cS2G strategies (published per-variant files) at OTG lead variants and at the variants of the credible sets above.
Writes results/v134_downstream/{disease_labels.parquet,validated.parquet,links_lead.parquet,links_sets.parquet,labels.json}. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v134_downstream/ (F53); amendments named in its code: Amendment 41, Amendment 39.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v116_rs_confirm, v121_where_which, v122_second_method, v129_true_value.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/gazal2022_supp/MOESM4.xlsx, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/hpo_2026/genes_to_phenotype.txt, Data/hpo_2026/hp.obo, Data/human_gem/Human-GEM.txt, Data/metabolite_exome_supp and 10 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v134_downstream/v134_02_labels_links.py  (logged runtime 114 s, logs/v134/v134_02.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v134/v134_02_labels_links.py
End of reproduction notes.
"""
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v134_downstream"; sys.path[:0] = [str(REPO / "code" / d) for d in ("3_label_value/v129_true_value", "2_evidence_sharing/v122_second_method", "3_label_value/v121_where_which", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v112_independent_labels")]
import v129_00_labels as LB  # noqa: E402
from v101_01_coverage import load_sources, trait_relation  # noqa: E402
from v102_01_build import CS2G, cs2g_idpos  # noqa: E402
from v112_01_build import read_sets  # noqa: E402
from v122_lib import K as STRAT, W as PUBW, score_rows  # noqa: E402

TAU, NG = 0.25, 19_878
TRAIT = {"SORT1": "low density lipoprotein|ldl|myocardial|coronary", "NOS1AP": "qt interval", "BCL11A": "fetal hemoglobin|hemoglobin|erythrocyte|corpuscular|reticulocyte", "SCN5A": "qrs|pr interval|electrocardio|atrial fibrillation", "SNCA": "parkinson", "MAP3K1": "breast", "EDN1": "coronary|migraine|hypertens|myocardial|blood pressure", "BVES": "qt interval|qrs",
         "RFX6": "prostate", "MYB": "fetal hemoglobin|hemoglobin|erythrocyte|corpuscular|platelet|reticulocyte", "TMEM106B": "dementia|alzheimer|neurodegen", "BLK": "lupus", "PAG1": "allerg|asthma|eosinophil", "CAMK1D": "diabetes|glucose|hba1c", "IL2RA": "inflammatory bowel|crohn|colitis", "IRX3/IRX5": "body mass|obes|body weight|fat", "RBM38": "erythrocyte|red blood|hemoglobin|hematocrit|corpuscular"}


def table12():
    d = pd.read_excel(REPO / "Data/gazal2022_supp/MOESM4.xlsx", sheet_name="S12", header=1); g = None; rows = []
    for r in d.itertuples(index=False):
        if isinstance(r[3], str):
            g = r[3].replace(" + ", "/").replace("IRX5/IRX3", "IRX3/IRX5")
        if isinstance(r[2], str) and r[2].startswith("rs"):
            c, p = r[1].replace(",", "").split(":"); rows.append((g, r[2], c, int(p)))
    return pd.DataFrame(rows, columns=["gene", "snp", "chrom", "hg19"])


def main():
    OUT.mkdir(exist_ok=True); LB.SY = LB.symbols(); sy, nm = LB.SY; dn = LB.tab(LB.EV / "disease", ["id", "name"]).set_index("id").name.to_dict(); import v112_03_analysis  # noqa: F401
    K = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "studyId", "efo", "chromosome", "position", "candidates", "nearest_body", "variantId"]); K["chromosome"] = K.chromosome.astype(str); _, _, ch, meta = load_sources(trait_relation()); G = {e: ch(e) for e in K.efo.unique()}; call = [sorted(G[e] & set(c)) for e, c in zip(K.efo, K.candidates)]; n = K.candidates.str.len().to_numpy(); k = np.array([len(G[e]) for e in K.efo]); K["x"] = k * (n / NG) * (1 - n / NG) ** np.maximum(k - 1, 0); K["one"] = [len(c) == 1 for c in call]; t = K.groupby("efo").agg(x=("x", "sum"), o=("one", "sum")); share = (t.x / t.o.where(t.o > 0)).to_dict()
    A = K[K.one].copy(); A["gene"] = [c[0] for c in call if len(c) == 1]; A["share"] = A.efo.map(share); own = [(re.compile(p), {sy[x] for x in v.split() if x in sy}) for p, v in LB.OWN.items()]; A = A[~np.array([any(p.search(str(dn.get(e, e)).lower()) and g in gs for p, gs in own) for e, g in zip(A.efo, A.gene)])]; n0 = len(A); A = A[A.share <= TAU].assign(type="approved").rename(columns={"efo": "trait", "chromosome": "chrom"})
    P = pd.read_parquet(REPO / "results/v129_true_value/panel.parquet"); M = P[(P.type == "mendelian") & (P.trait_chance / P.trait_labels <= TAU)].rename(columns={"id": "studyLocusId", "chromosome": "chrom", "cand": "candidates", "pick_body": "nearest_body", "pos": "position"}).assign(share=lambda x: x.trait_chance / x.trait_labels); col = ["type", "studyLocusId", "trait", "chrom", "position", "gene", "share", "candidates", "nearest_body"]; D = pd.concat([A[col], M[col]], ignore_index=True); D["trait_name"] = [dn.get(x, x) for x in D.trait]; D["symbol"] = D.gene.map(nm.approvedSymbol); D.to_parquet(OUT / "disease_labels.parquet", index=False)
    from pyliftover import LiftOver
    up = LiftOver(str(Path.home() / ".pyliftover/hg19ToHg38.over.chain.gz")) if (Path.home() / ".pyliftover/hg19ToHg38.over.chain.gz").exists() else None; lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); T = table12()
    # SNPs of table 12 matched by hg19 position of the credible-set variants near the locus
    near = K[[any(c == a and abs(p - b) < 2_500_000 for a, b in zip(T.chrom, T.hg19)) for c, p in zip(K.chromosome, K.position)]]; V = read_sets(set(near.studyLocusId)); V["c"] = V.variantId.str.split("_").str[0]; V["p38"] = pd.to_numeric(V.variantId.str.split("_").str[1], errors="coerce"); V = V.dropna(); u = V[["c", "p38"]].drop_duplicates(); hg = {(c, p): (lambda q: int(q[0][1]) if q else -1)(lo.convert_coordinate(f"chr{c}", int(p))) for c, p in u.itertuples(index=False)}; V["hg19"] = [hg[x] for x in zip(V.c, V.p38)]; H = V.merge(T, left_on=["c", "hg19"], right_on=["chrom", "hg19"]).merge(near[["studyLocusId", "efo", "candidates", "nearest_body", "position"]], on="studyLocusId"); H["trait_name"] = [dn.get(e, e) for e in H.efo]; H["fits"] = [bool(re.search(TRAIT[g], str(x).lower())) for g, x in zip(H.gene, H.trait_name)]; H = H.sort_values(["fits", "pip", "studyLocusId"], ascending=[False, False, True]); B = H.drop_duplicates("gene").copy(); B["validated"] = [[sy[x] for x in g.split("/")] for g in B.gene]; B.drop(columns=["c", "p38"]).to_parquet(OUT / "validated.parquet", index=False)
    print("validated loci found", len(B), "of", T.gene.nunique(), "missing", sorted(set(T.gene) - set(B.gene))); print(B[["gene", "snp", "pip", "trait_name", "fits"]].to_string())
    # links
    L = pd.read_parquet(REPO / "results/v116_rs_confirm/loci.parquet", columns=["lead"]).drop_duplicates(); L = L.rename(columns={"lead": "variantId"}); L["studyLocusId"] = L.variantId; L["pip"] = 1.0; S = read_sets(set(D.studyLocusId) | set(B.studyLocusId)); X = pd.concat([L.assign(kind="lead"), S.assign(kind="set")], ignore_index=True); X["chrom"] = X.variantId.str.split("_").str[0]; pos = {}; need = {}
    for v in X.variantId.unique():
        c, p = v.split("_")[:2]; q = lo.convert_coordinate(f"chr{c}", int(p)) if p.isdigit() else None
        if q:
            pos[v] = int(q[0][1]); need.setdefault(c, set()).add(pos[v])
    X["pos"] = X.variantId.map(pos); X = X.dropna(subset=["pos"]); X["pos"] = X.pos.astype("int64"); ids = cs2g_idpos(need); sym = LB.B.genes_pc().drop_duplicates("symbol").set_index("symbol").gene.to_dict(); ix = {s: i for i, s in enumerate(STRAT)}; parts, worst = [], 0.0
    for c in [str(i) for i in range(1, 23)]:
        rows, pub, last, g, keep = [], [], None, -1, False; nd = need.get(c, set())
        with gzip.open(CS2G / f"cS2G.{c}.SGscore.gz", "rt") as fh:
            fh.readline()
            for line in fh:
                s, gene, sc, info = line.rstrip("\n").split("\t")
                if s != last:
                    g += 1; last = s; q = s.split(":")[1].split("_")[0] if ":" in s else None; p = (int(q) if q.isdigit() else -1) if q is not None else ids.get(s, -1); keep = p in nd
                if keep:
                    v = [0.0] * 7
                    for a in info.strip("|").split("|"):
                        kk, x = a.split("="); v[ix[kk]] = float(x)
                    rows.append((g, p, gene, *v)); pub.append(float(sc))
        R = pd.DataFrame(rows, columns=["snp", "pos", "symbol", *STRAT]); worst = max(worst, float(np.abs(score_rows(R[STRAT].to_numpy(), R.snp.to_numpy(), PUBW) - np.array(pub)).max())); m = X[X.chrom == c].merge(R, on="pos"); m["snp"] = c + ":" + m.snp.astype(str); parts.append(m); print("chromosome", c, len(m), flush=True)
    Z = pd.concat(parts, ignore_index=True); Z["gene"] = Z.symbol.map(sym); Z = Z.rename(columns={"variantId": "vid"}); [Z[Z.kind == a].drop(columns=["symbol", "kind", "chrom", "pos"]).astype({k: "float32" for k in STRAT}).to_parquet(OUT / f"links_{b}.parquet", index=False) for a, b in (("lead", "lead"), ("set", "sets"))]
    r = {"approved_rows_before_filter": n0, "labels": {t: {"rows": len(g), "genes": int(g.gene.nunique()), "traits": int(g.trait.nunique()), "coincidental_share_upper": round(float(g.share.mean()), 3)} for t, g in D.groupby("type")}, "validated_loci": len(B), "published_score_max_diff": worst, "lead_variants_with_links": int(Z[Z.kind == "lead"].studyLocusId.nunique())}; json.dump(r, open(OUT / "labels.json", "w"), indent=1); print(json.dumps(r, indent=1)); return 0 if worst < 0.00051 else 1


if __name__ == "__main__":
    sys.exit(main())
