"""v166_01 — do wrong GTEx calls of the error map (F84) appear in labels that are in use, or as genes nominated in published papers? Descriptive; a list of cases, not a rate.
(1) Labels in use: positives of the L2G training tables released with Open Targets 25.12 (studyLocusId joined) and 26.12 (study and lead variant joined) at GWAS credible sets that hold a variant of
    an error-map protein signal (v158 gwas_overlap). Counted: the positive gene is the wrongly called gene, the encoding gene, or another gene; and whether the encoding gene is a labelled negative there.
(2) Papers: for the 14 wrongly called genes of F84's named examples, Europe PMC records whose title or abstract names the gene together with an eQTL, colocalisation, TWAS or Mendelian-randomisation
    term (35 records, query in QUERY, read 2026-12-19). Kept as candidates: papers that put the gene forward for a trait on such evidence. A candidate is a CASE only if the variant it reports at
    the locus is in r2 >= 0.8 with the lead variant of the protein signal (1000 Genomes EUR). Mentions of the encoding gene are counted in the stored open-access text.
(3) LD of the case variants with the protein leads.
'Case' means: a label or a published nomination follows a call that the protein signal contradicts. It does not show that the named gene has no role.
Writes results/v166_cases/{analysis.json,label_sets.tsv,papers.tsv}. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v166_cases/.
  Inputs: results/v158_error_map/{error_map,gwas_overlap}.tsv; Data/ot_25_12/l2g_gold_standard_input; Data/ot_26_12/l2g_training_set; credible sets of 25.12 (external root); 1000 Genomes EUR
  (data_cache/v149_mr_protocol/ld); Data/case_texts (open-access texts).
  Run: .venv/bin/python -P code/4_consequences/v166_cases/v166_01_cases.py (memory below 5 GB).
End of reproduction notes.
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
from pyliftover import LiftOver

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v166_cases"; LD = (REPO / "Data/ot_26_12").resolve().parents[1] / "data_cache/v149_mr_protocol/ld/1000G_EUR_Phase3_plink/1000G.EUR.QC."  # unpacked by v149, beside Data/
sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))
from v101_01_coverage import OT  # noqa: E402

TERMS = ("eQTL", "expression quantitative", "colocalization", "colocalisation", "transcriptome-wide association", "TWAS", "Mendelian randomization", "Mendelian randomisation")
QUERY = '(TITLE:"<gene>" OR ABSTRACT:"<gene>") AND (TITLE:(<terms>) OR ABSTRACT:(<terms>))'
# records read at title and abstract; those that put the wrongly called gene forward for a trait on eQTL-type evidence. variant = the one the paper reports at the locus (None: not given in what could be read)
PAPERS = [("ARL14EP", "FSHB", "41578317", "PMC12910984", "endometriosis and bipolar disorder", "SMR, MAGMA, fastBAT", "rs11031047"),
          ("ARL14EP", "FSHB", "36720993", None, "polycystic ovary syndrome", "TWAS", None),
          ("ARL14EP", "FSHB", "39299614", "PMC12009655", "fibrinogen and C-reactive protein", "colocalisation", "rs1228479"),
          ("PFKM", "COL2A1", "40079200", "PMC11904851", "osteoarthritis", "TWAS, colocalisation", None),
          ("UBXN4", "LCT", "39999931", None, "obesity and metabolic disorders", "cross-trait GWAS", None),
          ("UBXN4", "LCT", "41695715", "PMC12906265", "inflammatory bowel disease (names both genes)", "multi-omic", None),
          ("TMEM50B", "IFNGR2", "PPR853512", None, "Sjogren's syndrome (preprint)", "SMR, colocalisation", None)]
lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); BIM = {}


def geno(c, k):
    """Dosages of a variant (rs id, or GRCh38 position) in the European samples."""
    if c not in BIM:
        BIM[c] = (pd.read_csv(f"{LD}{c}.bim", sep="\t", header=None), sum(1 for _ in open(f"{LD}{c}.fam")))
    b, n = BIM[c]; p = None if isinstance(k, str) else lo.convert_coordinate(f"chr{c}", int(k))[0][1]; i = b.index[b[1] == k] if p is None else b.index[b[3] == p]
    if len(i) != 1:
        return None
    nb = (n + 3) // 4; f = open(f"{LD}{c}.bed", "rb"); f.seek(3 + int(i[0]) * nb); x = np.frombuffer(f.read(nb), np.uint8); g = np.stack([(x >> s) & 3 for s in (0, 2, 4, 6)], 1).ravel()[:n]; return np.select([g == 0, g == 2, g == 3], [2.0, 1.0, 0.0], np.nan)


def r2(c, a, b):
    x, y = geno(c, a), geno(c, b)
    if x is None or y is None:
        return None
    k = ~np.isnan(x) & ~np.isnan(y); return round(float(np.corrcoef(x[k], y[k])[0, 1] ** 2), 3)


G = pd.read_csv(REPO / "results/v158_error_map/gwas_overlap.tsv", sep="\t", low_memory=False); M = pd.read_csv(REPO / "results/v158_error_map/error_map.tsv", sep="\t"); lead = {p: g["lead variant"].dropna().unique().tolist() for p, g in M.groupby(["called symbol", "encoding symbol"])}
a = pd.concat([pd.DataFrame(json.loads(x) for x in open(f)) for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_gold_standard_input/*.json")))])[["studyLocusId", "studyId", "variantId", "geneId", "goldStandardSet"]].rename(columns={"studyLocusId": "gwas_set"})
t = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_26_12/l2g_training_set/*.parquet")))).to_table().to_pandas(); c = ds.dataset(sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet")))).to_table(columns=["studyLocusId", "studyId", "variantId"], filter=pc.field("studyLocusId").isin(pa.array(sorted(G.gwas_set.unique())))).to_pandas()
b = c.merge(t[["studyId", "variantId", "geneId", "goldStandardSet"]].drop_duplicates(), on=["studyId", "variantId"]).rename(columns={"studyLocusId": "gwas_set"}); R, rows = {"labels": {}, "r2": {}}, []
for nm, T in (("25.12", a), ("26.12", b)):
    p = T[T.goldStandardSet == "positive"].drop_duplicates(["gwas_set", "geneId"]); neg = set(zip(T.gwas_set[T.goldStandardSet == "negative"], T.geneId[T.goldStandardSet == "negative"])); H = G.merge(p[["gwas_set", "geneId", "variantId"]], on="gwas_set"); w, e = H[H.geneId == H["called gene"]].copy(), H[H.geneId == H["encoding gene"]]
    w["encoding gene is a labelled negative"] = [(s, g) in neg for s, g in zip(w.gwas_set, w["encoding gene"])]; w["release"] = nm; rows.append(w)
    R["labels"][nm] = {"GWAS credible sets with a positive label and an error-map variant": int(H.gwas_set.nunique()), "positive is the wrongly called gene": int(w.gwas_set.nunique()), "positive is the encoding gene": int(e.gwas_set.nunique()),
                       "wrongly called genes labelled positive": {k: {"sets": int(v.gwas_set.nunique()), "encoding gene labelled negative": int(v.gwas_set[v["encoding gene is a labelled negative"]].nunique())} for k, v in w.groupby(w["called symbol"] + " / " + w["encoding symbol"])}}
    D, A = "ENSG00000116641", "ENSG00000132855"; q = t.rename(columns={"credibleSetId": "gwas_set"}) if nm == "26.12" else T; q = q[q.geneId.isin([D, A])].pivot_table(index=["gwas_set", "studyId", "variantId"], columns="geneId", values="goldStandardSet", aggfunc="first").reset_index()
    z = q[(q[D] == "positive") & (q[A] == "negative")]; R["labels"][nm]["DOCK7 positive and ANGPTL3 negative, whole table"] = len(z); R["labels"][nm]["ANGPTL3 positive and DOCK7 negative, whole table"] = int(((q[A] == "positive") & (q[D] == "negative")).sum())
    R["r2"][f"ANGPTL3 protein lead with the lead variants of the DOCK7-positive sets, {nm}"] = {v: r2(1, int(lead[("DOCK7", "ANGPTL3")][0].split("_")[1]), int(v.split("_")[1])) for v in sorted(z.variantId.unique())}
W = pd.concat(rows)[["release", "gwas_set", "gwas_study", "trait", "via_lead", "called symbol", "encoding symbol", "variantId", "encoding gene is a labelled negative", "L2G top is the called (wrong) gene"]].drop_duplicates(["release", "gwas_set", "called symbol"]).sort_values(["release", "called symbol", "gwas_set"]); W.to_csv(OUT / "label_sets.tsv", sep="\t", index=False)
out = []
for cg, eg, pm, pmc, trait, ev, v in PAPERS:
    L = lead[(cg, eg)]; ch = int(L[0].split("_")[0]); rr = [r2(ch, int(x.split("_")[1]), v) for x in L] if v else []; rr = [x for x in rr if x is not None]; f = REPO / f"Data/case_texts/{pmc}.xml"; body = re.sub(r"<[^>]+>", " ", re.sub(r"<ref-list.*?</ref-list>", " ", f.read_text(errors="replace"), flags=re.S)) if pmc and f.exists() else None
    out.append({"called gene": cg, "encoding gene": eg, "pmid": pm, "trait": trait, "evidence": ev, "variant": v, "max r2 with a protein lead": max(rr) if rr else None, "mentions of the called gene": len(re.findall(cg, body)) if body else None, "mentions of the encoding gene": len(re.findall(eg, body)) if body else None,
                "verdict": "case" if rr and max(rr) >= 0.8 else "another signal" if rr else "not assessable: variant not given in the text read"})
P = pd.DataFrame(out); P.to_csv(OUT / "papers.tsv", sep="\t", index=False); R["papers"] = {"records read": 35, "genes searched": 14, "candidates": len(P), "cases": int((P.verdict == "case").sum()), "query": QUERY, "terms": TERMS, "rows": out}
json.dump(R, open(OUT / "analysis.json", "w"), indent=1, default=str); print(json.dumps(R, indent=1, default=str))
