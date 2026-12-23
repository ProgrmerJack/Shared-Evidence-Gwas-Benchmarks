"""v129_00 — Amendment 36: candidate labels that use no QTL statistics, at GWAS loci of Open Targets 25.12. Counts only: no score and no pick is read.
Loci: GWAS credible sets of 25.12 with P <= 5e-8 (97% of the fine-mapped sets of 26.12 are the same study and lead; the Bayes factors of 26.12 do not order significance, so p-values are used), trait ids of 26.12,
clumped within a trait at +-500 kb by p-value, separately for fine-mapped sets (SuSiE) and for all sets (SuSiE first, then GWAS top hits, PICS).
Candidates: protein-coding genes with TSS within 500 kb of the lead (GENCODE v38, as v121). A locus counts for a label type when the type names exactly one candidate.
Types and rules (a gene-trait map each; no distance, QTL, GWAS or predicted variant effect of the locus is used):
  burden      exome/genome gene-based tests, OT 26.12 gene_burden, same trait id, p <= 6.7e-7, synonymous masks dropped by exact value; plus two exome-metabolome studies (PMIDs 39747595, 35568032)
  metabolite  enzyme or transporter of the measured metabolite: Rhea/UniProt (rule of v121_00) or Human-GEM; at most CAP genes per metabolite
  mendelian   gene of a monogenic disease matched to the trait: same disease id in Orphanet, ClinGen, G2P or Genomics England; HPO phenotype with the same name as the trait; fixed map HPO -> measurement (HMAP); HPO
              biochemical phenotypes for metabolites; at most CAP genes per trait
  crispri     frozen panels: K562 (v112) and seven further cell systems (v124), credible sets carried to 26.12 by study and lead variant
Dropped in every type: rows where the trait is the amount or activity of the labelled gene's own product (they would be cis-pQTL labels): OWN list, or the gene's symbol or name inside the trait name.
Writes results/v129_true_value/{labels.parquet,label_counts.json}. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v129_true_value/ (F45); amendments named in its code: Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v121_where_which.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/hpo_2026/genes_to_phenotype.txt, Data/hpo_2026/hp.obo, Data/human_gem/Human-GEM.txt, Data/metabolite_exome_supp, Data/ot_25_12 and 9 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v129_true_value/v129_00_labels.py  (logged runtime 45 s, logs/v129/v129_00.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/24_v129/v129_00_labels.py
End of reproduction notes.
"""
import collections
import glob
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v129_true_value"; EV = REPO / "Data/ot_26_12_evidence"; D26 = REPO / "Data/ot_26_12"
sys.path[:0] = [str(REPO / "code" / d) for d in ("3_label_value/v121_where_which", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v112_independent_labels")]
import v121_00_metabolite_labels as ML  # noqa: E402
import v121_01_build as B  # noqa: E402

CAP, PBURDEN, W = 50, np.log10(6.7e-7), 500_000
NGENE = 19_878  # protein-coding genes of GENCODE v38 on chromosomes 1-22 and X (genes_pc)
SYN = {"syn", "synonymous", *(f"{a}_D.{m}" for a in ("ADD", "ADD-SKAT", "ADD-SKATO") for m in ("0.0001", "0.001", "0.01", "singleton")), *(f"META.D.{m}" for m in ("0.0001", "0.001", "0.01", "singleton", "SINGLETON"))}  # every synonymous mask, by exact value
UMBRELLA = {"EFO_0004725", "EFO_0004529", "OBA_VT0005416", "EFO_0004346", "OBA_2050078", "EFO_0022223", "EFO_0004302", "EFO_0005105", "HP_0000924", "MONDO_0004995", "MONDO_0005066", "MONDO_0005267", "EFO_0001444", "EFO_0000408", "MONDO_0000001"}
# trait-name pattern -> genes that encode the measured protein
OWN = {r"sex hormone.binding": "SHBG", r"cystatin.c\b": "CST3", r"c-reactive": "CRP", r"igf-1|insulin-like growth factor": "IGF1", r"apolipoprotein a.?1|apolipoprotein a-i\b": "APOA1", r"apolipoprotein b": "APOB", r"albumin": "ALB",
       r"alkaline phosphatase": "ALPL ALPI ALPP ALPG", r"alanine (aminotransferase|transaminase)": "GPT GPT2", r"aspartate (aminotransferase|transaminase)": "GOT1 GOT2", r"gamma.glutamyl": "GGT1 GGT2P GGT5 GGT6 GGT7", r"lipoprotein ?\(?a\)?( |$)|lp\(a\)": "LPA",
       r"prostate.specific": "KLK3", r"ferritin": "FTL FTH1", r"transferrin|iron": "TF", r"fibrinogen": "FGA FGB FGG", r"hemoglobin|hba1c|glycated": "HBA1 HBA2 HBB HBD HBG1 HBG2", r"\binsulin\b": "INS", r"adiponectin": "ADIPOQ", r"\bleptin\b": "LEP",
       r"natriuretic|\bbnp\b": "NPPB NPPA", r"troponin": "TNNT2 TNNI3", r"thyroid.stimulating|thyrotropin|\btsh\b": "TSHB CGA", r"parathyroid": "PTH", r"amylase": "AMY1A AMY1B AMY1C AMY2A AMY2B", r"lipase": "PNLIP", r"cholinesterase": "BCHE", r"immunoglobulin e|\bige\b": "IGHE",
       r"complement c3": "C3", r"complement c4": "C4A C4B", r"haptoglobin": "HP", r"globulin|total (blood )?protein|serum protein": "ALB", r"creatine kinase": "CKM CKB", r"lactate dehydrogenase": "LDHA LDHB", r"uromodulin": "UMOD", r"follicle.stimulating": "FSHB CGA", r"luteinizing": "LHB CGA", r"prolactin": "PRL", r"erythropoietin": "EPO"}
# HPO term names -> measured trait names in the OT disease index (fixed before any pick was read)
HMAP = {"low density lipoprotein cholesterol measurement|total cholesterol measurement|non-high density lipoprotein cholesterol measurement": ["Elevated circulating LDL-C concentration", "Decreased circulating LDL-C concentration", "Hypercholesterolemia", "Hypocholesterolemia", "Hypobetalipoproteinemia"],
        "high density lipoprotein cholesterol measurement": ["Elevated circulating HDL-C concentration", "Decreased circulating HDL-C concentration"],
        "triglyceride measurement|blood VLDL cholesterol amount": ["Hypertriglyceridemia", "Hypotriglyceridemia"],
        "urate measurement|uric acid measurement": ["Hyperuricemia", "Hypouricemia"], "bilirubin measurement": ["Unconjugated hyperbilirubinemia", "Conjugated hyperbilirubinemia", "Hyperbilirubinemia"],
        "calcium measurement": ["Hypercalcemia", "Hypocalcemia"], "phosphate measurement": ["Hypophosphatemia", "Hyperphosphatemia"], "potassium measurement": ["Hypokalemia", "Hyperkalemia"], "sodium measurement": ["Hyponatremia", "Hypernatremia"], "magnesium measurement": ["Hypomagnesemia", "Hypermagnesemia"],
        "alkaline phosphatase measurement": ["Elevated circulating alkaline phosphatase concentration", "Low alkaline phosphatase"], "glucose measurement|HbA1c measurement|blood glucose amount": ["Hyperglycemia", "Hypoglycemia", "Fasting hypoglycemia", "Maturity-onset diabetes of the young"],
        "platelet count|platelet crit": ["Thrombocytopenia", "Thrombocytosis"], "platelet volume": ["Increased mean platelet volume", "Decreased mean platelet volume", "Giant platelets"],
        "neutrophil count": ["Neutropenia", "Neutrophilia"], "eosinophil count": ["Eosinophilia"], "lymphocyte count": ["Lymphopenia", "Lymphocytosis"], "monocyte count": ["Monocytosis", "Monocytopenia"],
        "erythrocyte volume|mean corpuscular hemoglobin": ["Increased mean corpuscular volume", "Decreased mean corpuscular volume", "Microcytic anemia", "Macrocytic anemia", "Hypochromic microcytic anemia"], "mean corpuscular hemoglobin concentration": ["Increased mean corpuscular hemoglobin concentration", "Decreased mean corpuscular hemoglobin concentration", "Spherocytosis", "Stomatocytosis"],
        "reticulocyte count|reticulocyte amount": ["Reticulocytosis", "Reticulocytopenia"], "Red cell distribution width": ["Anisocytosis", "Increased RBC distribution width"], "erythrocyte count|hemoglobin measurement|hematocrit": ["Polycythemia", "Increased hemoglobin", "Increased hematocrit", "Increased red blood cell count"],
        "heel bone mineral density|bone tissue density|bone density|heel bone density|spine bone mineral density|hip bone mineral density|femoral neck bone mineral density": ["Increased bone mineral density", "Osteoporosis", "Osteopetrosis"],
        "QT interval": ["Prolonged QT interval", "Prolonged QTc interval", "Shortened QT interval"], "PR interval": ["Prolonged PR interval", "First degree atrioventricular block", "Shortened PR interval"], "heart rate": ["Bradycardia", "Sinus bradycardia"],
        "systolic blood pressure|diastolic blood pressure|mean arterial pressure|pulse pressure measurement": ["Pseudohypoaldosteronism", "Hypotension"], "intraocular pressure measurement": ["Ocular hypertension", "Primary congenital glaucoma"],
        "central corneal thickness|corneal hysteresis|corneal resistance factor": ["Decreased corneal thickness", "Increased corneal thickness", "Keratoconus"], "refractive error measurement": ["High myopia", "High hypermetropia"],
        "glomerular filtration rate|serum creatinine amount|blood urea nitrogen amount|serum urea amount": ["Focal segmental glomerulosclerosis", "Nephronophthisis"], "age at menarche": ["Precocious puberty", "Hypogonadotropic hypogonadism"],
        "hair color|strand of hair color|skin pigmentation": ["Red hair", "Albinism", "Generalized hypopigmentation", "Ocular albinism"], "amount of vitamin D": ["Decreased circulating vitamin D concentration", "Abnormal circulating vitamin D concentration"],
        "body mass index|body weight|body fat mass|body fat percentage": ["Childhood-onset truncal obesity", "Class III obesity"], "amount of Thyroid stimulating hormone": ["Elevated circulating thyroid-stimulating hormone concentration", "Decreased thyroid-stimulating hormone level"],
        "C-reactive protein measurement": ["Elevated circulating C-reactive protein concentration"], "testosterone measurement": ["Decreased serum testosterone concentration", "Increased serum testosterone level"]}


def tab(p, cols=None, flt=None):
    return ds.dataset(sorted(glob.glob(str(p) + "/*.parquet"))).to_table(columns=cols, filter=flt).to_pandas()


def symbols():
    t = tab(D26 / "target"); s = {}; old = {}; pc_ = set(B.genes_pc().gene); t = t.assign(o=~t.id.isin(pc_)).sort_values(["o", "id"])
    for r in t.itertuples(index=False):
        s.setdefault(r.approvedSymbol, r.id)
        for c in ("symbolSynonyms", "obsoleteSymbols", "synonyms"):
            for x in (getattr(r, c, None) if getattr(r, c, None) is not None else []):
                old.setdefault(x["label"] if isinstance(x, dict) else x, set()).add(r.id)
    for k, v in old.items():
        if k not in s and len(v) == 1:
            s[k] = next(iter(v))
    nm = t.set_index("id")[["approvedSymbol", "approvedName"]]; return s, nm


def met_name(t):
    """Metabolite named by a GWAS trait: rule of v121_00 with the asterisk removed first and 'Metabolite levels (NAME)' read."""
    t = re.sub(r"\*+", "", str(t)); m = re.match(r"(?i)^(?:plasma |serum |urine |csf )?metabolite levels? \((.+)\)\s*$", t)
    return ML.trait_name(m.group(1) if m else t)


def met_maps():
    """name -> genes, for Rhea (as v121_00) and Human-GEM (reaction names joined to ChEBI synonyms)."""
    names, ph, chem = ML.metabolite_genes(); norm = lambda i: ph.get(i, i)  # noqa: E731
    gem = collections.defaultdict(set)
    for ln in open(REPO / "Data/human_gem/Human-GEM.txt", encoding="utf-8"):
        f = ln.rstrip("\n").split("\t")
        if len(f) < 3 or not f[2].strip():
            continue
        gs = set(re.findall(r"ENSG\d{11}", f[2]))
        for side in re.split(r"\s*<?=>\s*", f[1]):
            for x in side.split(" + "):
                m = re.match(r"^(?:[\d.eE-]+ )?(.+?)\[[a-z]\]$", x.strip())
                if m:
                    gem[ML.norm(m.group(1))] |= gs
    gid = collections.defaultdict(set)
    for n, gs in gem.items():
        for i in names.get(n, ()):
            gid[norm(i)] |= gs

    def ids(n):
        return {norm(i) for i in names.get(n, set()) | names.get("l-" + n, set())}

    def genes(n):
        k = ids(n); rhea = set().union(*[chem.get(i, set()) for i in k], *[chem.get(i, set()) for i in names.get(n, set()) | names.get("l-" + n, set())]) if k else set()
        g = set(gem.get(n, set())).union(*[gid.get(i, set()) for i in k]); return rhea, g
    return ids, genes


def hpo():
    sy, _ = SY; t = pd.read_csv(REPO / "Data/hpo_2026/genes_to_phenotype.txt", sep="\t", dtype=str, keep_default_na=False); miss = set(t.gene_symbol) - set(sy); t["g"] = t.gene_symbol.map(sy); t = t.dropna(subset=["g"]); by = t.groupby("hpo_name").g.agg(set).to_dict()
    syn, cur = collections.defaultdict(set), None
    for ln in open(REPO / "Data/hpo_2026/hp.obo", encoding="utf-8"):
        if ln.startswith("name: "):
            cur = ln[6:].strip(); syn[cur.lower()].add(cur)
        elif ln.startswith("synonym: ") and " EXACT" in ln and cur:
            syn[re.match(r'synonym: "(.*?)"', ln).group(1).lower()].add(cur)
    return by, syn, sorted(miss)


def exome_metabolites():
    sy, _ = SY; z = REPO / "Data/metabolite_exome_supp"; rd = lambda p, f: pd.ExcelFile(io.BytesIO(zipfile.ZipFile(z / p / "supp.zip").read(f)))  # noqa: E731
    a = rd("PMC11735408", "41588_2024_1965_MOESM4_ESM.xlsx").parse("ST5", header=2); a = a[a.Gene.notna()]; x = rd("PMC9247822", "mmc6.xlsx"); b = x.parse("Gene-based_results"); w = x.parse("Window-based_results"); w["Gene_name"] = w.Window_name.str.replace(r"\.w\d+$", "", regex=True)
    p = [(g, m) for d, g0 in ((a, "Gene"), (b, "Gene_name"), (w, "Gene_name")) for g, m in zip(d[g0], d["Biochemical"])]; out = collections.defaultdict(set); miss = set()
    for g, m in p:
        (out[ML.norm(re.sub(r"\*+", "", str(m)))].add(sy[g]) if g in sy else miss.add(g))
    return out, sorted(miss)


def main():
    global SY
    SY = symbols(); sy, nm = SY; dz = tab(EV / "disease", ["id", "name", "exactSynonyms"]); dn = dz.set_index("id").name.to_dict()
    st = tab(D26 / "study", ["studyId", "diseaseIds", "traitFromSource", "pubmedId", "nSamples"], pc.field("studyType") == "gwas").drop_duplicates("studyId"); c = B.pds(B.OT / "credible_set_25.12", ["studyLocusId", "studyId", "chromosome", "position", "confidence", "pValueMantissa", "pValueExponent"], (pc.field("studyType") == "gwas") & (pc.field("pValueExponent") <= -8)); c["lp"] = np.log10(c.pValueMantissa.astype(float).clip(lower=1e-300)) + c.pValueExponent; c = c[c.lp <= np.log10(5e-8)].rename(columns={"studyLocusId": "id", "position": "pos"}); c["chromosome"] = c.chromosome.astype(str); c["pos"] = c.pos.astype(int); c["susie"] = c.confidence.str.startswith("SuSiE"); c = c[c.chromosome.isin([str(i) for i in range(1, 23)] + ["X"])].merge(st, on="studyId")
    # --- gene-trait maps
    b = tab(EV / "evidence_gene_burden", ["targetId", "diseaseId", "statisticalMethod", "statisticalMethodOverview", "pValueMantissa", "pValueExponent"]); b["syn"] = b.statisticalMethod.isin(SYN); left = sorted(set(b[~b.syn & b.statisticalMethodOverview.fillna("").str.contains("synonymous")].statisticalMethod)); dropped = sorted(set(b[b.syn].statisticalMethod)); b = b[~b.syn & (np.log10(b.pValueMantissa.astype(float)) + b.pValueExponent <= PBURDEN)]; burden = b.groupby("diseaseId").targetId.agg(set).to_dict()
    mend = collections.defaultdict(set); src = {}
    for d, ok in (("evidence_orphanet", {"Assessed"}), ("evidence_clingen", {"Definitive", "Strong"}), ("evidence_gene2phenotype", {"definitive", "strong"}), ("evidence_genomics_england", {"green"})):
        t = tab(EV / d, ["targetId", "diseaseId", "confidence"]); t = t[t.confidence.isin(ok)]; src[d] = len(t)
        for g, e in zip(t.targetId, t.diseaseId):
            mend[e].add(g)
    hp, syn, hmiss = hpo(); n2id = collections.defaultdict(set)
    for r in dz.itertuples(index=False):
        for x in [r.name, *(r.exactSynonyms if r.exactSynonyms is not None else [])]:
            n2id[str(x).lower()].add(r.id)
    hid = collections.defaultdict(set)
    for n, terms in syn.items():
        for i in n2id.get(n, ()):
            for t in terms:
                hid[i] |= hp.get(t, set())
    mapped, absent = {}, []
    for names_, terms in HMAP.items():
        terms = sorted(set().union(*[{t} if t in hp else syn.get(t.lower(), set()) or {t} for t in terms])); g = set().union(*[hp.get(t, set()) for t in terms]); absent += [t for t in terms if t not in hp]
        for n in names_.split("|"):
            for i in [k for k, v in dn.items() if v == n]:
                mapped[i] = (mapped.get(i, set()) | g)
    M = {i: mend.get(i, set()) | hid.get(i, set()) | mapped.get(i, set()) for i in set(mend) | set(hid) | set(mapped)}; M = {i: g for i, g in M.items() if 0 < len(g)}
    ids, genes = met_maps(); exo, emiss = exome_metabolites(); exo_id = collections.defaultdict(set)
    for n, g in exo.items():
        for i in ids(n):
            exo_id[i] |= g
    hm = collections.defaultdict(set)   # inborn errors: HPO biochemical phenotype names -> metabolite
    for t, g in hp.items():
        m = re.match(r"(?i)^(?:elevated|increased|decreased|reduced|abnormal|low|high) (?:circulating |plasma |serum |urinary |urine |csf |cerebrospinal fluid |blood )*(.+?) (?:concentration|level|levels|excretion)$", t) or re.match(r"(?i)^(?:hyper|hypo)(.+?)(?:emia|uria)$", t)
        if m:
            x = ML.norm(m.group(1))
            for y in {x, x + "e", re.sub(r"in$", "ine", x), x + "ine"}:
                for i in ids(y):
                    hm[i] |= g
    c["met"] = c.traitFromSource.map({t: met_name(t) for t in c.traitFromSource.dropna().unique()}); mets = {}
    for n in c.met.dropna().unique():
        rh, gm = genes(n); k = ids(n); mets[n] = {"rhea": rh, "gem": gm, "exome": set(exo.get(n, set())).union(*[exo_id[i] for i in k if i in exo_id]), "iem": set().union(*[hm[i] for i in k if i in hm]) if k else set()}
    # --- loci per trait
    def clump(x, key):  # noqa: E306
        x = x.sort_values(["susie", "lp", "id"], ascending=[False, True, True]).drop_duplicates(["id", key]); keep = []
        for _, u in x.groupby([key, "chromosome"], sort=False):
            p = u.pos.to_numpy(); taken = np.zeros(0, np.int64)
            for i, q in zip(u.index, p):
                if not len(taken) or np.abs(taken - q).min() > W:
                    taken = np.append(taken, q); keep.append(i)
        return x.loc[keep]
    e = c.explode("diseaseIds").rename(columns={"diseaseIds": "trait"}).dropna(subset=["trait"]).reset_index(drop=True); e = e[~e.trait.isin(UMBRELLA) & e.trait.isin(set(burden) | set(M))]; q = c.dropna(subset=["met"]).copy(); q["trait"] = "MET:" + q.met; q = q[[any(mets[m].values()) for m in q.met]].reset_index(drop=True)
    L = pd.concat([e, q], ignore_index=True); L = clump(L, "trait").reset_index(drop=True)
    by = {k: g.sort_values("tss").reset_index(drop=True) for k, g in B.genes_pc().groupby("chrom")}; geo = [B.geometry(by, a, int(p)) for a, p in zip(L.chromosome, L.pos)]; L["cand"] = [g["cand"] if g else [] for g in geo]; L["pick_body"] = [g["pick_body"] if g else [] for g in geo]; L = L[L.cand.str.len() > 0].reset_index(drop=True)
    L["trait_name"] = [dn.get(t, t[4:] if t.startswith("MET:") else t) for t in L.trait]; own = [(re.compile(k), {sy[x] for x in v.split() if x in sy}) for k, v in OWN.items()]; low = {}
    for t in L.trait_name.unique():
        s = str(t).lower(); low[t] = set().union(*[g for r, g in own if r.search(s)])
    def is_own(t, g):  # noqa: E306
        if g in low[t]:
            return True
        s = " " + re.sub(r"[^a-z0-9]+", " ", str(t).lower()) + " "; a, n = nm.loc[g] if g in nm.index else ("", ""); n = re.sub(r"[^a-z0-9]+", " ", str(n).lower()).strip()
        return (len(str(a)) > 2 and f" {str(a).lower()} " in s) or (len(n) > 6 and f" {n} " in s)
    CS = [set(x) for x in L.cand]; ismet = L.trait.str.startswith("MET:").to_numpy(); S = {}
    S["burden"] = [(mets[m]["exome"] if k else burden.get(t, set())) for k, t, m in zip(ismet, L.trait, L.met)]
    for s_ in ("rhea", "gem"):
        S[s_] = [(mets[m][s_] if k and len(mets[m][s_]) <= CAP else set()) for k, m in zip(ismet, L.met)]
    S["metabolite"] = [(a | g if len(a | g) <= CAP else set()) for a, g in zip(S["rhea"], S["gem"])]
    S["mendelian"] = [((mets[m]["iem"] if len(mets[m]["iem"]) <= CAP else set()) if k else (M.get(t, set()) if len(M.get(t, set())) <= CAP else set())) for k, t, m in zip(ismet, L.trait, L.met)]
    cnt = {"credible_sets": int(len(c)), "loci_with_a_map": int(len(L)), "of_which_susie": int(L.susie.sum()), "synonymous_masks_dropped": dropped, "kept_masks_that_mention_synonymous": left, "mendelian_rows": src, "hpo_terms_absent": absent, "hpo_symbols_unmatched": len(hmiss), "exome_symbols_unmatched": emiss, "types": {}}; rows = []; rng = np.random.default_rng(5)
    for s_, G in S.items():
        call = [sorted(g & set(k)) for g, k in zip(G, L.cand)]; has = np.array([len(g) > 0 for g in G]); one = np.array([len(x) == 1 for x in call]); ow = np.array([o and is_own(t, x[0]) for o, t, x in zip(one, L.trait_name, call)]); ok = one & ~ow
        ii = np.nonzero(has)[0]; tr = L.trait.to_numpy(); pm = rng.permutation(ii); ch = [len(G[j] & set(L.cand[i])) == 1 for i, j in zip(ii, pm) if tr[i] != tr[j] and not (G[i] & G[j])]; an = [len(G[i]) * len(L.cand[i]) / 19500 for i in ii]
        # coincidental labels expected per trait: chance that a random gene set of the same size puts exactly one gene among the n candidates, summed over the trait's loci
        per = {}; sus = L.susie.to_numpy(); ph = np.array([len(g) * (len(k) / NGENE) * (1 - len(k) / NGENE) ** (len(g) - 1) if len(g) else 0.0 for g, k in zip(G, L.cand)])
        for t, idx in pd.Series(ii).groupby(tr[ii]).groups.items():
            jj = ii[np.asarray(idx)]
            for u in (True, False):
                q = jj[sus[jj] == u]; per[(t, u)] = (int(len(q)), int(ok[q].sum()), float(ph[q].sum()))
        r = L[ok].copy(); r["trait_loci"] = [per[(t, u)][0] for t, u in zip(r.trait, r.susie)]; r["trait_labels"] = [per[(t, u)][1] for t, u in zip(r.trait, r.susie)]; r["trait_chance"] = [per[(t, u)][2] for t, u in zip(r.trait, r.susie)]
        r["gene"] = [call[i][0] for i in np.nonzero(ok)[0]]; r["type"] = s_; rows.append(r); cnt["types"][s_] = {"loci_tested": int(has.sum()), "single_candidate": int(one.sum()), "own_product_dropped": int(ow.sum()), "rows": int(ok.sum()), "genes": int(r.gene.nunique()), "rows_susie": int(r.susie.sum()), "genes_susie": int(r.gene[r.susie].nunique()), "label_rate_susie": round(float((ok & L.susie.to_numpy()).sum() / max((has & L.susie.to_numpy()).sum(), 1)), 4), "traits": int(r.trait.nunique()), "label_rate": round(float(ok.sum() / max(has.sum(), 1)), 4), "chance_rate_other_trait": round(float(np.mean(ch)), 4) if ch else None, "chance_rate_random_genes": round(float(np.mean(an)), 4), "median_genes_per_trait": float(np.median([len(G[i]) for i in ii]))}
    R = pd.concat(rows, ignore_index=True)
    # agreement between types on the same trait and locus
    ag = {}; ty = list(S)
    for i, a in enumerate(ty):
        for d in ty[i + 1:]:
            m = R[R.type == a].merge(R[R.type == d], on=["id", "trait"]); ag[f"{a} vs {d}"] = {"loci": int(len(m)), "genes": int(m.gene_x.nunique()), "agree": round(float((m.gene_x == m.gene_y).mean()), 3) if len(m) else None, "agree_each_gene_once": round(float((m.gene_x == m.gene_y).groupby(m.gene_x).mean().mean()), 3) if len(m) else None}
    cnt["agreement"] = ag; R = R.drop(columns=["diseaseIds"], errors="ignore"); R.to_parquet(OUT / "labels.parquet", index=False); json.dump(cnt, open(OUT / "label_counts.json", "w"), indent=1); print(json.dumps(cnt, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
