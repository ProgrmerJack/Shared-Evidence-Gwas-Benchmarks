"""v140_00 — CALDERA: the authors' own per-locus table (S1 Table, 93 UK Biobank traits, 22,244 fine-mapped loci with their four features) and labels that do not rest on a coding variant of the locus. Counts only: no model is fitted, no score is compared with a label.
Gate: the released coefficients must give the published scores. Labels: exactly one gene of the locus is named by the trait's gene set (rules and sets of v129_00: burden, metabolite enzymes, monogenic disease; own-product genes dropped), or by a CRISPRi element that holds a variant of an Open Targets
credible set of the same trait whose lead lies inside the CALDERA credible-set span. Coincidental share per trait: closed form of v129 over the trait's loci.
Writes results/v140_coding_sharing/{caldera_loci,caldera_train,caldera_labels}.parquet and caldera_counts.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v140_coding_sharing/ (F64); amendments named in its code: Amendment 48, Amendment 39, Amendment 35.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v121_where_which, v129_true_value.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/caldera2026_supp/pgen.1012079.s007.xlsx, Data/caldera_repo, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/hpo_2026/genes_to_phenotype.txt, Data/hpo_2026/hp.obo, Data/human_gem/Human-GEM.txt and 11 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v140_coding_sharing/v140_00_caldera_labels.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/33_v140/v140_00_caldera_labels.py
End of reproduction notes.
"""
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v140_coding_sharing"; CR = REPO / "Data/caldera_repo"
sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "code/3_label_value/v129_true_value")]
from rds import Rds  # noqa: E402

# CALDERA trait -> trait names of the Open Targets disease index (exact, lower case), and names of a measured metabolite
NAMES = {"AFib": "atrial fibrillation", "AG": "albumin:globulin ratio measurement", "ALP": "alkaline phosphatase measurement", "ALT": "alanine aminotransferase measurement|serum alanine aminotransferase amount", "AST": "aspartate aminotransferase measurement|serum aspartate aminotransferase amount", "Age_at_Menarche": "age at menarche", "Age_at_Menopause": "age at menopause", "Alb": "serum albumin amount|albumin measurement|blood albumin amount",
         "Alzheimer_LTFH": "alzheimer disease", "ApoA": "apolipoprotein a 1 measurement", "ApoB": "apolipoprotein b measurement", "Asthma": "asthma", "BFP": "body fat percentage", "BMI": "body mass index", "BW": "body weight", "Balding_Type4": "balding measurement|androgenetic alopecia", "Baso": "basophil count", "BrC": "breast cancer|breast carcinoma", "CAD": "coronary artery disease|coronary artery disorder", "CRC": "colorectal cancer|colorectal carcinoma",
         "CRP": "c-reactive protein measurement", "Ca": "calcium measurement", "Cholelithiasis": "cholelithiasis|gallstones", "DBP": "diastolic blood pressure", "DVT": "deep vein thrombosis|venous thromboembolism", "Eosino": "eosinophil count", "FEV1FVC": "fev/fvc ratio|fev/fec ratio", "Fibroblastic_Disorders": "fibroblastic neoplasm|dupuytren contracture", "GGT": "serum gamma-glutamyl transferase measurement", "Glaucoma_Combined": "glaucoma", "Glucose": "glucose measurement|blood glucose amount",
         "HDLC": "high density lipoprotein cholesterol measurement", "Hb": "hemoglobin measurement", "HbA1c": "hba1c measurement", "Height": "body height", "Ht": "hematocrit", "Hypothyroidism": "hypothyroidism", "IBD": "inflammatory bowel disease", "IGF1": "insulin like growth factor measurement|igf-1 measurement|insulin-like growth factor 1 measurement|insulin-like growth factor 1", "Inguinal_Hernia": "inguinal hernia", "LDLC": "low density lipoprotein cholesterol measurement", "LOY": "mosaic loss of chromosome y measurement",
         "LipoA": "lipoprotein a measurement", "Lym": "lymphocyte count", "MAP": "mean arterial pressure", "MCH": "mean corpuscular hemoglobin", "MCHC": "mean corpuscular hemoglobin concentration", "MCV": "mean corpuscular volume|erythrocyte volume", "Mono": "monocyte count", "Neutro": "neutrophil count", "PP": "pulse pressure measurement", "Plt": "platelet count", "PrC": "prostate cancer|prostate carcinoma", "RBC": "erythrocyte count", "SBP": "systolic blood pressure", "SHBG": "sex hormone-binding globulin measurement",
         "T2D": "type 2 diabetes mellitus", "T2D_BMI": "type 2 diabetes mellitus", "TBil": "bilirubin measurement", "TC": "total cholesterol measurement", "TG": "triglyceride measurement", "TP": "total blood protein measurement", "UA": "urate measurement|uric acid measurement", "Urea": "blood urea nitrogen amount|urea measurement|serum urea amount", "VitD": "vitamin d measurement|amount of vitamin d", "WBC": "leukocyte count", "WHRadjBMI": "bmi-adjusted waist-hip ratio", "eBMD": "heel bone mineral density",
         "eGFR": "glomerular filtration rate|serum creatinine amount", "eGFRcys": "glomerular filtration rate|cystatin c measurement"}
MET = {"Glucose": "glucose", "UA": "urate", "TBil": "bilirubin", "Urea": "urea", "eGFR": "creatinine", "TC": "cholesterol", "LDLC": "cholesterol", "VitD": "25-hydroxyvitamin d"}


def features(d):
    n = d.n_genes.to_numpy(float); return np.column_stack([d.pops, -np.log10(d.dist + 1e3), d.coding, np.where(n < 2, np.log10(3.0), -np.log10(np.maximum(n, 2) - 1))])


def s1():
    from openpyxl import load_workbook
    it = load_workbook(REPO / "Data/caldera2026_supp/pgen.1012079.s007.xlsx", read_only=True)["S1_Table_93_ukb_traits"].iter_rows(values_only=True, max_col=13); h = next(it); d = pd.DataFrame(list(it), columns=h); d = d[d.locus.notna()].reset_index(drop=True)
    for c in ("caldera", "multi", "n_genes", "dist", "pops", "coding"):
        d[c] = d[c].astype(float)
    p = d.locus_pos.str.split("_", expand=True); d["chrom"] = p[0]; d["lo"], d["hi"] = p[1].astype(int) + 300_000, p[2].astype(int) - 300_000; d["cs"] = d.locus.str.rsplit("_", n=1).str[1].astype(int); d["region"] = d.locus.str.rsplit("_", n=1).str[0]; return d


def gene_sets():
    """The gene-trait maps of v129_00, by running the first part of its main() unchanged."""
    import v129_00_labels as Z
    src = inspect.getsource(Z.main); a = src.index("    SY = symbols()"); b = src.index("    # --- loci per trait"); body = "\n".join(x[4:] for x in src[a:b].split("\n")); ns = Z.__dict__; exec(compile(body, "v129_sets", "exec"), ns); return ns


def main():
    OUT.mkdir(parents=True, exist_ok=True); d = s1(); v = Rds(CR / "trained_models/caldera_model_no_covs.rds").value; b = v["coefficients"]["values"]; x = b[0] + features(d) @ b[1:]; m = 1 / (1 + np.exp(-x)); g1 = float(np.abs(m - d.multi).max()); g2 = float(np.abs(m / m.groupby(d.locus).transform("sum") - d.caldera).max()) if hasattr(m, "groupby") else float(np.abs(pd.Series(m) / pd.Series(m).groupby(d.locus).transform("sum") - d.caldera).max()); T = pd.DataFrame({k: z for k, z in v["data"].items() if isinstance(z, np.ndarray)})
    keep = ["trait", "gene", "ensgid", "region", "cs_id", "causal", "ensgid_c", "chromosome", "start", "end", "distance_genebody", "ngenes_nearby", "pops_glo", "dist_gene_glo", "coding_glo", "prior_n_genes_locus", "coding_prob", "pLI_lt_0.1", "cds_bp_log10", "roadmap_bp_log10"]; T = T[[k for k in keep if k in T]]; full = {k: z for k, z in Rds(CR / "trained_models/caldera_model.rds").value["coefficients"].items()}
    meta = {"gate_released_coefficients_vs_published_scores_max_abs_diff": [g1, g2], "released_coefficients": dict(zip(["intercept", "pops", "distance", "coding", "prior"], map(float, b))), "coefficients_of_the_version_with_gene_covariates": dict(zip(map(str, full["names"]), map(float, full["values"]))), "rows": len(d), "loci": int(d.locus.nunique()), "training_rows": len(T), "training_causal": int(T.causal.astype(float).sum()), "training_columns_missing": [k for k in keep if k not in T]}
    if max(g1, g2) > 1e-9:
        raise SystemExit("GATE FAILED")
    ns = gene_sets(); dn = {str(k): str(n).lower() for k, n in ns["dn"].items()}; by = {}
    for i, n in dn.items():
        by.setdefault(n, []).append(i)
    absent = sorted({n for s in NAMES.values() for n in s.split("|") if n not in by}); own = [(ns["re"].compile(k), {ns["sy"][y] for y in z.split() if y in ns["sy"]}) for k, z in ns["OWN"].items()]; G = {}
    for t, s in NAMES.items():
        ids = [i for n in s.split("|") for i in by.get(n, [])]; desc = str(d.description[d.trait == t].iloc[0]).lower(); low = set().union(*[g for r, g in own if any(r.search(q) for q in [desc, *s.split("|")])]); bu = set().union(*[ns["burden"].get(i, set()) for i in ids]) if ids else set(); me = set().union(*[ns["M"].get(i, set()) for i in ids]) if ids else set(); mt = set()
        if t in MET:
            rh, gm = ns["genes"](MET[t]); mt = rh | gm
        G[t] = {"BURDEN": bu - low, "MENDEL": (me if len(me) <= ns["CAP"] else set()) - low, "METAB": (mt if len(mt) <= ns["CAP"] else set()) - low}
    meta["trait_names_absent"] = absent; meta["set_sizes"] = {t: {k: len(s) for k, s in z.items()} for t, z in G.items()}; rows = []; ng = ns["NGENE"]; lg = d.groupby("locus", sort=False); genes = lg.ensgid.agg(list); info = lg[["trait", "chrom", "lo", "hi"]].first()
    for ty in ("BURDEN", "MENDEL", "METAB"):
        for t in NAMES:
            s = G[t][ty]; k = info.index[info.trait == t]
            if not s or not len(k):
                continue
            call = [[g for g in genes[i] if g in s] for i in k]; n = np.array([len(genes[i]) for i in k]); ch = float((len(s) * n / ng * (1 - n / ng) ** (len(s) - 1)).sum()); one = [i for i, c in zip(k, call) if len(c) == 1]; rows += [(i, ty, [g for g in genes[i] if g in s][0], t, ch / max(len(one), 1)) for i in one]
    # CRISPRi: labels of the frozen v129 panel, same trait name, lead (hg19) inside the credible-set span
    from pyliftover import LiftOver
    lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); P = pd.read_parquet(REPO / "results/v129_true_value/panel.parquet"); P = P[P.type == "crispri"].drop_duplicates(["id", "gene"]); r = [lo.convert_coordinate(f"chr{c}", int(p)) for c, p in zip(P.chromosome, P.pos)]; P["p19"] = [x[0][1] if x else -1 for x in r]; P["chrom"] = P.chromosome.astype(str); P["nm"] = [dn.get(t, "") for t in P.trait]; nt = {}
    for t, s in NAMES.items():
        for n in s.split("|"):
            nt.setdefault(n, []).append(t)
    for anyt, ty in ((False, "CRISPRI"), (True, "CRISPRI_ANY")):
        hit = {}
        for c, u in info.groupby("chrom"):
            q = P[P.chrom == c]
            for i, t, a, z in zip(u.index, u.trait, u.lo, u.hi):
                w = q[(q.p19 >= a - 5_000) & (q.p19 <= z + 5_000)]; w = w if anyt else w[np.array([t in nt.get(n, []) for n in w.nm], bool)]; g = set(w.gene) & set(genes[i])
                if len(g) == 1:
                    hit[i] = (g.pop(), t)
        rows += [(i, ty, g, t, 0.0) for i, (g, t) in hit.items()]
    R = pd.DataFrame(rows, columns=["locus", "type", "gene", "trait", "chance"]); mx = lg.coding.max(); R["max_coding"] = mx.loc[R.locus].to_numpy(); R["stratum"] = np.where(R.max_coding == 0, "no coding variant", np.where(R.max_coding <= .5, "coding PIP up to 0.5", "coding PIP above 0.5")); d.to_parquet(OUT / "caldera_loci.parquet", index=False); T.to_parquet(OUT / "caldera_train.parquet", index=False); R.to_parquet(OUT / "caldera_labels.parquet", index=False)
    for lim in (1.0, .25):
        q = R[R.chance <= lim]; print("coincidental share at most", lim); print(q.groupby(["type", "stratum"]).agg(loci=("locus", "nunique"), genes=("gene", "nunique"), chance=("chance", "mean")).round(2).to_string())
    meta["counts"] = R.groupby(["type", "stratum"]).gene.nunique().unstack(fill_value=0).to_dict("index"); json.dump(meta, open(OUT / "caldera_counts.json", "w"), indent=1, default=float); print(json.dumps({k: meta[k] for k in meta if k not in ("set_sizes", "counts")}, indent=1, default=float))


if __name__ == "__main__":
    main()
