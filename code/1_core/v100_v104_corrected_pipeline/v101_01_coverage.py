"""v101_01 — COVERAGE COUNTS ONLY for the gold-standard-free (latent-class) design. No model is fitted and no source
call is compared with the nearest gene (that comparison is the outcome; analysis notes, Amendment 4/5).

Locus universes (Open Targets 25.12 credible sets, SuSiE only; PICS excluded):
  UKB      GWAS studies whose cohorts == ["UKB"]
  FinnGen  GWAS studies with projectId FINNGEN_R12
Loci: per universe and per mapped EFO trait (study diseaseIds), credible sets with p <= 5e-8, greedily clumped by p at
+-500 kb; the kept credible set is the locus. Candidates: GENCODE v38 protein-coding genes, TSS within +-500 kb of the lead.
Sources (a "call" = >= 1 candidate gene named by the source for the locus's trait):
  burden     Genebass gene-burden hits (OT 25.12 evidence_gene_burden, projectId Genebass) for the same EFO
  coding_own coding variant (missense/LoF/splice-site/start-stop/inframe; OT 25.12 variant index) with PIP > 0.5 in the
             locus's own credible set -> its gene
  coding_ind coding variant with PIP > 0.5 in ANOTHER credible set of the same universe and EFO within +-500 kb that
             shares no variant with the locus's credible set (Weeks 2023 construction)
  pqtl_prox  UKB-PPP (UKB_PPP_EUR) cis-pQTL credible set (protein gene a candidate; pQTL lead within 1 Mb of its TSS)
             sharing >= 1 variant with the locus's credible set. PROXY for colocalisation (the OT colocalisation dataset,
             17.3 GB, was not downloaded).
  clingen    ClinGen Moderate/Strong/Definitive gene-disease (OT 25.12 evidence_clingen) with disease == trait, a
             descendant of the trait, or a direct parent of the trait (OT 25.12 disease index)
  chembl     ChEMBL 36 approved (max_phase_for_ind = 4) target-indication with the same trait relation; UniProt -> Ensembl
             via the OT 25.12 target index
  crispri    K562 CRISPRi positive element-gene pair (project table crispr_ground_truth_k562.tsv, GRCh38) whose element
             overlaps a variant of the locus's credible set and whose gene is a candidate
Writes results/v101_counts/coverage_<universe>.json and per-locus calls coverage_<universe>_loci.tsv.gz.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v101_counts/ (F11); amendments named in its code: Amendment 4, Amendment 17, Amendment 21, Amendment 5.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v101_01_coverage.py  (logged runtime 5 min, logs/v100/v101_01_coverage.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v101_01_coverage.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import itertools
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402

OUT = D.REPO / "results" / "v101_counts"
OT = D.NEWBIO / "data/external/ot_25_12_l2g_prediction"
OTL = D.REPO / "Data/ot_25_12"
CHEMBL = D.NEWBIO / "data/external/drug_targets/chembl_36/chembl_36_sqlite/chembl_36.db"
CRISPR = D.FG_DIR / "benchmark/tables/crispr_ground_truth_k562.tsv"
W = 500_000
CODING = {"SO_0001583", "SO_0001587", "SO_0001589", "SO_0001574", "SO_0001575", "SO_0002012", "SO_0001578",
          "SO_0001821", "SO_0001822", "SO_0001818"}  # missense, stop gained, frameshift, splice acceptor/donor, start lost,
# stop lost, inframe insertion/deletion, protein altering
SOURCES = ["burden", "coding_own", "coding_ind", "pqtl_prox", "clingen", "chembl", "crispri"]


def pds(path, columns, filt=None):
    return ds.dataset(sorted(glob.glob(str(path) + "/*.parquet")), format="parquet").to_table(columns=columns, filter=filt).to_pandas()


def trait_relation():
    d = pds(OTL / "disease", ["id", "parents", "descendants"])
    rel = {}
    for r in d.itertuples(index=False):
        rel[r.id] = {r.id} | set(r.descendants if r.descendants is not None else []) | set(r.parents if r.parents is not None else [])
    return rel


# Amendment 21: burden phenotypes that Open Targets files under a trait they do not measure (EFO id, source phenotype name)
MISMAPPED = {"EFO_0004528": r"haemoglobin concentration",  # filed under mean corpuscular hemoglobin concentration
             "EFO_0020947": r"triglycerides",  # total triglycerides, filed under triglycerides:total lipids ratio
             "EFO_0004732": r"apolipoprotein a",  # filed under lipoprotein measurement (particle and lipid content)
             "EFO_0004302": r"(?:arm|leg) predicted mass \(?(?:left|right)\)?"}  # filed under anthropometric measurement


def mismapped_burden(t):
    """True for rows of the OT gene_burden evidence with a mismatched trait mapping (needs diseaseId, diseaseFromSource).
    AstraZeneca's 'code#' prefix and Regeneron's ' (code)' suffix are removed before the full-string match."""
    n = t.diseaseFromSource.fillna("").str.replace(r"^\d+#", "", regex=True).str.replace(r"\s*\(\d+\)$", "", regex=True).str.lower()
    return np.array([e in MISMAPPED and re.fullmatch(MISMAPPED[e], x) is not None for e, x in zip(t.diseaseId, n)])


def chembl_pairs(con, target_rule=True):
    """Approved target-indication pairs (efo, acc). Amendment 21 target rule: target_type SINGLE PROTEIN; or PROTEIN COMPLEX
    when the binding site recorded for that mechanism covers every protein of the complex. target_rule=False: all types."""
    t = pd.read_sql("""SELECT DISTINCT di.efo_id AS efo, cs.accession AS acc, tc.component_id AS comp, dm.tid, dm.site_id, td.target_type AS tt
        FROM drug_indication di JOIN molecule_hierarchy mh ON mh.molregno = di.molregno
        JOIN drug_mechanism dm ON dm.molregno = mh.parent_molregno OR dm.molregno = di.molregno
        JOIN target_dictionary td ON td.tid = dm.tid AND td.organism = 'Homo sapiens'
        JOIN target_components tc ON tc.tid = dm.tid JOIN component_sequences cs ON cs.component_id = tc.component_id
        WHERE di.max_phase_for_ind = 4 AND di.efo_id IS NOT NULL""", con)
    if target_rule:
        site = pd.read_sql("SELECT site_id, component_id FROM site_components", con).groupby("site_id").component_id.agg(set).to_dict()
        comp = t.groupby("tid").comp.agg(set).to_dict()
        full = np.array([s == s and s is not None and comp[i] <= site.get(int(s), set()) for i, s in zip(t.tid, t.site_id)], dtype=bool)
        t = t[(t.tt == "SINGLE PROTEIN") | ((t.tt == "PROTEIN COMPLEX") & full)]
    return t[["efo", "acc"]].drop_duplicates().reset_index(drop=True)


def load_sources(rel):
    bt = pds(D.REPO / "Data/genebass/ot_25_12_evidence_gene_burden", ["targetId", "diseaseId", "projectId", "statisticalMethod", "diseaseFromSource"])
    burden = bt[(bt.projectId == "Genebass") & (bt.statisticalMethod != "synonymous") & ~mismapped_burden(bt)]  # Amendments 20, 21
    burden = burden.groupby("diseaseId")["targetId"].agg(set).to_dict()
    cg = pds(OTL / "evidence_clingen", ["targetId", "diseaseId", "confidence"])
    cg = cg[cg.confidence.isin(["Moderate", "Strong", "Definitive"])]
    clingen_by_d = cg.groupby("diseaseId")["targetId"].agg(set).to_dict()
    con = sqlite3.connect(f"file:{CHEMBL}?mode=ro", uri=True)
    ch = chembl_pairs(con)
    tg = pds(OTL / "target", ["id", "proteinIds"])
    acc2g = {}
    for r in tg.itertuples(index=False):
        for p in (r.proteinIds if r.proteinIds is not None else []):
            if p["source"] in ("uniprot_swissprot", "uniprot_trembl"):
                acc2g.setdefault(p["id"], set()).add(r.id)
    ch["efo"] = ch.efo.str.replace(":", "_", regex=False)
    chembl_by_d = {}
    for r in ch.itertuples(index=False):
        for g in acc2g.get(r.acc, ()):
            chembl_by_d.setdefault(r.efo, set()).add(g)
    meta = {"genebass_gene_trait_pairs": int(sum(len(v) for v in burden.values())), "genebass_traits": len(burden),
            "clingen_moderate_plus_pairs": int(len(cg)), "chembl_approved_efo_accession_pairs": int(len(ch)),
            "chembl_approved_efo_gene_pairs": int(sum(len(v) for v in chembl_by_d.values())),
            "chembl_accessions_unmapped": int(sum(1 for a in ch.acc.unique() if a not in acc2g))}

    def related(src_by_d):
        cache = {}

        def f(t):
            if t not in cache:
                genes = set()
                for d in rel.get(t, {t}):
                    genes |= src_by_d.get(d, set())
                cache[t] = genes
            return cache[t]
        return f
    return burden, related(clingen_by_d), related(chembl_by_d), meta


def coding_variant_genes(variant_ids):
    """variantId -> set of genes with a coding consequence (OT 25.12 variant index)."""
    out = {}
    vids = list(variant_ids)
    for i in range(0, len(vids), 200_000):
        t = pds(OTL / "variant", ["variantId", "transcriptConsequences"], pc.field("variantId").isin(vids[i:i + 200_000]))
        for r in t.itertuples(index=False):
            for tcq in (r.transcriptConsequences if r.transcriptConsequences is not None else []):
                cons = tcq.get("variantFunctionalConsequenceIds")
                cons = set(cons) if cons is not None else set()
                if cons & CODING and tcq.get("targetId"):
                    out.setdefault(r.variantId, set()).add(tcq["targetId"])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    have_variant = len(glob.glob(str(OTL / "variant/*.parquet.done"))) == sum(1 for _ in open(OTL / "variant/.files")) \
        if (OTL / "variant/.files").exists() else False
    genes = genes_pc()
    by_chr = {c: g.sort_values("tss").reset_index(drop=True) for c, g in genes.groupby("chrom")}
    st = pds(OT / "study_25.12", ["studyId", "studyType", "projectId", "cohorts", "diseaseIds", "geneId"])
    gw = st[st.studyType == "gwas"]
    universes = {"UKB": set(gw[gw.cohorts.apply(lambda x: x is not None and list(x) == ["UKB"])].studyId),
                 "FinnGen": set(gw[gw.projectId == "FINNGEN_R12"].studyId)}
    study_efo = gw.set_index("studyId")["diseaseIds"].to_dict()
    ppp = st[(st.studyType == "pqtl") & (st.projectId == "UKB_PPP_EUR")].set_index("studyId")["geneId"].to_dict()
    rel = trait_relation()
    burden, clingen_f, chembl_f, smeta = load_sources(rel)
    cr = pd.read_csv(CRISPR, sep="\t")
    cr = cr[cr.is_positive.astype(str).str.upper().eq("TRUE") & (cr.effect_size < 0)]  # Amendment 17: decreases only (471)
    sym2g = genes.drop_duplicates("symbol").set_index("symbol")["gene"].to_dict()
    cr = cr.assign(gene=cr.gene_symbol.map(sym2g), chrom=cr.enhancer_chrom.str.replace("chr", "", regex=False)).dropna(subset=["gene"])
    cols = ["studyLocusId", "studyId", "chromosome", "position", "pValueMantissa", "pValueExponent", "confidence", "locus"]
    allst = set().union(*universes.values()) | set(ppp)
    cs = pds(OT / "credible_set_25.12", cols, pc.field("studyId").isin(list(allst)))
    cs = cs[cs.confidence.str.startswith("SuSiE")].copy()
    cs["log10p"] = np.log10(cs.pValueMantissa.astype(float).clip(lower=1e-300)) + cs.pValueExponent
    cs["vars"] = cs["locus"].apply(lambda L: {(x["variantId"], float(x["posteriorProbability"] or 0)) for x in L} if L is not None else set())
    cs = cs.drop(columns=["locus"])
    pq = cs[cs.studyId.isin(set(ppp))].copy()
    pq["pgene"] = pq.studyId.map(ppp)
    pq_by_var = {}
    gtss = genes.set_index("gene")["tss"].to_dict(); gchr = genes.set_index("gene")["chrom"].to_dict()
    for r in pq.itertuples(index=False):
        g = r.pgene
        if g in gtss and str(gchr[g]) == str(r.chromosome) and abs(r.position - gtss[g]) <= 1_000_000:  # cis
            for v, _ in r.vars:
                pq_by_var.setdefault(v, set()).add(g)
    report = {"source_meta": smeta, "variant_index_complete": have_variant,
              "pqtl_ukbppp_susie_credible_sets": int(len(pq)), "pqtl_cis_variants_indexed": len(pq_by_var)}
    for uname, studies in universes.items():
        u = cs[cs.studyId.isin(studies) & (cs.log10p <= np.log10(5e-8))].copy()
        u["efo"] = u.studyId.map(study_efo)
        u = u.explode("efo").dropna(subset=["efo"])
        groups = []  # (efo, ch, positions sorted, studyLocusIds, var-lists, kept indices)
        for (efo, ch), g in u.groupby(["efo", "chromosome"]):
            g = g.sort_values("position").reset_index(drop=True)
            P = g.position.to_numpy(); order = np.argsort(g.log10p.to_numpy(), kind="mergesort")
            kept = []
            for i in order:
                if all(abs(P[i] - P[k]) > W for k in kept):
                    kept.append(i)
            groups.append((efo, str(ch), P, g.studyLocusId.to_numpy(), g.vars.tolist(), sorted(kept)))
        def neighbours(P, i):
            lo, hi = np.searchsorted(P, P[i] - W), np.searchsorted(P, P[i] + W, side="right")
            return [j for j in range(lo, hi) if j != i]
        coding = None
        if have_variant:
            need = set()
            for efo, ch, P, SL, V, kept in groups:
                for i in kept:
                    need |= {v for v, p in V[i] if p > 0.5}
                    for j in neighbours(P, i):
                        need |= {v for v, p in V[j] if p > 0.5}
            coding = coding_variant_genes(need)
        recs = []
        cr_by_chr = {c: (g.enhancer_start.to_numpy(), g.enhancer_end.to_numpy(), g.gene.to_numpy()) for c, g in cr.groupby("chrom")}
        for efo, ch, P, SL, V, kept in groups:
            cand = by_chr.get(ch)
            if cand is None:
                continue
            t = cand.tss.to_numpy()
            for i in kept:
                pos = int(P[i]); vars_ = V[i]
                sub = cand.iloc[np.searchsorted(t, pos - W):np.searchsorted(t, pos + W, side="right")]
                if len(sub) == 0:
                    continue
                C = set(sub.gene)
                dnear = int(np.abs(sub.tss.to_numpy() - pos).min())
                vset = {v for v, _ in vars_}
                calls = {"burden": burden.get(efo, set()) & C, "clingen": clingen_f(efo) & C, "chembl": chembl_f(efo) & C}
                pg = set()
                for v in vset:
                    pg |= pq_by_var.get(v, set())
                calls["pqtl_prox"] = pg & C
                cg = set()
                if ch in cr_by_chr and vset:
                    vp = np.array([int(v.split("_")[1]) for v in vset])
                    es, ee, eg = cr_by_chr[ch]
                    for a, b, gg in zip(es, ee, eg):
                        if ((vp >= a) & (vp <= b)).any():
                            cg.add(gg)
                calls["crispri"] = cg & C
                if coding is not None:
                    own = set()
                    for v, p in vars_:
                        if p > 0.5:
                            own |= coding.get(v, set())
                    ind = set()
                    for j in neighbours(P, i):
                        if not ({v for v, _ in V[j]} & vset):
                            for v, p in V[j]:
                                if p > 0.5:
                                    ind |= coding.get(v, set())
                    calls["coding_own"] = own & C; calls["coding_ind"] = ind & C
                rec = {"locus": f"{efo}:{ch}:{pos}", "efo": efo, "chrom": ch, "pos": pos, "n_candidates": len(C),
                       "lead_to_nearest_tss": dnear}
                for s_ in SOURCES:
                    rec[s_] = ";".join(sorted(calls[s_])) if s_ in calls else None
                recs.append(rec)
        L = pd.DataFrame(recs)
        L.to_csv(OUT / f"coverage_{uname}_loci.tsv.gz", sep="\t", index=False)
        report[uname] = summarize(L)
        print(uname, json.dumps({k: report[uname][k] for k in ("n_loci", "n_traits", "loci_with_call", "n_sources_ge")}), flush=True)
    json.dump(report, open(OUT / "coverage.json", "w"), indent=1, default=int)


def summarize(L):
    srcs = [s for s in SOURCES if L[s].notna().any()]
    has = pd.DataFrame({s: L[s].fillna("").ne("") for s in srcs})
    k = has.sum(1)
    out = {"n_loci": int(len(L)), "n_traits": int(L.efo.nunique()), "sources_evaluated": srcs,
           "loci_with_call": {s: int(has[s].sum()) for s in srcs},
           "traits_with_any_call": {s: int(L.loc[has[s], "efo"].nunique()) for s in srcs},
           "n_sources_ge": {f">={j}": int((k >= j).sum()) for j in range(1, 6)},
           "pairwise_co_coverage": {f"{a}&{b}": int((has[a] & has[b]).sum()) for a, b in itertools.combinations(srcs, 2)}}
    dbin = pd.cut(L.lead_to_nearest_tss, [-1, 5_000, 25_000, 100_000, 250_000, 10**9], labels=["<=5kb", "5-25kb", "25-100kb", "100-250kb", ">250kb"])
    nbin = pd.cut(L.n_candidates, [0, 5, 10, 20, 10**6], labels=["1-5", "6-10", "11-20", ">20"])
    for name, b in (("by_lead_to_nearest_tss", dbin), ("by_n_candidates", nbin)):
        tab = {}
        for lev in b.cat.categories:
            m = b == lev
            tab[str(lev)] = {"n_loci": int(m.sum()), **{s: round(float(has.loc[m, s].mean()), 4) if m.sum() else None for s in srcs},
                             "share_ge2_sources": round(float((k[m] >= 2).mean()), 4) if m.sum() else None,
                             "share_ge3_sources": round(float((k[m] >= 3).mean()), 4) if m.sum() else None}
        out[f"coverage_fraction_{name}"] = tab
    return out


if __name__ == "__main__":
    main()
