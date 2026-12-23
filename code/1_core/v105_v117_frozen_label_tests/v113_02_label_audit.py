"""v113_02 — one audit of every v102 label source after Amendments 17 and 20: effect direction, variant class, significance
threshold, trait mapping. COUNTS ONLY: no comparison with nearest gene or any method. Each stored call column is first rebuilt
from the raw source (must match exactly); then each alternative definition is applied and the number of loci with exactly one
call is recounted. Nothing in results/v102 is changed. Writes results/v113_burden_fix/label_audit.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v113_burden_fix/ (no finding cites this folder directly); amendments named in its code: Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v113_02_label_audit.py  (logged runtime 7 min, logs/A20/v113_02_audit.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v113_02_label_audit.py
End of reproduction notes.
"""
import glob
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import CHEMBL, CODING, CRISPR, OT, OTL, pds  # noqa: E402

BLOOD = re.compile(r"erythro|reticul|corpusc|hemoglob|hematocr|platelet|thrombo|leuko|lympho|neutro|mono[cs]|eosino|basoph|red cell|red blood|white blood|myeloid|blood cell|anemia|hematolog|HbA1c|granulocyte|leukemia|polycyth", re.I)
GROUPS = ["PROTEIN FAMILY", "PROTEIN COMPLEX GROUP", "SELECTIVITY GROUP"]


def main():
    L = []
    for u in ("UKB", "FinnGen"):
        x = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet").assign(u=u)
        c = pd.read_parquet(REPO / f"results/v102/coloc_calls_{u}.parquet").set_index("studyLocusId").call_pqtl_coloc
        x["call_pqtl_coloc"] = [list(v) if isinstance(v, (list, np.ndarray)) else [] for v in x.studyLocusId.map(c)]; L.append(x)
    L = pd.concat(L, ignore_index=True); cand = [set(c) for c in L.candidates]; U = L.u.to_numpy(); A = {}

    def one(v):
        n = np.array([len(x) == 1 for x in v]); return {u: int(n[U == u].sum()) for u in ("UKB", "FinnGen")}

    def put(src, col, base, alts):
        if any(sorted(a) != sorted(b) for a, b in zip(base, L[col])):
            raise RuntimeError(f"{src}: stored calls not reproduced")
        A[src] = {"single_call_loci": one(base), "alternatives": {k: {"single_call_loci": one(v), "loci_changed": {u: int(sum(a != b for a, b, w in zip(base, v, U) if w == u)) for u in ("UKB", "FinnGen")}} for k, v in alts.items()}}

    def bypair(t, d="diseaseId", g="targetId"):
        b = t.groupby(d)[g].agg(set).to_dict(); return [b.get(e, set()) & c for e, c in zip(L.efo, cand)]
    dis = pds(OTL / "disease", ["id", "name", "parents", "descendants"]).set_index("id"); nm = dis.name
    # burden
    b = pds(REPO / "Data/genebass/ot_25_12_evidence_gene_burden", ["targetId", "diseaseId", "projectId", "statisticalMethod", "diseaseFromSource", "pValueMantissa", "pValueExponent", "ancestry"])
    b = b[(b.projectId == "Genebass") & (b.statisticalMethod != "synonymous")]; n, s = b.diseaseId.map(nm), b.diseaseFromSource
    hb = (n == "mean corpuscular hemoglobin concentration") & (s == "Haemoglobin concentration")
    loose = ((n == "triglycerides:total lipids ratio") & (s == "Triglycerides")) | ((n == "lipoprotein measurement") & (s == "Apolipoprotein A")) | ((n == "anthropometric measurement") & s.str.contains("predicted mass"))
    put("burden", "call_burden", bypair(b), {"drop haemoglobin concentration mapped to MCHC": bypair(b[~hb]), "drop all four mismatched trait mappings": bypair(b[~(hb | loose)])})
    A["burden"].update({"masks": sorted(set(b.statisticalMethod)), "largest_P": float((b.pValueMantissa * 10.0 ** b.pValueExponent).max()), "pairs_in_mismatched_mappings": int(len(b[hb | loose][["targetId", "diseaseId"]].drop_duplicates())), "ancestry": b.ancestry.value_counts().to_dict()})
    # ClinGen and ChEMBL
    cg = pds(OTL / "evidence_clingen", ["targetId", "diseaseId", "confidence"]); cg = cg[cg.confidence.isin(["Moderate", "Strong", "Definitive"])]
    con = sqlite3.connect(f"file:{CHEMBL}?mode=ro", uri=True)
    ch = pd.read_sql("""SELECT DISTINCT di.efo_id efo, cs.accession acc, dm.disease_efficacy de, dm.direct_interaction di1, td.target_type tt FROM drug_indication di
        JOIN molecule_hierarchy mh ON mh.molregno=di.molregno JOIN drug_mechanism dm ON dm.molregno=mh.parent_molregno OR dm.molregno=di.molregno
        JOIN target_dictionary td ON td.tid=dm.tid AND td.organism='Homo sapiens' JOIN target_components tc ON tc.tid=dm.tid
        JOIN component_sequences cs ON cs.component_id=tc.component_id WHERE di.max_phase_for_ind=4 AND di.efo_id IS NOT NULL""", con)
    a2g = {}
    for r in pds(OTL / "target", ["id", "proteinIds"]).itertuples(index=False):
        for p in (r.proteinIds if r.proteinIds is not None else []):
            if p["source"] in ("uniprot_swissprot", "uniprot_trembl"):
                a2g.setdefault(p["id"], set()).add(r.id)
    ch["diseaseId"] = ch.efo.str.replace(":", "_", regex=False); ch["targetId"] = ch.acc.map(lambda a: sorted(a2g.get(a, ()))); ch = ch.explode("targetId").dropna(subset=["targetId"])
    arr = lambda v: set(v) if v is not None else set()  # noqa: E731

    def related(t, kinds):
        m = t.groupby("diseaseId").targetId.agg(set).to_dict(); cache = {}
        for e in L.efo.unique():
            k = {e}
            for q in kinds:
                k |= arr(dis.at[e, q]) if e in dis.index else set()
            cache[e] = set().union(*[m.get(d, set()) for d in k])
        return [cache[e] & c for e, c in zip(L.efo, cand)]
    B = ["parents", "descendants"]
    put("clingen", "call_clingen", related(cg, B), {"no parent diseases": related(cg, ["descendants"]), "same disease term only": related(cg, [])})
    put("chembl", "call_chembl", related(ch, B), {"no parent diseases": related(ch, ["descendants"]), "same disease term only": related(ch, []), "no protein families or groups": related(ch[~ch.tt.isin(GROUPS)], B)})
    A["chembl"].update({"disease_efficacy_values": sorted(map(int, ch.de.unique())), "direct_interaction_values": sorted(map(int, ch.di1.unique())), "target_types": ch.tt.value_counts().to_dict()})
    # CRISPRi
    k = pd.read_csv(CRISPR, sep="\t"); k = k[k.is_positive.astype(str).str.upper().eq("TRUE") & (k.effect_size < 0)]; sym = set(genes_pc().symbol)
    bl = [bool(BLOOD.search(str(nm.get(e, "")))) for e in L.efo]
    A["crispri"] = {"single_call_loci": one(L.call_crispri), "pairs": int(len(k)), "largest_FDR": float(k.fdr.max()), "pairs_effect_below_5pct": int((k.effect_size > -0.05).sum()), "pairs_symbol_not_in_gencode_v38": int((~k.gene_symbol.isin(sym)).sum()),
                    "alternatives": {"blood-cell traits only (by trait name)": {"single_call_loci": one([x if t else [] for x, t in zip(L.call_crispri, bl)])}}}
    # credible sets: threshold and confidence; coding_own
    t = pds(OT / "credible_set_25.12", ["studyLocusId", "locus", "confidence", "pValueMantissa", "pValueExponent"], pc.field("studyLocusId").isin(sorted(set(L.studyLocusId))))
    A["loci"] = {"largest_P": float((t.pValueMantissa * 10.0 ** t.pValueExponent).max()), "confidence": t.confidence.value_counts().to_dict()}
    hi = {s: [x["variantId"] for x in l if (x["posteriorProbability"] or 0) > 0.5] for s, l in zip(t.studyLocusId, t.locus)}; del t
    v = pds(OTL / "variant", ["variantId", "transcriptConsequences"], pc.field("variantId").isin(sorted({x for y in hi.values() for x in y}))); rec = []
    for r in v.itertuples(index=False):
        for q in (r.transcriptConsequences if r.transcriptConsequences is not None else []):
            c = arr(q["variantFunctionalConsequenceIds"]) & CODING
            if c:
                rec.append((r.variantId, q["targetId"], bool(q["isEnsemblCanonical"]), ";".join(sorted(c))))
    R = pd.DataFrame(rec, columns=["v", "g", "canon", "so"]); f = lambda R: (lambda d: [set().union(*[d.get(x, set()) for x in hi.get(s, ())]) & c for s, c in zip(L.studyLocusId, cand)])(R.groupby("v").g.agg(set).to_dict())  # noqa: E731
    put("coding_own", "call_coding_own", f(R), {"canonical transcripts only": f(R[R.canon])}); A["coding_own"]["variant_classes"] = R.so.value_counts().to_dict()
    # coding_ind: v102 (any study of the trait) vs v112 (lead study), shared loci
    N = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["efo", "studyLocusId", "call_coding_ind"]); m = L.merge(N, on=["efo", "studyLocusId"], suffixes=("", "_s"), validate="many_to_one")
    o = m.call_coding_ind.str.len() == 1; same = np.array([sorted(a) == sorted(b) for a, b in zip(m.call_coding_ind, m.call_coding_ind_s)])
    A["coding_ind"] = {"single_call_loci": one(L.call_coding_ind), "on_loci_shared_with_v112": {u: {"single": int((o & (m.u == u)).sum()), "same_call_within_the_lead_study": int((o & same & (m.u == u)).sum())} for u in ("UKB", "FinnGen")}}
    # pQTL colocalisation
    st = pds(OT / "study_25.12", ["studyId", "studyType", "projectId", "geneId"]); st = st[(st.studyType == "pqtl") & (st.projectId == "UKB_PPP_EUR")].set_index("studyId").geneId
    q = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "chromosome", "position", "confidence", "pValueMantissa", "pValueExponent"], pc.field("studyId").isin(st.index.tolist()))
    g = genes_pc().set_index("gene"); q["gene"] = q.studyId.map(st); q = q[q.gene.isin(g.index)]; q = q[(q.chromosome == q.gene.map(g.chrom)) & ((q.position - q.gene.map(g.tss)).abs() <= 1e6)].set_index("studyLocusId")
    q["lp"] = np.log10(q.pValueMantissa.clip(lower=1e-300)) + q.pValueExponent; S = set(L.studyLocusId); P = []
    for fn in sorted(glob.glob(str(OTL / "colocalisation/*.parquet"))):
        for a, c in (("leftStudyLocusId", "rightStudyLocusId"), ("rightStudyLocusId", "leftStudyLocusId")):
            x = ds.dataset(fn).to_table(columns=[a, c, "clpp"], filter=(pc.field("h4") >= 0.8) & pc.field(c).isin(q.index.tolist())).to_pandas(); P.append(x[x[a].isin(S)].rename(columns={a: "s", c: "p"}))
    P = pd.concat(P); P["g"] = P.p.map(q.gene); P["lp"] = P.p.map(q.lp)
    f = lambda P: (lambda d: [d.get(s, set()) & c for s, c in zip(L.studyLocusId, cand)])(P.groupby("s").g.agg(set).to_dict())  # noqa: E731
    put("pqtl_coloc", "call_pqtl_coloc", f(P), {"pQTL P <= 5e-8": f(P[P.lp <= np.log10(5e-8)]), "shared-variant probability (clpp) >= 0.01": f(P[P.clpp >= 0.01])})
    y = [len(a) == 1 and a[0] in set(b) for a, b in zip(L.call_pqtl_coloc, L.call_coding_own)]
    A["pqtl_coloc"].update({"largest_pQTL_P_used": float(10 ** P.lp.max()), "confidence": q.confidence.value_counts().to_dict(), "single_calls_where_lead_variant_is_coding_in_that_gene": {u: int(np.array(y)[U == u].sum()) for u in ("UKB", "FinnGen")}})
    json.dump(A, open(REPO / "results/v113_burden_fix/label_audit.json", "w"), indent=1); print(json.dumps(A, indent=1))


if __name__ == "__main__":
    main()
