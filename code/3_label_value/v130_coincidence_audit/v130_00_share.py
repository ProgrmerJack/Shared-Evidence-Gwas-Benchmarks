"""v130_00 — Amendment 37: share of coincidental labels in every frozen panel behind a cited result. Reads loci, candidates and gene sets; no pick is compared with a label.
A label type that assigns a gene SET to a trait names a gene at a locus by coincidence with probability k (n/N)(1-n/N)^(k-1): k genes in the trait's set, n candidates of the locus, N protein-coding genes
(the closed form of v129). Expected coincidental labels of a trait = sum over ITS loci in the panel's universe, labelled or not; share = expected / observed single-gene labels of the trait, at most 1.
Shifted-locus checks: the same gene set at positions moved by 2 to 6 Mb, scaled for the number of candidates.
  far    at least 1 Mb from every locus of the trait (the check of v129). It misses set genes that have a locus of their own, so it is a lower limit.
  clump  more than 500 kb from every locus of the trait, i.e. wherever the clumping rule would have kept a separate locus. This is the null the labels were exposed to: central estimate.
  The closed form ignores that a gene with a locus of its own keeps other loci away from it, so it is an upper limit where the set genes are themselves GWAS loci (burden, coding).
Gene sets are rebuilt from the sources and must reproduce the frozen calls exactly. Writes results/v130_coincidence_audit/{share.parquet,share.json}. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v130_coincidence_audit/ (F50); amendments named in its code: Amendment 37.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v112, v121_where_which, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/target, Data/ot_25_12_study/study.parquet, Data/ot_gold_standards, Data/rhea_metabolite_labels.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v130_coincidence_audit/v130_00_share.py  (logged runtime 86 s, logs/v130/v130_00.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/25_v130/v130_00_share.py
End of reproduction notes.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v130_coincidence_audit"; sys.path[:0] = [str(REPO / "code" / d) for d in ("1_core/v112_independent_labels", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "3_label_value/v121_where_which")]
from v101_01_coverage import load_sources, pds, trait_relation  # noqa: E402
from v112_01_build import burden_pairs  # noqa: E402
from v112_02_mouse_gate import MAP, P as OTP  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402

W, TAU = 500_000, 0.25
GN = genes_pc(); NG = len(GN); BY = {c: g.sort_values("tss") for c, g in GN.groupby("chrom")}; TSS = {c: (g.tss.to_numpy(), g.gene.to_numpy()) for c, g in BY.items()}


def closed(k, n):
    n = np.asarray(n, float); return k * (n / NG) * (1 - n / NG) ** (k - 1) if k else 0.0 * n


def shifted(G, loci, gap=1_000_000):
    """loci: list of (chrom, pos, n). Expected coincidental labels from shifted positions, and how many positions were free."""
    at = collections.defaultdict(list); obs = fr = ncand = 0
    for c, p, _ in loci:
        at[c].append(p)
    at = {c: np.sort(v) for c, v in at.items()}
    for c, p, _ in loci:
        t, g = TSS[c]
        for d in (-6, -5, -4, -3, -2, 2, 3, 4, 5, 6):
            z = p + d * 1_000_000
            if z <= 0 or z > t[-1] or np.abs(at[c] - z).min() <= gap:
                continue
            a, b = np.searchsorted(t, z - W), np.searchsorted(t, z + W, side="right")
            if b > a:
                fr += 1; ncand += b - a; obs += sum(x in G for x in g[a:b]) == 1
    return (obs / fr * len(loci) * np.mean([n for *_, n in loci]) / (ncand / fr) if fr else np.nan), fr


def table(panel, typ, L, sets, call):
    """One row per trait with at least one single-gene label. L: efo, chrom, pos, candidates and the frozen call column."""
    bad = sum(sorted(sets.get(e, set()) & set(c)) != sorted(x) for e, c, x in zip(L.efo, L.candidates, L[call])) if call != "call_coding_ind" else 0
    if bad:
        raise RuntimeError(f"{panel} {typ}: {bad} frozen calls are not reproduced by the gene sets")
    one = L[call].str.len() == 1; out = []
    for e, g in L[L.efo.isin(set(L.efo[one]))].groupby("efo"):
        G = sets.get(e, set()); n = g.candidates.str.len().to_numpy(); o = int(one[g.index].sum()); x = float(closed(len(G), n).sum()); q_ = list(zip(g.chrom, g.pos, n)); s, fr = shifted(G, q_); s5, f5 = shifted(G, q_, W); out.append({"panel": panel, "type": typ, "efo": e, "loci": len(g), "set_size": len(G), "labels": o, "expected": x, "share": min(x / o, 1.0), "expected_shifted": s, "free_positions": fr, "expected_clump": s5, "free_clump": f5, "share_clump": min(s5 / o, 1.0) if f5 else min(x / o, 1.0)})
    return pd.DataFrame(out)


def v125_tables():
    """Protein loci: the set is one gene, the one that encodes the measured protein. Metabolite loci: enzyme or transporter set of v121_00. Trait = study (protein) or metabolite."""
    import v121_00_metabolite_labels as ML
    P = pd.read_parquet(REPO / "results/v125_qtl_new_labels/panel.parquet"); K = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "studyId", "chromosome", "position", "candidates"]).drop_duplicates("studyLocusId").rename(columns={"chromosome": "chrom", "position": "pos"}); K["chrom"] = K.chrom.astype(str); st = pq.read_table(REPO / "Data/ot_25_12_study/study.parquet", columns=["studyId", "traitFromSource"]).to_pandas().drop_duplicates("studyId").set_index("studyId").traitFromSource; out = []
    K["n"] = K.candidates.str.len(); sid = K.set_index("studyLocusId").studyId; rows = []
    for typ in ("protein", "metabolite"):
        q = P[P["set"] == typ].copy(); q["studyId"] = q.studyLocusId.map(sid)
        if q.studyId.isna().any():
            raise RuntimeError("v125 locus not in v112")
        if typ == "protein":
            q["efo"] = q.studyId + "|" + q.gene; S = {e: {e.split("|")[1]} for e in q.efo}; groups = {e: K[K.studyId == e.split("|")[0]] for e in set(q.efo)}
        else:
            names, ph, chem = ML.metabolite_genes(); nm = {t: ML.trait_name(t) for t in st.dropna().unique()}; K["m"] = K.studyId.map(st).map(nm); q["efo"] = q.studyLocusId.map(K.set_index("studyLocusId").m); S = {}
            for m in set(q.efo):
                ids = names.get(m, set()) | names.get("l-" + m, set()); S[m] = set().union(*[chem.get(ph.get(i, i), set()) | chem.get(i, set()) for i in ids])
            groups = {m: K[K.m == m] for m in set(q.efo)}
        rows.append(q[["studyLocusId", "gene", "efo"]].assign(type=typ))
        for e, g in groups.items():
            o = int((q.efo == e).sum()); x = float(closed(len(S[e]), g.n).sum()); q_ = list(zip(g.chrom, g.pos, g.n)); s, fr = shifted(S[e], q_); s5, f5 = shifted(S[e], q_, W); out.append({"panel": "v125", "type": typ, "efo": e, "loci": len(g), "set_size": len(S[e]), "labels": o, "expected": x, "share": min(x / o, 1.0), "expected_shifted": s, "free_positions": fr, "expected_clump": s5, "free_clump": f5, "share_clump": min(s5 / o, 1.0) if f5 else min(x / o, 1.0)})
    return pd.DataFrame(out), pd.concat(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True); T = []; rel = trait_relation(); bur, cg, ch, _ = load_sources(rel)
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["efo", "chrom", "pos", "candidates", "call_burden", "call_clingen", "call_chembl", "call_coding_own", "call_coding_ind"]); L["chrom"] = L.chrom.astype(str); ef = L.efo.unique()
        cod = collections.defaultdict(set)  # genes with a coding variant (PIP > 0.5) in a lead or an independent neighbouring set of the trait
        for e, a, b in zip(L.efo, L.call_coding_own, L.call_coding_ind):
            cod[e] |= set(a) | set(b)
        for typ, S in (("burden", bur), ("clingen", {e: cg(e) for e in ef}), ("chembl", {e: ch(e) for e in ef}), ("coding_ind", cod)):
            T.append(table(f"v102_{u}", typ, L, S, f"call_{typ}")); print(u, typ, len(T[-1]), flush=True)
    K = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["efo", "studyLocusId", "chromosome", "position", "candidates", "call_burden", "call_coding_ind"]).rename(columns={"chromosome": "chrom", "position": "pos"}); K["chrom"] = K.chrom.astype(str); bu, _, _ = burden_pairs(); T.append(table("v112", "burden", K, bu, "call_burden"))
    cod = collections.defaultdict(set)
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["efo", "call_coding_own", "call_coding_ind"])
        for e, a, b in zip(L.efo, L.call_coding_own, L.call_coding_ind):
            cod[e] |= set(a) | set(b)
    for e, b in zip(K.efo, K.call_coding_ind):
        cod[e] |= set(b)
    T.append(table("v112", "coding_ind", K, cod, "call_coding_ind"))
    mc = pd.read_parquet(REPO / "results/v112/mouse_calls.parquet"); K = K.merge(mc, on=["efo", "studyLocusId"], how="left", validate="one_to_one"); n2e = OTP("disease", ["id", "name"]).groupby("name").id.agg(list).to_dict(); lab = OTP("mouse_phenotype", ["targetFromSourceId", "modelPhenotypeLabel"]).groupby("modelPhenotypeLabel").targetFromSourceId.agg(set).to_dict(); mp = {}
    for t, roots in MAP.items():
        for e in n2e.get(t, []):
            mp[e] = set().union(*[lab.get(f"{d} {r}", set()) for r in roots for d in ("increased", "decreased", "abnormal")])
    i = OTP("evidence_impc", ["targetId", "diseaseId"]); im = i.groupby("diseaseId").targetId.agg(set).to_dict()
    for typ, S in (("mouse_mp", mp), ("mouse_impc", im)):
        K[f"call_{typ}"] = K[f"call_{typ}"].map(lambda v: list(v) if v is not None else []); T.append(table("v112", typ, K, S, f"call_{typ}"))
    a, rows = v125_tables(); T.append(a); rows.to_parquet(OUT / "v125_rows.parquet", index=False); T = pd.concat(T, ignore_index=True); T.to_parquet(OUT / "share.parquet", index=False); res = {}
    for (p, t), g in T.groupby(["panel", "type"], sort=False):
        k = g[g.share <= TAU]; f = g[g.free_positions >= 20]; res[f"{p}|{t}"] = {"traits": len(g), "labels": int(g.labels.sum()), "share": round(float(g.expected.sum() / g.labels.sum()), 3), "share_capped_per_trait": round(float((g.share * g.labels).sum() / g.labels.sum()), 3), "shifted_share": round(float(f.expected_shifted.sum() / f.labels.sum()), 3) if len(f) and t != "coding_ind" else None, "labels_with_shift_check": int(f.labels.sum()), "clump_share": round(float(g[g.free_clump >= 20].expected_clump.sum() / g[g.free_clump >= 20].labels.sum()), 3), "labels_with_clump_check": int(g[g.free_clump >= 20].labels.sum()),
                                              "labels_kept": int(k.labels.sum()), "traits_kept": len(k), "clump_share_after_filter": round(float((k.share_clump * k.labels).sum() / max(k.labels.sum(), 1)), 3), "labels_kept_if_clump": int(g[g.share_clump <= TAU].labels.sum()), "share_after_filter": round(float(k.expected.sum() / max(k.labels.sum(), 1)), 3), "worst_traits": g.sort_values("expected", ascending=False).head(4)[["efo", "loci", "set_size", "labels", "expected"]].round(1).to_dict("records")}
    json.dump(res, open(OUT / "share.json", "w"), indent=1); [print(k, {a: b for a, b in v.items() if a != "worst_traits"}) for k, v in res.items()]; return 0


if __name__ == "__main__":
    sys.exit(main())
