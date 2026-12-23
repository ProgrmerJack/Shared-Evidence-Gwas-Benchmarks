"""v102_01 — build the B/A locus tables (no outcome computed here). Same locus universe as v101_01 (OT 25.12 SuSiE
GWAS credible sets, UKB-only studies and FINNGEN_R12, p <= 5e-8, clumped per EFO at +-500 kb; GENCODE v38 protein-coding
candidates with TSS within +-500 kb). Per locus it stores geometry covariates for the labelling-propensity model, the
nearest / 2nd / 3rd nearest genes (TSS) and the gene-body nearest set, the gene calls of every label source except the
pQTL colocalisation source (added by v102_02), and the picks of the published raters (OT L2G 25.12 top gene; cS2G top
gene). Writes results/v102/loci_<universe>.parquet and build_meta.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v102/ (F10, F11, F25, F29, F30); amendments named in its code: Amendment 7, Amendment 6, Amendment 17, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_01_build.py  (logged runtime 6 min, logs/v100/v102_01_build.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v102_01_build.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import (CRISPR, OT, OTL, W, coding_variant_genes, load_sources, pds,  # noqa: E402
                              trait_relation)

OUT = D.REPO / "results" / "v102"
CS2G = D.NEWBIO / "data/external/cs2g/cS2G_UKBB"


def therapeutic_area():
    d = pds(OTL / "disease", ["id", "name", "therapeuticAreas"])
    names = d.set_index("id")["name"].to_dict()
    ta = {}
    for r in d.itertuples(index=False):
        t = list(r.therapeuticAreas) if r.therapeuticAreas is not None else []
        ta[r.id] = names.get(t[0], t[0]) if t else "none"
    return ta


def lead_maf(variant_ids, pop):
    out = {}
    vids = list(variant_ids)
    for i in range(0, len(vids), 200_000):
        t = pds(OTL / "variant", ["variantId", "alleleFrequencies"], pc.field("variantId").isin(vids[i:i + 200_000]))
        for r in t.itertuples(index=False):
            for a in (r.alleleFrequencies if r.alleleFrequencies is not None else []):
                if a["populationName"] == pop and a["alleleFrequency"] is not None:
                    f = float(a["alleleFrequency"]); out[r.variantId] = min(f, 1 - f)
    return out


def cs2g_idpos(needed_hg19):
    """Non-positional cS2G ids (rsID / Affx) -> hg19 position, from cS2G_UKBB/allsnps.txt.gz, restricted to the needed
    positions (Amendment 7, defect D1)."""
    out = {}
    with gzip.open(CS2G / "allsnps.txt.gz", "rt") as fh:
        for line in fh:
            p = line.split()
            if len(p) < 3 or ":" in p[0]:
                continue
            ch, pos = p[1], int(p[2])
            if pos in needed_hg19.get(ch, ()):
                out[p[0]] = pos
    return out


def cs2g_table(needed_hg19, idpos=None):
    """(chrom, pos_hg19) -> list of (symbol, score). Positional ids ('chr:pos_ref_alt') are parsed; other ids (rsID,
    Affx) are placed with idpos (Amendment 7, D1). idpos=None reproduces the pre-Amendment-7 positional-only rule."""
    look = {}
    for ch, posset in needed_hg19.items():
        fp = CS2G / f"cS2G.{ch}.SGscore.gz"
        if not fp.exists():
            continue
        with gzip.open(fp, "rt") as fh:
            fh.readline()
            for line in fh:
                p = line.split("\t")
                if ":" in p[0]:
                    try:
                        pos = int(p[0].split(":")[1].split("_")[0])
                    except (IndexError, ValueError):
                        continue
                elif idpos is not None and p[0] in idpos:
                    pos = idpos[p[0]]
                else:
                    continue
                if pos in posset:
                    look.setdefault((ch, pos), []).append((p[1], float(p[2])))
    return look


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    genes = genes_pc()
    sym2g = genes.drop_duplicates("symbol").set_index("symbol")["gene"].to_dict()
    by_chr = {c: g.sort_values("tss").reset_index(drop=True) for c, g in genes.groupby("chrom")}
    st = pds(OT / "study_25.12", ["studyId", "studyType", "projectId", "cohorts", "diseaseIds"])
    gw = st[st.studyType == "gwas"]
    universes = {"UKB": (set(gw[gw.cohorts.apply(lambda x: x is not None and list(x) == ["UKB"])].studyId), "nfe_adj"),
                 "FinnGen": (set(gw[gw.projectId == "FINNGEN_R12"].studyId), "fin_adj")}
    study_efo = gw.set_index("studyId")["diseaseIds"].to_dict()
    rel = trait_relation(); ta = therapeutic_area()
    burden, clingen_f, chembl_f, smeta = load_sources(rel)
    cr = pd.read_csv(CRISPR, sep="\t")
    cr = cr[cr.is_positive.astype(str).str.upper().eq("TRUE") & (cr.effect_size < 0)]  # Amendment 17: decreases only (471)
    cr = cr.assign(gene=cr.gene_symbol.map(sym2g), chrom=cr.enhancer_chrom.str.replace("chr", "", regex=False)).dropna(subset=["gene"])
    cr_by_chr = {c: (g.enhancer_start.to_numpy(), g.enhancer_end.to_numpy(), g.gene.to_numpy()) for c, g in cr.groupby("chrom")}
    cols = ["studyLocusId", "studyId", "chromosome", "position", "variantId", "pValueMantissa", "pValueExponent", "confidence", "locus"]
    allst = set().union(*[u[0] for u in universes.values()])
    cs = pds(OT / "credible_set_25.12", cols, pc.field("studyId").isin(list(allst)))
    cs = cs[cs.confidence.str.startswith("SuSiE")].copy()
    cs["log10p"] = np.log10(cs.pValueMantissa.astype(float).clip(lower=1e-300)) + cs.pValueExponent
    cs["vars"] = cs["locus"].apply(lambda L: [(x["variantId"], float(x["posteriorProbability"] or 0)) for x in L] if L is not None else [])
    cs = cs.drop(columns=["locus"])
    l2g = pds(OT, ["studyLocusId", "geneId", "score"])
    from pyliftover import LiftOver
    lo = LiftOver(str(Path.home() / ".pyliftover" / "hg38ToHg19.over.chain.gz"))
    meta = {"source_meta": smeta}
    for uname, (studies, pop) in universes.items():
        u = cs[cs.studyId.isin(studies) & (cs.log10p <= np.log10(5e-8))].copy()
        u["efo"] = u.studyId.map(study_efo)
        u = u.explode("efo").dropna(subset=["efo"])
        groups = []
        for (efo, ch), g in u.groupby(["efo", "chromosome"]):
            g = g.sort_values("position").reset_index(drop=True)
            P = g.position.to_numpy(); order = np.argsort(g.log10p.to_numpy(), kind="mergesort")
            kept = []
            for i in order:
                if all(abs(P[i] - P[k]) > W for k in kept):
                    kept.append(i)
            groups.append((efo, str(ch), P, g.studyLocusId.to_numpy(), g.vars.tolist(), g.variantId.to_numpy(), sorted(kept)))

        def neighbours(P, i):
            lo_, hi_ = np.searchsorted(P, P[i] - W), np.searchsorted(P, P[i] + W, side="right")
            return [j for j in range(lo_, hi_) if j != i]
        need = set(); leads = set(); need19 = {}
        for efo, ch, P, SL, V, LV, kept in groups:
            for i in kept:
                leads.add(LV[i])
                need |= {v for v, p in V[i] if p > 0.5}
                for j in neighbours(P, i):
                    need |= {v for v, p in V[j] if p > 0.5}
                for v, p in V[i]:
                    r = lo.convert_coordinate(f"chr{ch}", int(v.split("_")[1]))
                    if r:
                        need19.setdefault(ch, set()).add(int(r[0][1]))
        coding = coding_variant_genes(need)
        maf = lead_maf(leads, pop)
        c2g = cs2g_table(need19, cs2g_idpos(need19))  # Amendment 7 D1
        sls = {SL[i] for efo, ch, P, SL, V, LV, kept in groups for i in kept}
        l2g_u = l2g[l2g.studyLocusId.isin(sls)]
        l2g_by = {k: dict(zip(g.geneId, g.score)) for k, g in l2g_u.groupby("studyLocusId")}
        recs = []
        for efo, ch, P, SL, V, LV, kept in groups:
            cand = by_chr.get(ch)
            if cand is None:
                continue
            t = cand.tss.to_numpy()
            for i in kept:
                pos = int(P[i]); vars_ = V[i]
                sub = cand.iloc[np.searchsorted(t, pos - W):np.searchsorted(t, pos + W, side="right")]
                if len(sub) == 0:
                    continue
                C = list(sub.gene); Cs = set(C)
                dt = np.abs(sub.tss.to_numpy() - pos)
                order = np.argsort(dt, kind="mergesort")
                ranks = {}
                for r_, j in enumerate(order):
                    ranks.setdefault(int(dt[j]), []).append(C[j])
                dists = sorted(ranks)
                near = [ranks[dists[k]] for k in range(min(3, len(dists)))] + [[]] * (3 - min(3, len(dists)))
                gb = np.where((sub.start.to_numpy() <= pos) & (pos <= sub.end.to_numpy()), 0,
                              np.minimum(np.abs(sub.start.to_numpy() - pos), np.abs(sub.end.to_numpy() - pos)))
                near_body = [C[j] for j in np.nonzero(gb == gb.min())[0]]
                dens = int(((np.abs(cand.tss.to_numpy() - pos)) <= 100_000).sum())
                vset = {v for v, _ in vars_}
                vpos = [int(v.split("_")[1]) for v in vset]
                calls = {"burden": burden.get(efo, set()) & Cs, "clingen": clingen_f(efo) & Cs, "chembl": chembl_f(efo) & Cs}
                cg = set()
                if ch in cr_by_chr and vpos:
                    vp = np.array(vpos); es, ee, eg = cr_by_chr[ch]
                    for a, b, gg in zip(es, ee, eg):
                        if ((vp >= a) & (vp <= b)).any():
                            cg.add(gg)
                calls["crispri"] = cg & Cs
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
                calls["coding_own"] = own & Cs; calls["coding_ind"] = ind & Cs
                # raters
                sc = l2g_by.get(SL[i], {})
                scC = {g: s for g, s in sc.items() if g in Cs}
                l2g_top = sorted(g for g, s in scC.items() if s == max(scC.values())) if scC else []
                cscore = {}
                for v, p in vars_:
                    r = lo.convert_coordinate(f"chr{ch}", int(v.split("_")[1]))
                    if not r:
                        continue
                    for sym, s in c2g.get((ch, int(r[0][1])), []):
                        g = sym2g.get(sym)
                        if g in Cs:
                            cscore[g] = cscore.get(g, 0.0) + p * s
                cs2g_top = sorted(g for g, s in cscore.items() if s == max(cscore.values()) and s > 0) if cscore else []
                width = (max(vpos) - min(vpos)) if vpos else 0
                recs.append({"locus": f"{efo}:{ch}:{pos}", "studyLocusId": SL[i], "lead_variant": LV[i], "efo": efo,
                             "trait_class": ta.get(efo, "none"), "chrom": ch, "pos": pos, "candidates": C,
                             "n_candidates": len(C), "gene_density_100kb": dens, "d_nearest_tss": int(dists[0]),
                             "lead_maf": maf.get(LV[i], np.nan), "cs_size": len(vset), "cs_width": int(width),
                             "nearest1": near[0], "nearest2": near[1], "nearest3": near[2], "nearest_body": near_body,
                             **{f"call_{s}": sorted(v) for s, v in calls.items()},
                             "l2g_top": l2g_top, "l2g_n_scored": len(scC), "cs2g_top": cs2g_top})
        L = pd.DataFrame(recs)
        L.to_parquet(OUT / f"loci_{uname}.parquet", index=False)
        meta[uname] = {"n_loci": int(len(L)), "n_traits": int(L.efo.nunique()), "lead_maf_missing": int(L.lead_maf.isna().sum()),
                       "loci_with_l2g_top": int((L.l2g_top.str.len() > 0).sum()), "loci_with_cs2g_top": int((L.cs2g_top.str.len() > 0).sum()),
                       "calls_any": {s: int((L[f"call_{s}"].str.len() > 0).sum()) for s in calls},
                       "calls_single": {s: int((L[f"call_{s}"].str.len() == 1).sum()) for s in calls}}
        print(uname, json.dumps(meta[uname]), flush=True)
    json.dump(meta, open(OUT / "build_meta.json", "w"), indent=1, default=int)


if __name__ == "__main__":
    main()
