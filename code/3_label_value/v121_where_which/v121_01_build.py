"""v121_01 — Amendment 28 build: locus sets, confidence scores and picks. No pick is compared with a label.
Sets
  protein     GWAS of protein levels (GWAS Catalog studies in OT 25.12, SuSiE leads of v112): label = the gene that encodes the measured protein, if it is
              a candidate. NOT USED BEFORE in this project.
  metabolite  v121_00: the candidate whose protein handles the measured metabolite. NOT USED BEFORE.
  burcri      the 1,061 burden + CRISPRi rows of v112.   burcri_all  the same labels without the exclusion of training genes (for LOCO scores only).
  heldout     Open Targets 2026 held-out split with the paper's own L2G scores.
Confidence scores (one number per locus)
  geo    PRIMARY geometry rule, fixed: share of the nearest gene body in the summed contact probability of all candidates, w(d) = (max(d, 5000) + 1)^-1.024238616787792
         (distance to the gene body; power law and 5 kb floor of the Activity-by-Contact model, fitted to Hi-C contacts)
  gap    log10(second distance + 1) - log10(first + 1);  fewgenes  minus the number of candidate genes (both secondary)
  FULL, no_PQTL, GEOM, GEOMVEP  L2G 25.12 refitted leave-one-chromosome-out, mean of 5 seeds: all features; without pQTL features; distance features and
         gene counts only; these plus variant effect. Confidence = highest score, pick = gene with it.
  <arm>_near  the same model's score for the nearest gene body instead of its highest score
  rel    released L2G 25.12 (heldout: the paper's L2G 25.06).   cs2g  highest PIP-weighted cS2G score, 0 without a link.
Writes results/v121_where_which/{loci.parquet,build_meta.json}. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v121_where_which/ (F37, F38); amendments named in its code: Amendment 28.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12_study/study.parquet and 2 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v121_where_which/v121_01_build.py  (logged runtime 3 min, logs/v121/v121_01.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v121/v121_01_build.py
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
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v121_where_which"
sys.path[:0] = [str(REPO / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v112_independent_labels")]
import v113_lib as T  # noqa: E402
import v112_03_analysis as A  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import OT, coding_variant_genes, pds  # noqa: E402
from v102_01_build import cs2g_idpos, cs2g_table  # noqa: E402
from v112_01_build import read_sets  # noqa: E402

T.M.N_JOBS = 6
GAMMA, FLOOR, W, SEEDS = 1.024238616787792, 5000, 500_000, (1, 2, 3, 4, 5)
GEOM = T.FAMILIES["DIST"] + ["geneCount500kb", "proteinGeneCount500kb"]
ARMS = {"FULL": None, "no_PQTL": "drop", "GEOM": GEOM, "GEOMVEP": GEOM + T.FAMILIES["VEP"]}
nz = lambda s: re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()  # noqa: E731


def geometry(by, ch, pos):
    g = by.get(str(ch))
    if g is None:
        return None
    t = g.tss.to_numpy(); s = g.iloc[np.searchsorted(t, pos - W):np.searchsorted(t, pos + W, side="right")]
    if not len(s):
        return None
    a, b = s.start.to_numpy(), s.end.to_numpy(); d = np.where((a <= pos) & (pos <= b), 0, np.minimum(np.abs(a - pos), np.abs(b - pos))).astype(float); o = np.sort(d)
    w = (np.maximum(d, FLOOR) + 1) ** -GAMMA
    return {"cand": s.gene.tolist(), "pick_body": s.gene.to_numpy()[d == d.min()].tolist(), "geo": float(w[np.argmin(d)] / w.sum()), "gap": float(np.log10(o[1] + 1) - np.log10(o[0] + 1)) if len(o) > 1 else 9.0,
            "n_genes": len(s), "inbody": bool(d.min() == 0), "d_body": float(d.min())}


def protein_rows():
    st = pq.read_table(REPO / "Data/ot_25_12_study/study.parquet", columns=["studyId", "traitFromSource", "publicationTitle", "pubmedId"]).to_pandas()
    st = st[st.publicationTitle.fillna("").str.contains(r"protein|proteom", case=False)].dropna(subset=["traitFromSource"])
    m = {}
    for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/target/*.parquet"))):
        for r in pq.read_table(f, columns=["id", "approvedName", "approvedSymbol", "biotype", "nameSynonyms"]).to_pylist():
            if r["biotype"] == "protein_coding":
                for x in [r["approvedName"], r["approvedSymbol"]] + [d["label"] for d in r["nameSynonyms"] or []]:
                    m.setdefault(nz(x), set()).add(r["id"])
    L = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "studyId", "efo", "chromosome", "position", "candidates"]).merge(st, on="studyId")
    nm = lambda t: nz(re.sub(r"\b(protein )?levels?\b.*$", "", re.sub(r"\(X[\d._]+\)", "", t)))  # noqa: E731
    g = {t: m.get(nm(t), set()) for t in L.traitFromSource.unique()}; L["g"] = L.traitFromSource.map(g); n = len(L); L = L[L.g.str.len() == 1].copy(); L["gene"] = [next(iter(x)) for x in L.g]
    c = L[[a in set(b) for a, b in zip(L.gene, L.candidates)]].drop_duplicates("studyLocusId")
    return c[["studyLocusId", "efo", "chromosome", "position", "gene"]], {"leads_in_protein_papers": n, "protein_named": len(L), "encoding_gene_is_a_candidate": len(c), "genes": int(c.gene.nunique()), "papers": c.merge(L[["studyLocusId", "pubmedId"]].drop_duplicates("studyLocusId")).pubmedId.value_counts().to_dict()}


def main():
    G = genes_pc(); by = {c: g.sort_values("tss").reset_index(drop=True) for c, g in G.groupby("chrom")}; meta = {}; parts = []
    p, meta["protein"] = protein_rows(); parts.append(p.assign(set="protein", source="protein"))
    K = pd.read_parquet(REPO / "results/v112/loci.parquet"); pos = K[["studyLocusId", "chromosome", "position"]].drop_duplicates("studyLocusId")
    m = pd.read_parquet(OUT / "metabolite_loci.parquet").merge(pos, on="studyLocusId"); parts.append(m[["studyLocusId", "efo", "chromosome", "position", "gene"]].assign(set="metabolite", source="metabolite"))
    K = K[K.labelled].reset_index(drop=True)
    for c in list(A.R.values()) + [c for c in K if c.startswith("call_")]:
        K[c] = K[c].map(list)
    ex = A.contam_set() | A.gold()[0]
    for nm, e in (("burcri", ex), ("burcri_all", set())):
        x = A.rows(K, ["burden", "crispri"], e); parts.append(x[["studyLocusId", "efo", "chromosome", "position", "gene", "source"]].assign(set=nm))
    D = pd.concat(parts, ignore_index=True); D["l2g_training_positive"] = D.gene.isin(ex)
    Z = REPO / "Data/hpm_zenodo_23736960/data"; t = pd.read_parquet(Z / "l2g_training_set/test_v3.parquet", columns=["studyLocusId", "geneId", "goldStandardSet"]); t = t[t.goldStandardSet == 1]
    v = ds.dataset(Z / "l2g_training_set/20250625_gentropy_paper_v1", format="parquet").to_table(columns=["studyLocusId", "variantId"]).to_pandas().drop_duplicates("studyLocusId").set_index("studyLocusId").variantId
    q = t.studyLocusId.map(v).str.split("_"); H = pd.DataFrame({"studyLocusId": t.studyLocusId.to_numpy(), "efo": "", "chromosome": q.str[0].to_numpy(), "position": q.str[1].astype(int).to_numpy(), "gene": t.geneId.to_numpy(), "source": "heldout", "set": "heldout", "l2g_training_positive": False})
    D = pd.concat([D, H], ignore_index=True); gm = {}
    for c, x in D[["chromosome", "position"]].drop_duplicates().itertuples(index=False):
        gm[(c, x)] = geometry(by, c, int(x))
    ok = [gm[k] is not None for k in zip(D.chromosome, D.position)]; meta["rows_without_candidates"] = int(len(D) - sum(ok)); D = D[ok].reset_index(drop=True)
    for c in ("cand", "pick_body", "geo", "gap", "n_genes", "inbody", "d_body"):
        D[c] = [gm[k][c] for k in zip(D.chromosome, D.position)]
    D["fewgenes"] = -D.n_genes.astype(float); D["label_is_candidate"] = [g in set(c) for g, c in zip(D.gene, D.cand)]; meta["label_not_a_candidate"] = D[~D.label_is_candidate].set.value_counts().to_dict(); D = D[D.label_is_candidate].reset_index(drop=True)
    # ---- L2G refits
    O = D[D.set != "heldout"]; cand = {s: set(c) for s, c in zip(O.studyLocusId, O.cand)}; sch = dict(zip(O.studyLocusId, O.chromosome)); params, feats, _ = T.M.published_model(); T.check_families(feats)
    tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); tc = T.credible_meta(set(tr.studyLocusId)).chromosome
    fm = []
    for f in sorted(glob.glob(str(T.M.FM_DIR / "*.parquet"))):
        fm.append(pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(pa.array(sorted(cand)))).to_pandas())
    fm = pd.concat(fm, ignore_index=True); have = set(fm.studyLocusId); meta["sets_without_features"] = len(set(cand) - have)
    S = T.Scorer(fm, {k: v for k, v in cand.items() if k in have}, feats, params, tr, tr.studyLocusId.map(tc).astype(str)); S.set_chrom(sch); del fm
    for a, f in ARMS.items():
        fs = feats if f is None else [x for x in feats if x not in T.FAMILIES["PQTL"]] if f == "drop" else f
        s = np.mean([S.score(fs, sd, "loco") for sd in SEEDS], axis=0); mx = np.full(len(S.sl), -np.inf); np.maximum.at(mx, S.code, s); tops = S.tops(s); cf = dict(zip(S.sl, mx.astype(float)))
        D[f"conf_{a}"] = D.studyLocusId.map(cf); D[f"pick_{a}"] = [tops.get(x, []) for x in D.studyLocusId]
        sg = dict(zip(zip(S.sl[S.code], S.gene), s.astype(float))); D[f"conf_{a}_near"] = [max([sg.get((x, g), 0.0) for g in p], default=0.0) for x, p in zip(D.studyLocusId, D.pick_body)]; print(a, len(fs), "features done", flush=True)
    # ---- released scores
    r = pds(OT, ["studyLocusId", "geneId", "score"], pc.field("studyLocusId").isin(pa.array(sorted(cand)))); h = ds.dataset(Z / "25.06/irene_1208_l2g_predictions", format="parquet").to_table(columns=["studyLocusId", "geneId", "score"], filter=pc.field("studyLocusId").isin(pa.array(sorted(set(H.studyLocusId))))).to_pandas()
    cset = {**{k: v for k, v in cand.items()}, **{s: set(c) for s, c in zip(D.studyLocusId[D.set == "heldout"], D.cand[D.set == "heldout"])}}
    r = pd.concat([r, h], ignore_index=True); r = r[[g in cset.get(s, ()) for s, g in zip(r.studyLocusId, r.geneId)]]; mx = r.groupby("studyLocusId").score.transform("max"); b = r[r.score == mx].groupby("studyLocusId").agg(p=("geneId", list), s=("score", "max"))
    D["conf_rel"] = D.studyLocusId.map(b.s).fillna(0.0); D["pick_rel"] = [b.p.get(x, []) for x in D.studyLocusId]
    sg = dict(zip(zip(r.studyLocusId, r.geneId), r.score)); D["conf_rel_near"] = [max([sg.get((x, g), 0.0) for g in p], default=0.0) for x, p in zip(D.studyLocusId, D.pick_body)]
    # ---- cS2G and coding variants in the credible set
    V = read_sets(set(cand)); cod = coding_variant_genes(set(V.variantId)); D["coding_in_set"] = D.studyLocusId.map(V.assign(c=V.variantId.isin(cod)).groupby("studyLocusId").c.any())
    from pyliftover import LiftOver
    lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); V["chrom"] = V.variantId.str.split("_").str[0]; V["pos"] = pd.to_numeric(V.variantId.str.split("_").str[1], errors="coerce"); V = V.dropna(subset=["pos"]); V["pos"] = V.pos.astype(int); need, m19 = {}, {}
    for ch, x in V[["chrom", "pos"]].drop_duplicates().itertuples(index=False):
        z = lo.convert_coordinate(f"chr{ch}", x)
        if z:
            m19[(ch, x)] = int(z[0][1]); need.setdefault(ch, set()).add(int(z[0][1]))
    tab = cs2g_table(need, cs2g_idpos(need)); s2g = G.drop_duplicates("symbol").set_index("symbol").gene.to_dict(); sc = {}
    for s, ch, x, w in V[["studyLocusId", "chrom", "pos", "pip"]].itertuples(index=False):
        for sym, y in tab.get((ch, m19.get((ch, x))), []):
            g = s2g.get(sym)
            if g in cand[s]:
                sc.setdefault(s, {}); sc[s][g] = sc[s].get(g, 0.0) + w * y
    D["conf_cs2g"] = [max(sc[s].values()) if sc.get(s) else 0.0 for s in D.studyLocusId]; D["pick_cs2g"] = [sorted(g for g, y in sc[s].items() if y == max(sc[s].values())) if sc.get(s) else [] for s in D.studyLocusId]
    n = len(D); bad = (D.set != "heldout") & D.conf_FULL.isna(); meta["dropped_without_features"] = D[bad].set.value_counts().to_dict(); D = D[~bad].reset_index(drop=True)
    meta["rows"] = D.groupby("set").agg(loci=("gene", "size"), genes=("gene", "nunique"), training_positive_genes=("l2g_training_positive", "sum"), coding=("coding_in_set", "mean")).round(3).to_dict("index")
    D.drop(columns=["cand", "label_is_candidate"]).to_parquet(OUT / "loci.parquet", index=False); json.dump(meta, open(OUT / "build_meta.json", "w"), indent=1, default=str); print(json.dumps(meta, indent=1, default=str))
    flames()


def flames():
    """FLAMES's own ExWAS set (its calibration table; FLAMES trained on other loci) with its score; L2G and labels from the public benchmark table. Geometry from
    the gene distances given there. Loci with exactly one labelled gene."""
    P = REPO / "Data/flames/paper_analyses/benchmarking_results"; c = pd.read_csv(P / "calibration/calibration.tsv", sep="\t", usecols=["filename", "pheno", "symbol", "distance", "FLAMES_scaled", "TP"], dtype={"filename": str})
    b = pd.read_csv(P / "9_pheno/results_9_pheno.tsv", sep="\t", usecols=["filename", "phenotype", "symbol", "Overall L2G score"]).rename(columns={"phenotype": "pheno", "Overall L2G score": "l2g"})
    c = c.merge(b.drop_duplicates(["filename", "pheno", "symbol"]), on=["filename", "pheno", "symbol"], how="left"); rec = []
    for (f, p), g in c.groupby(["filename", "pheno"]):
        if g.TP.sum() != 1 or g.l2g.isna().all():
            continue
        d = g.distance.to_numpy(float); o = np.sort(d); w = (np.maximum(d, FLOOR) + 1) ** -GAMMA; l = g.l2g.fillna(0).to_numpy(); s = g.FLAMES_scaled.to_numpy(float); n = g.symbol.to_numpy(); i = d == d.min()
        rec.append({"studyLocusId": f"{p}|{f}", "gene": n[g.TP.to_numpy() == 1][0], "pick_body": n[i].tolist(), "geo": float(w[np.argmin(d)] / w.sum()), "gap": float(np.log10(o[1] + 1) - np.log10(o[0] + 1)) if len(o) > 1 else 9.0, "n_genes": len(g), "fewgenes": -float(len(g)), "inbody": bool(d.min() == 0),
                    "conf_FLAMES": float(s.max()), "pick_FLAMES": n[s == s.max()].tolist(), "conf_FLAMES_near": float(s[i].max()), "conf_rel": float(l.max()), "pick_rel": n[l == l.max()].tolist(), "conf_rel_near": float(l[i].max())})
    pd.DataFrame(rec).to_parquet(OUT / "flames.parquet", index=False); print("FLAMES loci", len(rec))


if __name__ == "__main__":
    sys.exit(main())
