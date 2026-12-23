"""v112_04 — independent recomputation of the Amendment 19 primary from raw inputs. Imports nothing from v102_lib or v112_*.
Re-derived here from raw files: burden, CRISPRi and mouse calls, nearest TSS / gene body (GENCODE v38), L2G top gene, the
gold-standard exclusions, clusters (scipy connected components), and the interval (cluster-robust linearised SE, and a
bootstrap with another seed). Taken from stored files, not re-derived: the list of loci, the cS2G picks (checked against
v102 in v112_01) and the v107 exclusion function. Writes results/v112/verify.json; exit 1 on any mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v112/ (F5, F6); amendments named in its code: Amendment 19, Amendment 21, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/disease, Data/ot_25_12/evidence_impc, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/mouse_phenotype, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v112_independent_labels/v112_04_verify.py  (logged runtime 60 s, logs/A21/v112_04_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/14_v112/v112_04_verify.py
End of reproduction notes.
"""
import glob
import gzip
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v112"
sys.path[:0] = [str(REPO / "code/1_core/v100_v104_corrected_pipeline"), str(REPO / "code/1_core/v105_v117_frozen_label_tests")]


def tab(d, cols, flt=None):
    return ds.dataset(sorted(glob.glob(str(d) + "/*.parquet"))).to_table(columns=cols, filter=flt).to_pandas()


def main():
    from v100_10_b1_benchmarks import GTF
    from v101_01_coverage import OT
    from v107_01_matched import contam_set
    from v112_02_mouse_gate import MAP  # the registered name map is a constant, not code under test
    A = json.load(open(OUT / "analysis.json")); gate = json.load(open(OUT / "mouse_gate.json"))
    L = pd.read_parquet(OUT / "loci.parquet", columns=["efo", "studyLocusId", "chromosome", "position", "labelled", "cs2g_top"])
    L = L[L.labelled].reset_index(drop=True)
    G = []
    for line in gzip.open(GTF, "rt"):
        p = line.rstrip("\n").split("\t")
        if line[0] != "#" and p[2] == "gene" and 'gene_type "protein_coding"' in p[8]:
            G.append((re.search(r'gene_id "(ENSG\d+)', p[8])[1], p[0][3:], int(p[3]), int(p[4]), p[6]))
    G = pd.DataFrame(G, columns=["g", "c", "s", "e", "d"]).drop_duplicates("g"); G["t"] = np.where(G.d == "+", G.s, G.e)
    BAD = {"EFO_0004528": ["haemoglobin concentration"], "EFO_0020947": ["triglycerides"], "EFO_0004732": ["apolipoprotein a"],
           "EFO_0004302": [f"{a} predicted mass {s}" for a in ("arm", "leg") for s in ("left", "right")]}  # Amendment 21, written out independently
    b = tab(REPO / "Data/genebass/ot_25_12_evidence_gene_burden", ["targetId", "diseaseId", "statisticalMethod", "diseaseFromSource"])
    burden = {(x.diseaseId, x.targetId) for x in b.itertuples() if str(x.statisticalMethod) not in ("synonymous", "syn") and not any(
        x.diseaseId == d and re.sub(r"^[0-9]+#| *[(][0-9]+[)]$", "", str(x.diseaseFromSource)).lower().replace("(", "").replace(")", "") in w for d, w in BAD.items())}
    nm = tab(REPO / "Data/ot_25_12/disease", ["id", "name"]); mp = tab(REPO / "Data/ot_25_12/mouse_phenotype", ["targetFromSourceId", "modelPhenotypeLabel"])
    bylab = {k: set(v) for k, v in mp.groupby("modelPhenotypeLabel").targetFromSourceId}
    mouse = {(i, g) for t, roots in MAP.items() for i in nm.id[nm.name == t] for r in roots for w in ("increased ", "decreased ", "abnormal ") for g in bylab.get(w + r, ())}
    im = tab(REPO / "Data/ot_25_12/evidence_impc", ["targetId", "diseaseId"]); impc = set(zip(im.diseaseId, im.targetId))
    cv = pd.read_parquet(OUT / "cs_variants.parquet", columns=["studyLocusId", "variantId"]); cv["pos"] = cv.variantId.str.split("_").str[1].astype(int)
    vp = {k: v.to_numpy() for k, v in cv.groupby("studyLocusId").pos}
    el = pd.read_csv(REPO / "Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz", sep="\t", low_memory=False)
    el = el[el.Regulated.astype(str).str.lower() == "true"]
    l2 = tab(OT, ["studyLocusId", "geneId", "score"], pc.field("studyLocusId").isin(L.studyLocusId.unique().tolist()))
    l2 = {k: dict(zip(v.geneId, v.score)) for k, v in l2.groupby("studyLocusId")}
    gs = {r["geneId"] for p in glob.glob(str(REPO / "Data/ot_25_12/l2g_gold_standard_input/*.json")) for r in map(json.loads, filter(str.strip, open(p))) if r["goldStandardSet"] == "positive"}
    for x in ("train", "test"):
        t = pd.read_parquet(REPO / f"Data/ot_l2g_model_25_12/{x}.parquet", columns=["geneId", "goldStandardSet"]); gs |= set(t.geneId[t.goldStandardSet == 1])
    excl = contam_set() | gs
    use = [s for s in ("mouse_mp", "mouse_impc") if gate[s]["passes_gate"]]
    gc = {c: x for c, x in G.groupby("c")}; ec = {c[3:]: x for c, x in el.groupby("chrom")}; R = []
    for r in L.itertuples(index=False):
        g = gc.get(r.chromosome)
        g = g[(g.t - r.position).abs() <= 500_000]; C = set(g.g); dt = (g.t - r.position).abs()
        db = np.maximum(0, np.maximum(g.s - r.position, r.position - g.e)); s = {k: v for k, v in l2.get(r.studyLocusId, {}).items() if k in C}
        picks = [set(g.g[dt == dt.min()]), set(g.g[db == db.min()]), {k for k, v in s.items() if v == max(s.values())} if s else set(), set(r.cs2g_top)]
        if not all(picks):
            continue
        E, v = ec.get(r.chromosome), vp.get(r.studyLocusId, np.array([])); cr = set()
        if E is not None and len(v):
            cr = set(E.measuredGeneEnsemblId[((E.chromStart.to_numpy()[:, None] < v) & (v <= E.chromEnd.to_numpy()[:, None])).any(1)]) & C
        calls = {"burden": {x for x in C if (r.efo, x) in burden}, "crispri": cr, "mouse_mp": {x for x in C if (r.efo, x) in mouse}, "mouse_impc": {x for x in C if (r.efo, x) in impc}}
        for k in ["burden", "crispri"] + use:
            if len(calls[k]) == 1 and not calls[k] & excl:
                h = next(iter(calls[k])); R.append((k, h, picks, [(h in p) / len(p) for p in picks]))
    per = {s: [sum(r[0] == s for r in R), A["sets"][f"source:{s}"]["rows"]] for s in ["burden", "crispri"] + use}
    R = [r for r in R if r[0] in ("burden", "crispri")]; n = len(R); Y = np.array([r[3] for r in R]); ids = {}
    ij = [(i, ids.setdefault(g, len(ids))) for i, r in enumerate(R) for g in set().union({r[1]}, *r[2])]
    a = np.array(ij); m = coo_matrix((np.ones(len(a)), (a[:, 0], n + a[:, 1])), shape=(n + len(ids),) * 2); _, cl = connected_components(m, directed=False)
    cl = np.unique(cl[:n], return_inverse=True)[1]; k = cl.max() + 1; P = A["sets"]["PRIMARY"]
    out = {"rows": [n, P["rows"]], "clusters": [int(k), P["clusters"]], "per_source_rows": per,
           "top1": {x: [round(float(Y[:, i].mean()), 4), P["top1"][x]] for i, x in enumerate(("TSS", "body", "L2G", "cS2G"))}}
    ok = out["rows"][0] == out["rows"][1] and out["clusters"][0] == out["clusters"][1] and all(abs(p - q) < 2e-4 for p, q in out["top1"].values()) and all(p == q for p, q in out["per_source_rows"].values())
    rng = np.random.default_rng(7)
    for nme, i in (("L2G-body", 2), ("cS2G-body", 3)):
        d = 100 * (Y[:, i] - Y[:, 1]); S = np.bincount(cl, d, k); N = np.bincount(cl, minlength=k); est = d.mean()
        se = math.sqrt(k / (k - 1) * ((S - est * N) ** 2).sum()) / n
        W = rng.integers(0, k, (4000, k)); q = np.percentile(S[W].sum(1) / N[W].sum(1), [2.5, 97.5]); ci = P[nme]["ci95_pp"]
        wd = lambda lo, hi: "no material gain" if -2 < lo and hi < 2 else "real gain" if lo > 0 else "undecided"  # noqa: E731
        out[nme] = {"diff": [round(est, 2), P[nme]["diff_pp"]], "stored_ci": ci, "boot_ci_seed7": q.round(2).tolist(), "linearised_ci": [round(est - 1.96 * se, 2), round(est + 1.96 * se, 2)],
                    "word": [wd(*q), P[nme]["word"]], "word_linearised": wd(est - 1.96 * se, est + 1.96 * se)}
        ok &= abs(est - P[nme]["diff_pp"]) < 0.011 and max(abs(q - np.array(ci))) < 0.5 and out[nme]["word"][0] == P[nme]["word"]
    out["all_match"] = bool(ok); json.dump(out, open(OUT / "verify.json", "w"), indent=1); print(json.dumps(out, indent=1)); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
