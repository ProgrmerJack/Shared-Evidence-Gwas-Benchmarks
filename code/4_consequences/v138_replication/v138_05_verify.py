"""v138_05 — separate recomputation of Amendment 46. Own parsers of the raw study files, own liftover and variant matching, gene positions from the GTF, calls by the second colocalisation code (v136_06.coloc, pure loops), own cS2G scorer by position,
own named cases, weights, blocks, bootstrap and words. Nothing is imported from v138_*. NOT recomputed: L2G, rates, mislabelling, the single-ancestry MESA sets. Writes verify.json; exit 1 on mismatch.
Note 46b: alleles are matched in the order written first, then swapped, and an Olink assay listed for two genes in UKB-PPP takes the gene of its first study, as registered. With V138_IDS=rs the id that carries an rs number is preferred
(sensitivity, written to verify_rs.json, no comparison).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v138_replication/ (F65); amendments named in its code: Amendment 46, Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v113_l2g_drug, v114_l2g_matrix, v117_swap, v122_second_method, v125_qtl_new_labels, v136_real_errors.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_06/evidence/sourceId=, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12/variant, Data/ot_gold_standards and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v138_replication/v138_05_verify.py  (log logs/v138/v138_05_verify.log; runtime not recorded)
  Run: V138_IDS=rs .venv/bin/python code/4_consequences/v138_replication/v138_05_verify.py  (logged runtime 9 min, logs/v138/v138_05_verify_rs.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v138/v138_05_verify.py
End of reproduction notes.
"""
import os
RS = os.environ.get("V138_IDS") == "rs"
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

R = Path(__file__).resolve().parents[3]; O = R / "results/v138_replication"; D = R / "Data"; sys.path[:0] = [str(R / "code/4_consequences/v136_real_errors"), str(R / "code/2_evidence_sharing/v122_second_method"), str(R / "code/1_core/v100_v104_corrected_pipeline"), str(R / "code/2_evidence_sharing/v108_v119_l2g_refits")]
import v136_06_verify as V  # noqa: E402
import v122_03_verify as C2  # noqa: E402
from pyliftover import LiftOver  # noqa: E402

S7 = C2.S7


def raw():
    """{set: (study, gene, [(chrom, pos38, allele pair or rs, pip)])}, MESA all ancestries, EPIC, ARIC."""
    t = pd.read_csv(glob.glob(str(D / "pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); oid = dict(zip(t.OlinkID, t.ensembl_gene_id)); ph = dict(zip(t.pheno, t.ensembl_gene_id)); st = ds.dataset(sorted(glob.glob(str(V.Z.OT / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "geneId", "projectId"]).to_pandas(); st = st[st.projectId == "UKB_PPP_EUR"]; ukb = {}; [ukb.setdefault(next(p for p in s.split("_") if p.startswith("OID")), g) for s, g in zip(st.studyId, st.geneId)]; S = collections.defaultdict(lambda: [None, None, []]); up = LiftOver(str(D / "ucsc_chain_hg19_hg38/hg19ToHg38.over.chain.gz")); memo = {}
    import gzip
    with gzip.open(glob.glob(str(D / "pqtl_epic*/*20230125.txt.gz"))[0], "rt") as fh:
        h = {k: i for i, k in enumerate(fh.readline().rstrip("\n").split("\t"))}
        for l in fh:
            a = l.rstrip("\n").split("\t")
            if a[h["cs"]] not in ("NA", ""):
                k = (a[h["chr"]], int(a[h["pos"]])); memo.setdefault(k, (lambda r: (r[0][0][3:], r[0][1]) if r else None)(up.convert_coordinate("chr" + k[0], k[1]))); s = S[f"EPIC|{a[h['pheno']]}|{int(float(a[h['cs']]))}"]; s[0], s[1] = "EPIC", ph.get(a[h["pheno"]])
                c = memo[k] or (None, -1); s[2].append((*c, (a[h["Allele1"]].upper(), a[h["Allele2"]].upper()), float(a[h["pip"]])))
    for l in open(D / "pqtl_mesa_zenodo_15483845/cis_finemap_ALL.tsv"):
        a = l.rstrip("\n").split("\t")
        if a[0] != "gene_id":
            c, p, x, y = a[2].split(":"); s = S[f"MESA_ALL|{a[0]}|{a[1]}"]; s[0], s[1] = "MESA_ALL", oid.get(a[0]) or ukb.get(a[0]); s[2].append((c[3:], int(p), (x, y), float(a[3])))
    import openpyxl
    wb = openpyxl.load_workbook(D / "pqtl_aric_zhang2022/MOESM4_ESM.xlsx", read_only=True, data_only=True); u = collections.defaultdict(set)
    for f in glob.glob(str(D / "ot_25_12/target/*.parquet")):
        for r in ds.dataset(f, format="parquet").to_table(columns=["id", "biotype", "proteinIds", "approvedSymbol"]).to_pylist():
            if r["biotype"] == "protein_coding":
                for q in r["proteinIds"] or ():
                    if q["source"] == "uniprot_swissprot":
                        u[q["id"]].add(r["id"])
    sy = pd.read_parquet(O / "cand.parquet", columns=["gene"]).gene; sy = None
    from v100_10_b1_benchmarks import genes_pc
    sym = genes_pc().drop_duplicates("symbol").set_index("symbol").gene.to_dict()
    for anc, a, b in (("EA", "ST10.1-- fine mapping (EA)", "ST3.1--significant SOMAmer (EA)"), ("AA", "ST10.2-- fine mapping (AA)", "ST3.2--significant SOMAmer (AA)")):
        un = {r[0]: str(r[3]) for r in wb[b].iter_rows(values_only=True) if r[0]}
        for r in wb[a].iter_rows(values_only=True):
            if r[0] and str(r[0]).startswith("SeqId") and r[4] and r[5]:
                h = u.get(un.get(r[0], ""), set()); k = str(r[1]); g = next(iter(h)) if len(h) == 1 and (k not in sym or sym[k] in h) else None; s = S[f"ARIC_{anc}|{r[0]}|{r[3]}"]; s[0], s[1] = f"ARIC_{anc}", g; s[2].append((str(r[2]), int(r[4]), str(r[3]), float(r[5])))
    return S


def match(S):
    pos = pa.array(sorted({v[1] for s in S.values() for v in s[2]})); al, rs = {}, {}
    for f in glob.glob(str(D / "ot_25_12/variant/*.parquet")):
        t = ds.dataset(f, format="parquet").to_table(columns=["variantId", "chromosome", "position", "referenceAllele", "alternateAllele", "rsIds"], filter=pc.field("position").isin(pos)).to_pylist()
        for r in t:
            al[(r["chromosome"], r["position"], r["referenceAllele"], r["alternateAllele"])] = (r["variantId"], bool(r["rsIds"])); [rs.setdefault((r["chromosome"], r["position"], x), r["variantId"]) for x in r["rsIds"] or ()]
    return al, rs


def cs2g(V38, cand, near):
    """Own scorer: V38 = {locus: [(chrom, pos38, pip)]}. Returns picks with and without GTEx (None = silent)."""
    down = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); from v100_10_b1_benchmarks import genes_pc
    sym = genes_pc().drop_duplicates("symbol").set_index("symbol").gene.to_dict(); want = collections.defaultdict(list)
    for l, vs in V38.items():
        for c, p, w in vs:
            r = down.convert_coordinate("chr" + str(c), int(p)) if c else None
            if r:
                want[str(c)].append((r[0][1], l, w))
    rsf = {}
    for x in pd.read_csv(C2.CS / "allsnps.txt.gz", sep=r"\s+", header=None, usecols=[0, 1, 2], names=["s", "c", "p"], dtype=str, chunksize=2_000_000):
        x = x[~x.s.str.contains(":", regex=False)]; rsf.update(zip(x.s, x.p))
    sc = {k: collections.defaultdict(float) for k in ("with", "without")}
    for c in want:
        if not c.isdigit():
            continue
        at = collections.defaultdict(list); [at[p].append((l, w)) for p, l, w in want[c]]; d = pd.read_csv(C2.CS / f"cS2G.{c}.SGscore.gz", sep="\t", dtype=str); i = d.SNP.str.contains(":", regex=False); p = np.where(i, d.SNP.str.split(":").str[1].str.split("_").str[0], d.SNP.map(rsf)); d["p"] = pd.to_numeric(pd.Series(p), errors="coerce"); d = d[d.p.isin(set(at))]
        for s, x in d.groupby("SNP", sort=False):
            e = [(g, {a.split("=")[0]: float(a.split("=")[1]) for a in i_.strip("|").split("|")}) for g, i_ in zip(x.GENE, x.INFO)]
            for k, off in (("with", ()), ("without", ("GTeX_Finemapped",))):
                r = [sum(q[z] * S7[z] for z in q if z in S7 and z not in off) for _, q in e]; t = max(sum(r), 1.0)
                for (g, _), y in zip(e, r):
                    h = sym.get(g)
                    if y > 0 and h:
                        for l, w in at[int(x.p.iloc[0])]:
                            if h in cand[l]:
                                sc[k][(l, h)] += w * round(y / t, 3)
    out = {}
    for k, v in sc.items():
        b = collections.defaultdict(list); [b[l].append((y, g)) for (l, g), y in v.items() if y > 1e-12]; out[k] = {l: min((g for y, g in x if y >= max(a for a, _ in x) * (1 - 1e-12)), key=lambda g: near[l][g]) for l, x in b.items()}
    return out


def main():
    g = V.gtf(); S = raw(); al, rs = match(S); by = collections.defaultdict(list); [by[v[0]].append((v[3], k)) for k, v in g.items()]; P, cand, near, V38 = [], {}, {}, {}
    for s, (st, ge, vs) in S.items():
        if ge not in g:
            continue
        ids = []
        for c, p, a, w in vs:
            h = [x for x in (al.get((c, p, a[0], a[1])), al.get((c, p, a[1], a[0]))) if x] if isinstance(a, tuple) else ([(rs[(c, p, a)], True)] if (c, p, a) in rs else []); h = sorted(h, key=lambda x: not x[1]) if RS else h; ids.append(h[0][0] if h else None)
        best = max(range(len(vs)), key=lambda i: vs[i][3]); m = [i for i in range(len(vs)) if vs[i][3] == vs[best][3]]; best = min(m, key=lambda i: (ids[i] is None, ids[i] or "")); c, p = vs[best][0], vs[best][1]; b = g[ge]
        if c != b[0] or c == "X" or abs(p - b[3]) > 1e6:
            continue
        w = sorted((max(g[k][1] - p, p - g[k][2], 0), abs(t - p), k) for t, k in by[c] if abs(t - p) <= 500_000)
        if ge not in {x[2] for x in w}:
            continue
        agg = {}
        for i, v in zip(ids, vs):
            if i:
                agg[i] = max(agg.get(i, 0), v[3])
        tot = 1.0 if st.startswith("ARIC") else sum(v[3] for v in vs); cand[s] = {x[2] for x in w}; near[s] = {x[2]: i for i, x in enumerate(w)}; pos = {}
        for i, v in zip(ids, vs):
            k = i or (v[0], v[1], v[2]); pos[k] = (v[0], v[1], max(pos.get(k, (0, 0, 0))[2], v[3]))
        V38[s] = list(pos.values()); P.append({"studyLocusId": s, "study": st, "t": ge, "chromosome": c, "position": p, "locus": [{"variantId": i, "posteriorProbability": q} for i, q in agg.items()] + [{"variantId": "rest|" + s, "posteriorProbability": max(tot - sum(agg.values()), 0)}]})
    P = pd.DataFrame(P).sort_values(["chromosome", "position"]).reset_index(drop=True); L = pd.read_parquet(O / "loci.parquet"); L4 = L[L.study.isin(["EPIC", "MESA_ALL", "ARIC_EA", "ARIC_AA"])]; res = {"signals own / main": [len(P), len(L4), len(set(P.studyLocusId) & set(L4.studyLocusId))]}; print(res, flush=True)
    stu = ds.dataset(sorted(glob.glob(str(V.Z.OT / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "studyType", "projectId", "geneId"]).to_pandas().drop_duplicates("studyId").set_index("studyId"); V.KIND = {"gtex": {"eqtl"}}; C = {s: [(0, 0, x) for x in cand[s]] for s in cand}; call = V.coloc(P, stu, g, C)["gtex"]; print("calls", len(call), flush=True)
    al_, par = V.flags(P, {}); enc = dict(zip(P.studyLocusId, P.t)); pk = cs2g({s: V38[s] for s in call}, cand, near); print("picks", {k: len(v) for k, v in pk.items()}, flush=True)
    # named cases: altering variant of at least 0.5 in another candidate and none in the encoding gene, any study, Amendment 44 included (its stored flags)
    nm = set(); hit = collections.defaultdict(dict); [hit[s].__setitem__(k, v) for (s, k), v in al_.items() if k in cand.get(s, ())]
    for s, h in hit.items():
        if h.get(enc[s], 0) <= .01:
            nm |= {(enc[s], k) for k, v in h.items() if v >= .5 and k != enc[s]}
    K = pd.read_parquet(O / "cand.parquet", columns=["studyLocusId", "gene", "pip_alter", "truth"]); mo = L[~L.study.isin(["EPIC", "MESA_ALL", "ARIC_EA", "ARIC_AA"])].studyLocusId; o = pd.concat([pd.read_parquet(R / "results/v136_real_errors/cand.parquet", columns=["studyLocusId", "gene", "pip_alter", "truth"]), K[K.studyLocusId.isin(set(mo))]])
    for s, x in o[o.studyLocusId.isin(set(o.studyLocusId[o.pip_alter >= .5]))].groupby("studyLocusId"):
        t = x[x.truth].iloc[0]
        if t.pip_alter <= .01:
            nm |= {(t.gene, k) for k in x.gene[(x.pip_alter >= .5) & ~x.truth]}
    q = P[[len(call.get(s, ())) == 1 for s in P.studyLocusId]].reset_index(drop=True); q["c"] = [next(iter(call[s])) for s in q.studyLocusId]; left = np.array([(t, c) in nm for t, c in zip(q.t, q.c)]); c_, p_ = P.chromosome.to_numpy(), P.position.to_numpy(); A = json.load(open(O / "analysis.json"))["cS2G"]; ok = True
    blk = L.sort_values(["chromosome", "position"]); qL = L[["chromosome", "position"]].copy(); pts = sorted(set(zip(L.chromosome.astype(str), L.position)) | set(zip(c_, p_))); b, n, last = {}, 0, (None, 0)
    for c, p in pts:
        n += c != last[0] or p - last[1] > 1_000_000; b[(c, p)] = n; last = (c, p)
    q["block"] = [b[k] for k in zip(q.chromosome, q.position)]
    open(O / ("verify_rs_single_ids.txt" if RS else "verify_single_ids.txt"), "w").write("\n".join(f"{x}\t{int(y)}" for x, y in zip(q.studyLocusId, left)) + "\n")
    # several-gene assays (Note 46a): from the EPIC target list and the assay names of UKB-PPP
    t = pd.read_csv(glob.glob(str(D / "pqtl_epic*/*targets*"))[0], sep="\t", dtype=str); z_ = collections.defaultdict(set); [z_[a].add(b) for a, b in zip(t.OlinkID, t.ensembl_gene_id)]; several = {a for a, b in z_.items() if len(b) > 1}; u_ = ds.dataset(sorted(glob.glob(str(V.Z.OT / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "projectId", "traitFromSource"]).to_pandas()
    for a, pj, tr in u_.itertuples(index=False):
        if pj == "UKB_PPP_EUR" and "_" in str(tr).split(":")[0]:
            several.add(next(x for x in a.split("_") if x.startswith("OID")))
    several |= {p for p, o_ in zip(t.pheno, t.OlinkID) if o_ in several}; sg = np.array([s.split("|")[1] in several for s in q.studyLocusId]); A["CORRECTED PRIMARY: several-gene assays left out"] = json.load(open(O / "corrected.json"))["CORRECTED PRIMARY: several-gene assays left out"]
    for name, k in (("CORRECTED PRIMARY: several-gene assays left out", ~left & ~sg), ("PRIMARY: all four studies, named cases left out", ~left), ("nothing left out", np.ones(len(q), bool)), *[(f"study {s}", (q.study == s).to_numpy() & ~left) for s in ("EPIC", "MESA_ALL", "ARIC_EA", "ARIC_AA")]):
        z = q[k]; m = A[name]; r = {}
        for fill, key in ((True, "silence filled by the nearest gene (fixed in advance)"), (False, "silence earns nothing")):
            f = lambda w, s: pk[w].get(s) or (min(near[s], key=near[s].get) if fill else None)  # noqa: E731
            a1 = np.array([(f("with", s) == c) * 1.0 - (f("without", s) == c) for s, c in zip(z.studyLocusId, z.c)]); a2 = np.array([(f("with", s) == t) * 1.0 - (f("without", s) == t) for s, t in zip(z.studyLocusId, z.t)]); al1 = np.ones(len(z), bool); g_, bl = z.t.to_numpy(), z.block.to_numpy(); e = {x: V.stat(y[:, None], g_, bl, al1) for x, y in (("reported", a1), ("true", a2), ("overstatement", a1 - a2))}; mm = m[key]; hw = (mm["overstatement"]["ci95"][1] - mm["overstatement"]["ci95"][0]) / 2; lo, hi = e["overstatement"]["ci95"]; wd = ("replicates" if e["overstatement"]["est"] >= 1.6 else "replicates in sign, at less than half the size") if lo > 0 else "does not replicate" if hi < 1.6 else "undecided"; good = len(z) == mm["single calls"] and int((z.c != z.t).sum()) == mm["wrong"] and all(abs(e[x]["est"] - mm[x]["est"]) < 1e-6 for x in e) and max(abs(i - j) for i, j in zip(e["overstatement"]["ci95"], mm["overstatement"]["ci95"])) < .3 * hw and wd == mm["word"]; r[key] = {"rows": [len(z), mm["single calls"]], "wrong": [int((z.c != z.t).sum()), mm["wrong"]], "own": e, "main": {x: mm[x] for x in e}, "word": [wd, mm["word"]], "match": bool(good)}; ok &= good; print(name, "|", key[:20], "match" if good else "MISMATCH", r[key]["rows"], r[key]["wrong"], {x: (round(e[x]["est"], 2), round(mm[x]["est"], 2)) for x in e}, wd, flush=True)
        res[name] = r
    res["all_match"] = bool(ok)
    if RS:
        res["all_match"] = None; json.dump(res, open(O / "verify_rs.json", "w"), indent=1, default=float); print("sensitivity written"); raise SystemExit(0)
    json.dump(res, open(O / "verify.json", "w"), indent=1, default=float); print("VERIFIED" if ok else "VERIFICATION FAILED"); raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
