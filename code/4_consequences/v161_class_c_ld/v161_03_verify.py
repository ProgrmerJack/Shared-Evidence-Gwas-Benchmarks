"""v161_03 — separate recomputation of v161_01 / v161_02 (analysable calls, LD-class shares by max and nearest r^2, the 0.5 sensitivity, the positive control, the word, the GTEx-liver share). Imports nothing from v161, v152 or v136 code.
Own steps: class c calls from v155 classes.parquet (ARIC_AA left out); protein leads from the v158 error map; encoding-gene eQTL leads from the Open Targets 25.12 study and credible-set tables read here (kinds eqtl / sceqtl, not trans,
lead within 1 Mb of the signal position); control leads from coloc.parquet (GTEx eQTL, cis, h4 >= 0.8, called gene) and the credible-set table; own liftover call; own .bim matching; genotypes decoded with numpy.unpackbits;
r^2 from own covariance formula; own gene weights, 1 Mb blocks over the pooled signals, bootstrap (5,000 replicates, other seed). Counts must be equal, point estimates within 0.05 points, the word equal.
Writes results/v161_class_c_ld/verify.json; exit 1 if not verified.
Run: RUN_LOG_DIR=logs/v161 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v161_03_verify .venv/bin/python code/4_consequences/v161_class_c_ld/v161_03_verify.py
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
from pyliftover import LiftOver

R = Path(__file__).resolve().parents[3]; O = R / "results/v161_class_c_ld"; OTX = Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction"; NB = 5000; RNG = 9161
LDD = next(d for d in (R / "data_cache/v149_mr_protocol/ld/1000G_EUR_Phase3_plink", R / "data_cache/v161_class_c_ld/ld/1000G_EUR_Phase3_plink") if (d / "1000G.EUR.QC.1.bed").exists())


def cs(flt):
    return ds.dataset(sorted(glob.glob(str(OTX / "credible_set_25.12/*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "studyId", "variantId", "chromosome", "position", "isTransQtl"], filter=flt).to_pandas()


def main():
    C = pd.read_parquet(R / "results/v155_error_classes/classes.parquet"); C = C[(C.cls == "c") & ~C.studyLocusId.str.startswith("ARIC_AA|")].copy(); M = pd.read_csv(R / "results/v158_error_map/error_map.tsv", sep="\t").set_index(["set", "studyLocusId"])["lead variant"]
    C["pl"] = [M[(a, b)] for a, b in zip(C.set, C.studyLocusId)]; C["key"] = C.set + "|" + C.gene_set
    st = ds.dataset(sorted(glob.glob(str(OTX / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "geneId", "projectId", "studyType", "biosampleId"]).to_pandas(); st = st[st.studyType.isin(["eqtl", "sceqtl"]) & st.geneId.isin(set(C.truth))].drop_duplicates("studyId")
    E = cs(pc.field("studyId").isin(pa.array(sorted(st.studyId)))); E = E[E.isTransQtl != True].merge(st, on="studyId")  # noqa: E712
    enc = {}
    for t, g in E.groupby("geneId"):
        enc[t] = g
    near, liver = {}, {}
    for r in C.itertuples():
        g = enc.get(r.truth); g = g[(g.chromosome.astype(str) == str(r.chromosome)) & ((g.position - r.position).abs() <= 1_000_000)] if g is not None else g
        near[(r.set, r.studyLocusId)] = sorted(set(g.variantId)) if g is not None else []; liver[(r.set, r.studyLocusId)] = bool(g is not None and ((g.projectId == "GTEx") & (g.biosampleId == "UBERON_0001114")).any())
    ctl = {}
    for w, folder in ((0, R / "results/v136_real_errors"), (1, R / "results/v138_replication")):
        x = C[C.set == ("first protein set (UKB-PPP, Sun 2018)", "replication (ARIC, MESA, EPIC)")[w]]; c = pd.read_parquet(folder / "coloc.parquet", columns=["studyLocusId", "right", "geneId", "kind", "project", "cis", "h4"])
        c = c[(c.kind == "eqtl") & (c.project == "GTEx") & c.cis & (c.h4 >= .8)].merge(x[["set", "studyLocusId", "called"]], left_on=["studyLocusId", "geneId"], right_on=["studyLocusId", "called"]); lv = cs(pc.field("studyLocusId").isin(pa.array(sorted(set(c.right))))).set_index("studyLocusId").variantId
        for a, b, rr in zip(c.set, c.studyLocusId, c.right):
            if rr in lv.index:
                ctl.setdefault((a, b), set()).add(lv[rr])
    lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); allv = set(C.pl) | {v for x in near.values() for v in x} | {v for x in ctl.values() for v in x}; bim = {}; loc = {}
    for v in allv:
        p = str(v).split("_")
        if len(p) != 4 or not p[1].isdigit() or p[0] not in {str(i) for i in range(1, 23)}:
            continue
        q = lo.convert_coordinate("chr" + p[0], int(p[1]) - 1)
        if not q or q[0][0] != "chr" + p[0]:
            continue
        if p[0] not in bim:
            b = pd.read_csv(LDD / f"1000G.EUR.QC.{p[0]}.bim", sep="\t", header=None, names=["c", "s", "g", "pos", "a1", "a2"], dtype=str); b["row"] = np.arange(len(b)); b["al"] = [tuple(sorted((x, y))) for x, y in zip(b.a1, b.a2)]; bim[p[0]] = b.groupby(["pos", "al"]).row.first().to_dict()
        hit = bim[p[0]].get((str(q[0][1] + 1), tuple(sorted((p[2], p[3])))))
        if hit is not None:
            loc[v] = (p[0], int(hit))
    n = sum(1 for _ in open(LDD / "1000G.EUR.QC.1.fam")); nb = (n + 3) // 4; G = {}
    for ch in sorted({c for c, _ in loc.values()}):
        with open(LDD / f"1000G.EUR.QC.{ch}.bed", "rb") as f:
            for v, (c, i) in loc.items():
                if c == ch:
                    f.seek(3 + i * nb); bits = np.unpackbits(np.frombuffer(f.read(nb), np.uint8), bitorder="little").reshape(-1, 2)[:n]; code = bits[:, 0] + 2 * bits[:, 1]; G[v] = np.where(code == 1, np.nan, np.where(code == 0, 2.0, np.where(code == 2, 1.0, 0.0)))
    def r2(a, b):
        x, y = G[a], G[b]; k = np.isfinite(x) & np.isfinite(y)
        if k.sum() < 50:
            return np.nan
        x, y = x[k] - x[k].mean(), y[k] - y[k].mean(); d = (x @ x) * (y @ y); return float((x @ y) ** 2 / d) if d > 0 else np.nan
    out = []
    for r in C.itertuples():
        k = (r.set, r.studyLocusId); e = [v for v in near[k] if v in loc]; c = [v for v in ctl.get(k, ()) if v in loc]; mx = nr = cr = np.nan
        if r.pl in loc and e:
            rr = np.array([r2(r.pl, v) for v in e]); mx = np.nanmax(rr) if np.isfinite(rr).any() else np.nan; p0 = int(r.pl.split("_")[1]); nr = rr[np.argmin([abs(int(v.split("_")[1]) - p0) for v in e])]
        if r.pl in loc and c:
            rc = np.array([r2(r.pl, v) for v in c]); cr = np.nanmax(rc) if np.isfinite(rc).any() else np.nan
        out.append((mx, nr, cr, liver[k]))
    C[["mx", "nr", "cr", "liver"]] = pd.DataFrame(out, index=C.index); C = C.reset_index(drop=True)
    def boot(X, v):
        X = X.reset_index(drop=True); w = 1 / X.key.map(X.key.value_counts()).to_numpy(); u, bi = np.unique(X.block, return_inverse=True); Mx = np.random.default_rng(RNG).multinomial(len(u), np.full(len(u), 1 / len(u)), NB); num, den = np.bincount(bi, np.asarray(v, float) * w, len(u)), np.bincount(bi, w, len(u)); return 100 * num.sum() / den.sum(), np.percentile(100 * (Mx @ num) / (Mx @ den), [2.5, 97.5])
    Q = C[np.isfinite(C.mx)]; S = json.load(open(O / "analysis.json")); res = {"calls analysable (own, stored)": [len(Q), S["calls analysable"]], "rows": {}}; ok = len(Q) == S["calls analysable"]
    cls = lambda m: np.where(m >= .8, "same signal", np.where(m >= .1, "ambiguous", "distinct"))  # noqa: E731
    own = {}
    for c in ("same signal", "ambiguous", "distinct"):
        own[f"max r^2: {c}"] = (boot(Q, cls(Q.mx) == c), S["PRIMARY: max r^2, shares %"][c]["est"])
    qn = Q[np.isfinite(Q.nr)]
    for c in ("same signal", "ambiguous", "distinct"):
        own[f"nearest r^2: {c}"] = (boot(qn, cls(qn.nr) == c), S["secondary: nearest-lead r^2, shares %"][c]["est"])
    own["max r^2 >= 0.5"] = (boot(Q, Q.mx >= .5), S["sensitivity: max r^2 >= 0.5, share %"]["est"]); qc = C[np.isfinite(C.cr)]; own["control r^2 >= 0.8"] = (boot(qc, qc.cr >= .8), S["positive control: called gene's colocalising GTEx lead"]["share with r^2 >= 0.8, %"]["est"])
    own["GTEx liver set within 1 Mb"] = (boot(C, C.liver), S["descriptive: encoding gene has a GTEx liver eQTL set within 1 Mb, share % (all analysed calls)"]["est"])
    for k, ((e, ci), s) in own.items():
        m = abs(e - s) <= .05; ok &= m; res["rows"][k] = {"own": float(e), "own interval": [float(x) for x in ci], "stored": s, "match": bool(m)}
    sm, dm = res["rows"]["max r^2: same signal"]["own"], res["rows"]["max r^2: distinct"]["own"]; wd = "class c is mostly one signal split by fine-mapping; the mechanism claim does not stand" if sm >= 50 else "class c is mostly distinct signals" if dm >= 50 else "mixed"
    res["word (own, stored)"] = [wd, S["word"]]; res["control calls (own, stored)"] = [len(qc), S["positive control: called gene's colocalising GTEx lead"]["calls"]]; ok &= wd == S["word"] and len(qc) == res["control calls (own, stored)"][1]
    res["verified"] = bool(ok); json.dump(res, open(O / "verify.json", "w"), indent=1); print(json.dumps(res, indent=1)); print("VERIFIED" if ok else "NOT VERIFIED"); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
