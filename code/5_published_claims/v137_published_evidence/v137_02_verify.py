"""v137_02 — separate code for Amendment 45. Shares no function with v137_01: labels rebuilt with plain Python, average precision from scikit-learn, votes re-parsed cell by cell with openpyxl, own bootstrap. Writes results/v137_published_evidence/verify.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v137_published_evidence/ (F58); amendments named in its code: Amendment 45.
  Inputs from earlier results (paths written in this file or its imports): v129_true_value.
  Raw inputs named in this file or its imports: Data/aragam2022_supp/MOESM4.xlsx, Data/mountjoy2021_supp/41588_2021_945_MOESM2_ESM.xlsx, Data/otg_22_09/l2g.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/5_published_claims/v137_published_evidence/v137_02_verify.py  (logged runtime 13 s, logs/v137/v137_02b.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/31_v137/v137_02_verify.py
End of reproduction notes.
"""
import collections
import glob
import json
import os
import random
from pathlib import Path

import numpy as np
import openpyxl
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.metrics import average_precision_score

R = Path(__file__).resolve().parents[3]; O = R / "results/v137_published_evidence"; a = json.load(open(O / "analysis.json")); out = {}; P0 = 445 / 6960
wb = openpyxl.load_workbook(R / "Data/mountjoy2021_supp/41588_2021_945_MOESM2_ESM.xlsx", read_only=True); rows = list(wb["8-Gold-standard genes"].values); H = {h: i for i, h in enumerate(rows[0])}; gold = [(str(r[H["Study ID"]]), str(r[H["Chr (build 38)"]]).removesuffix(".0"), int(r[H["Pos (build 38)"]]), str(r[H["Ref allele"]]), str(r[H["Alt allele"]]), r[H["Gene ID"]]) for r in rows[1:] if r[H["Gene ID"]]]
# labels of the new set, rebuilt
pan = pq.read_table(R / "results/v129_true_value/panel.parquet", columns=["id", "studyId", "trait", "gene", "type", "susie", "trait_chance", "trait_labels"]).to_pylist(); keep = [r for r in pan if r["susie"] and (r["type"] == "crispri" or float(r["trait_chance"]) / float(r["trait_labels"]) <= 0.25)]
by = collections.defaultdict(set); [by[(r["id"], r["trait"])].add(r["gene"]) for r in keep]; gg = {g[5] for g in gold}; keep = [r for r in keep if len(by[(r["id"], r["trait"])]) == 1 and r["gene"] not in gg]; ids = {r["id"] for r in keep}; lead = {}
for f in glob.glob(os.environ.get("OT_2512", os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ot_25_12_l2g_prediction") + "/credible_set_25.12/**/*.parquet", recursive=True):
    t = pq.read_table(f, columns=["studyLocusId", "variantId"]).to_pydict(); lead.update({i: v for i, v in zip(t["studyLocusId"], t["variantId"]) if i in ids})
genes, studies = collections.defaultdict(set), collections.defaultdict(set)
for r in keep:
    genes[lead[r["id"]]].add(r["gene"]); studies[lead[r["id"]]].add(r["studyId"])
genes = {k: next(iter(v)) for k, v in genes.items() if len(v) == 1}
pos = {int(k.split("_")[1]) for k in genes} | {g[2] for g in gold}; C = ["y_proba_logi_distance", "y_proba_logi_molecularQTL", "y_proba_full_model"]; S = collections.defaultdict(list)
import pyarrow as pa  # noqa: E402
for f in sorted(glob.glob(str(R / "Data/otg_22_09/l2g/*.parquet"))):
    t = pq.read_table(f, columns=["study_id", "chrom", "pos", "ref", "alt", "gene_id", *C]); t = t.filter(pc.is_in(t["pos"], pa.array(sorted(pos))))
    for r in t.to_pylist():
        S[(r["study_id"], f"{r['chrom']}_{r['pos']}_{r['ref']}_{r['alt']}")].append((r["gene_id"], *[r[c] for c in C]))
at = collections.defaultdict(set); [at[k[1]].add(k[0]) for k in S]; new, old = {}, {}
for v, g in genes.items():
    if v in at:
        same = sorted(at[v] & studies[v]); new[((same or sorted(at[v]))[0], v)] = {g}
for s, c, p, r_, al, g in gold:
    for v in (f"{c}_{p}_{r_}_{al}", f"{c}_{p}_{al}_{r_}"):
        if (s, v) in S:
            old.setdefault((s, v), set()).add(g); break


def build(L):
    y, X, u = [], [], []
    for k, g in L.items():
        if any(r[0] in g for r in S[k]):
            for r in S[k]:
                y.append(r[0] in g); X.append(r[1:]); u.append(min(g))
    return np.array(y), np.array(X, float), np.unique(u, return_inverse=True)[1]


def V(D, w):
    y, X, _ = D; q = w * y.sum() * 0 + w; p = q[y].sum() / q.sum(); q = np.where(y, q, q * p / (1 - p) * (1 - P0) / P0); return np.array([average_precision_score(y, X[:, j], sample_weight=q) - P0 for j in range(X.shape[1])])


def bs(D, n, seed):
    r = np.random.RandomState(seed); m = D[2].max() + 1; return np.array([V(D, r.multinomial(m, np.ones(m) / m)[D[2]].astype(float)) for _ in range(n)])


N, Q = build(new), build(old); F = pq.read_table(O / "labels_mountjoy.parquet", columns=["lead", "gene", "study"]).to_pylist(); out["labels_equal"] = {(r["study"], r["lead"], r["gene"]) for r in F} == {(k[0], k[1], next(iter(g))) for k, g in new.items()}; out["labels"] = len(new)
vn, vq = V(N, np.ones(len(N[0]))), V(Q, np.ones(len(Q[0]))); bn, bq = bs(N, 2000, 11), bs(Q, 2000, 12); A = a["A"]["primary"]; res = {}
for j, c in enumerate(("distance", "molecularQTL", "full")):
    z = bn[:, j] / bq[:, j]; res[c] = {"R": vn[j] / vq[j], "ci": [float(np.percentile(z, q)) for q in (2.5, 97.5)], "first": [A[c]["R"], A[c]["ci"]]}
z = (bn[:, 1] / bq[:, 1]) / (bn[:, 0] / bq[:, 0]); res["relative"] = {"R": vn[1] / vq[1] / (vn[0] / vq[0]), "ci": [float(np.percentile(z, q)) for q in (2.5, 97.5)], "first": [A["QTL_relative_to_distance"]["R"], A["QTL_relative_to_distance"]["ci"]]}; out["A"] = res
out["A_ok"] = all(abs(r["R"] - r["first"][0]) < 0.005 and max(abs(x - y) for x, y in zip(r["ci"], r["first"][1])) < 0.04 for r in res.values())
# claim B
ws = list(openpyxl.load_workbook(R / "Data/aragam2022_supp/MOESM4.xlsx", read_only=True)["ST31"].values)[4:]; ws = [r for r in ws if r[7]]


def g(cell):
    s, d = "", 0
    for ch in str(cell or ""):
        d += ch == "("; s += ch if d == 0 else ""; d -= ch == ")"
    return {x.strip().strip("*").strip() for x in s.replace(";", ",").replace("/", ",").split(",")} - {"", "-", "NA", "nan"}


slot = {"nearest": [7], "wes": [8], "monogenic": [9], "drug_mr": [10], "pav": [11], "pops": [12, 13], "eqtl": [14, 15, 16, 17], "mouse": [18]}; rows = [{k: set().union(*[g(r[i]) for i in v]) for k, v in slot.items()} for r in ws]; out["B"] = {}


def top(r, skip=None):
    c = collections.Counter(x for k, v in r.items() if k != skip for x in v); m = max(c.values()) if c else 0; return {x for x, n in c.items() if n == m} if m >= 2 else set()


ok = True
for k in slot:
    f = [bool(r[k] & top(r)) for r in rows if r[k] and top(r)]; l = [bool(r[k] & top(r, k)) for r in rows if r[k] and top(r, k)]; b = a["B"]["primary"][k]; out["B"][k] = {"as_published": [sum(f), len(f)], "own_vote_removed": [sum(l), len(l)]}
    ok &= [sum(f), len(f)] == [b["agree"], b["of"]] and [sum(l), len(l)] == [b["own_vote_removed"]["agree"], b["own_vote_removed"]["of"]]
random.seed(3); rel = [(bool(r["eqtl"] & top(r)), bool(top(r)) and bool(r["eqtl"]), bool(r["eqtl"] & top(r, "eqtl")), bool(top(r, "eqtl")) and bool(r["eqtl"])) for r in rows]; d = []
for _ in range(4000):
    s = random.choices(rel, k=len(rel)); d.append(sum(x[2] for x in s) / sum(x[3] for x in s))
out["B"]["eqtl_share_ci_independent_rows"] = [float(np.percentile(d, q)) for q in (2.5, 97.5)]; out["B_ok"] = bool(ok); out["all_match"] = bool(out["labels_equal"] and out["A_ok"] and out["B_ok"])
json.dump(out, open(O / "verify.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
