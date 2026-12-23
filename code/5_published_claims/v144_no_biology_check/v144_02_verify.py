"""v144_02 — separate code for Amendment 52 (openpyxl instead of pandas.read_excel, own parsing and voting): counts and follow rates F; the number of rows in both descriptive routes. Writes verify.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v144_no_biology_check/ (F67); amendments named in its code: Amendment 52.
  Run: .venv/bin/python code/5_published_claims/v144_no_biology_check/v144_02_verify.py  (logged runtime 1 s, logs/v144/v144_02_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v144/v144_02_verify.py
End of reproduction notes.
"""
import collections
import json
import re
from pathlib import Path

import openpyxl

R = Path(__file__).resolve().parents[3]; O = R / "results/v144_no_biology_check"; D = R / "Data"; a, c = json.load(open(O / "analysis.json")), json.load(open(O / "counts.json")); o = {}


def cell(v):
    if v is None:
        return set()
    s, d = "", 0
    for ch in str(v):
        d += ch == "("; s += ch if not d else ""; d -= ch == ")"
    return {x.strip(" *\n") for x in s.replace(";", ",").replace("/", ",").split(",")} - {"", "-", "NA", "nan"}


ws = [r for r in list(openpyxl.load_workbook(D / "aragam2022_supp/MOESM4.xlsx", read_only=True)["ST31"].values)[4:] if r[7]]; slot = {"n": [7], "w": [8], "m": [9], "d": [10], "p": [11], "o": [12, 13], "e": [14, 15, 16, 17], "k": [18]}
def top(r, skip=None):  # noqa: E302
    q = collections.Counter(g for k, v in slot.items() if k != skip for i in v for g in cell(r[i])); m = max(q.values(), default=0); return {g for g, n in q.items() if n == m} if m >= 2 else set()
e1 = [r for r in ws if len(set().union(*[cell(r[i]) for i in slot["e"]])) == 1]; o["Aragam: eQTL names one gene"] = len(e1); x = [r for r in e1 if cell(r[19])]; o["Aragam: ... and a consensus gene exists"] = len(x)
o["F Aragam with vote"] = [sum(bool(set().union(*[cell(r[i]) for i in slot["e"]]) & cell(r[19])) for r in x), len(x)]; y = [r for r in e1 if top(r, "e")]; o["F Aragam without vote"] = [sum(bool(set().union(*[cell(r[i]) for i in slot["e"]]) & top(r, "e")) for r in y), len(y)]
ch = list(openpyxl.load_workbook(D / "chen2023_metab_supp/MOESM4.xlsx", read_only=True)["ST5"].values); H = [str(h).strip() for h in ch[2]]; iE, iF = next(i for i, h in enumerate(H) if h.startswith("Expression relevant")), next(i for i, h in enumerate(H) if h.startswith("Effector genes"))
sp = lambda v: {g for g in re.split(r"[;, /]+", str(v)) if g and g not in ("NA", "nan", "-", "None")} if v is not None else set()  # noqa: E731
rows = [r for r in ch[3:] if r[5] is not None and r[14] is not None and len(sp(r[iE])) == 1]; o["Chen: colocalisation names one gene"] = len(rows); k = [r for r in rows if sp(r[iF])]; o["F Chen"] = [sum(bool(sp(r[iE]) & sp(r[iF])) for r in k), len(k)]
sh = list(openpyxl.load_workbook(D / "schlosser2023_supp/MOESM6.xlsx", read_only=True)["ST11"].values)[3:]; z = []
for r in sh:
    if r[3]:
        d = dict(re.findall(r"([^;()]+)\(([^)]*)\)", str(r[7]))); E = [g for g, v in d.items() if "E" in v]
        if len(E) == 1:
            z.append(E[0] == str(r[1]))
o["Schlosser: colocalisation (E) names one gene"] = len(z); o["F Schlosser"] = [sum(z), len(z)]
f = {"F Aragam with vote": "F Aragam: consensus includes the single eQTL gene", "F Aragam without vote": "F Aragam: consensus without the eQTL vote includes the eQTL gene", "F Chen": "F Chen: claim equals the single colocalised gene", "F Schlosser": "F Schlosser: claim equals the single colocalised gene"}
o["equal"] = {**{k: o[k] == c[k] for k in ("Aragam: eQTL names one gene", "Aragam: ... and a consensus gene exists", "Chen: colocalisation names one gene", "Schlosser: colocalisation (E) names one gene")}, **{k: o[k] == [a[v]["count"], a[v]["n"]] for k, v in f.items()}}; o["all_match"] = all(o["equal"].values()); json.dump(o, open(O / "verify.json", "w"), indent=1); print(json.dumps(o, indent=1))
