"""v170_01 — second reading of the papers behind the rate of v167 (which gene is named at a protein signal of the error map, papers found by variant and not by gene name).
second_reading.tsv (typed, beside this script) holds, for every such paper: the first verdict (v167); for 40 papers drawn at random (seed 20261219) a second verdict given without seeing the first; and for
all papers whether the gene was chosen in advance (the protein's own QTL used as instrument for that protein, or a candidate-gene study) or named for the locus. A paper that chose the gene in advance says
nothing about how loci are assigned, so the rate is given for the others. This split was introduced at the second reading, after the first rate was known.
Shares resample pairs (10,000 draws), as v167. One reader made all judgements. 'encoding_b' (ADH1B at the ADH1C signal, both encoding genes of the error map) counts as encoding, as in v167.
Also: the papers of v167's tier B that put the called gene forward and do not name the encoding gene as a candidate, read again in the source text; VERIFIED lists those that hold. Each paper of the rate that names only the called gene is given the reason why it is or is not such a case (from the screen's record, results/v167_paper_screen/papers.tsv).
Writes results/v170_second_reading/rate.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v170_second_reading/. Inputs: second_reading.tsv; results/v167_paper_screen/cases.tsv (r2 of the case variants) and papers.tsv (records of the screen). Run: .venv/bin/python -P code/4_consequences/v170_second_reading/v170_01_rate.py
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve(); OUT = H.parents[3] / "results/v170_second_reading"; d = pd.read_csv(H.parent / "second_reading.tsv", sep="\t", keep_default_na=False)
VERIFIED = [{"paper": "PMC12910984", "pmid": "41578317", "called gene": "ARL14EP", "encoding gene": "FSHB", "verdict": "case", "note": "headline shared gene for endometriosis and bipolar disorder; FSHB not mentioned"},
            {"paper": "PMC9345824", "pmid": "35771237", "called gene": "ARL14EP", "encoding gene": "FSHB", "verdict": "case", "note": "TWAS gene shared by type 2 diabetes and polycystic ovary syndrome, suggested shared biology; FSHB not mentioned"},
            {"paper": "PMC9464923", "pmid": "36105080", "called gene": "ARL14EP", "encoding gene": "FSHB", "verdict": "case", "note": "named candidate gene for polycystic ovary syndrome; FSHB not mentioned; the paper's own colocalisation favoured distinct variants"},
            {"paper": "PMC13696731", "pmid": "42260106", "called gene": "ARL14EP", "encoding gene": "FSHB", "verdict": "case", "note": "TWAS gene prioritised across eight female reproductive disorders; FSHB not mentioned; the paper's colocalisation did not support it; found in the extension of v167, in no share"},
            {"paper": "PMC9698476", "pmid": "36430859", "called gene": "DOCK7", "encoding gene": "ANGPTL3", "verdict": "case", "note": "eQTL gene 'of particular interest' for omega-3 fatty acids and inflammatory bowel disease; ANGPTL3 not mentioned; extension, in no share"},
            {"paper": "PMC12530597", "pmid": "41100481", "called gene": "DOCK7", "encoding gene": "ANGPTL3", "verdict": "not a case", "note": "one name in a list of TWAS genes"},
            {"paper": "PMC12533223", "pmid": "41102141", "called gene": "DOCK7", "encoding gene": "ANGPTL3", "verdict": "not a case", "note": "one SMR result for pancreatic cancer, a trait without evidence for either gene"},
            {"paper": "PMC7468106", "pmid": "32879318", "called gene": "DRC5 (TCTE1)", "encoding gene": "NFKBIE", "verdict": "not a case", "note": "rheumatoid arthritis; supported by chromatin contacts as well as an eQTL"},
            {"paper": "PMC6686932", "pmid": "31186305", "called gene": "DOCK7", "encoding gene": "ANGPTL3", "verdict": "not a case", "note": "locus labelled DOCK7-ANGPTL3 in a table of variants"}]
n = lambda s: s.replace({"encoding_b": "encoding"}); d["v"] = n(d["first reading"]); t = d[d["second reading (blind)"] != ""]  # noqa: E731
def share(q, seed=170):  # noqa: E302
    r = np.random.default_rng(seed); g = [x.v.value_counts() for _, x in q.groupby("pair")]; T = np.array([[c.get(k, 0) for k in ("called", "encoding", "both", "other")] for c in g]); B = T[r.integers(len(T), size=(10000, len(T)))].sum(1); S = 100 * B / B.sum(1, keepdims=True); tot = T.sum(0)
    return {"papers": int(tot.sum()), "pairs": len(T), **{k: {"papers": int(tot[i]), "share %": [round(100 * tot[i] / tot.sum(), 1), *[round(float(x), 1) for x in np.percentile(S[:, i], [2.5, 97.5])]]} for i, k in enumerate(("called", "encoding", "both", "other"))}}
same = n(t["first reading"]) == n(t["second reading (blind)"]); sw = {("called", "encoding"), ("encoding", "called")}
c = pd.read_csv(H.parents[3] / "results/v167_paper_screen/cases.tsv", sep="\t").drop_duplicates("paper").set_index("paper")["max r2 with a protein lead"]
for v in VERIFIED:
    v["r2 of its variant with the protein lead"] = float(c[v["paper"]])
Q = d[(d["gene chosen in advance"] == "no")]; S = pd.read_csv(H.parents[3] / "results/v167_paper_screen/papers.tsv", sep="\t", low_memory=False).query("part == 'main'"); CASES = {v["paper"] for v in VERIFIED if v["verdict"] == "case"}
def why(r):  # noqa: E302
    """What separates a paper of the rate that names only the called gene from a verified case."""
    return "verified case" if r.paper in CASES else "called gene named, not put forward on eQTL evidence" if r.put_forward == "no" else "variant only partly linked to the protein lead" if r["max r2 with a protein lead"] < 0.8 else "no independent evidence links the encoding gene to the trait" if r.tier == "C" else "unclassified"
T10 = Q[Q.v == "called"].merge(S, on=["pair", "paper"], how="left", suffixes=("", "_s"), validate="one_to_one"); T10["why"] = [why(r) for _, r in T10.iterrows()]; assert "unclassified" not in set(T10.why)
K = [v["encoding gene"] for v in VERIFIED if v["verdict"] == "case"]
R = {"papers of the rate that name only the called gene": {"papers": len(T10), "pairs": int(T10.pair.nunique()), "by reason": T10.why.value_counts().to_dict(), "list": T10[["pair", "paper", "trait", "why"]].fillna("").to_dict("records")},
     "encoding genes behind the rate": int(Q.pair.str.split("/").str[1].nunique()), "cases by encoding gene": {g: K.count(g) for g in sorted(set(K))}, "cases among the papers of the rate": int((T10.why == "verified case").sum()),
     "all papers": share(d), "gene named for the locus": share(d[d["gene chosen in advance"] == "no"]), "gene chosen in advance": share(d[d["gene chosen in advance"] == "yes"]),
     "second reading": {"papers": len(t), "same verdict": int(same.sum()), "called and encoding swapped": int(sum((a, b) in sw for a, b in zip(n(t["first reading"]), n(t["second reading (blind)"]))))}, "papers that name only the called gene, read again": VERIFIED, "cases": sum(v["verdict"] == "case" for v in VERIFIED), "lowest r2 of a case": min(v["r2 of its variant with the protein lead"] for v in VERIFIED if v["verdict"] == "case")}
OUT.mkdir(parents=True, exist_ok=True); json.dump(R, open(OUT / "rate.json", "w"), indent=1); print(json.dumps(R, indent=1))
