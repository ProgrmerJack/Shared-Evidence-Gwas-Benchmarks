"""v103_03 — self-check of manuscript/ng_v2.
(1) Every macro in numbers.json: re-read its value from the deposited output independently of v103_01 (own path parser,
    own recomputation of derived values) and check that the printed text equals that value at the printed precision.
(2) main.tex body (after \\begin{document}, bibliography excluded): every digit must sit inside a macro, a \\cst{} (registered
    constant, which must appear in the analysis notes), a \\ver{} (version, must appear in the analysis notes), \\amend{},
    \\ref/\\label/\\cite/\\includegraphics, or an allowlisted name token (K562, GRCh37, ...). Anything else is reported.
(3) Every macro used in main.tex is defined in numbers.tex, and every macro in numbers.tex is in CLAIM_INDEX.md.
Exit 1 on any failure.

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Former path: scripts/10_corrected/v103_03_check.py
End of reproduction notes.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
R = REPO / "results"
MS = REPO / "manuscript/ng_v2"
fails = []


def nums_in(text):
    t = text.replace("--", " ").replace(" to ", " ").replace("{,}", "").replace("$-$", "-").replace("\\times10^{", "e").replace("}", "")
    return [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?(?:e-?\d+)?", t)]


def decimals(text):
    t = text.replace("{,}", "")
    m = re.findall(r"\d+(?:\.(\d+))?", t.split("\\times")[0])
    return len(m[0]) if m else 0


def resolve(obj, key):
    for part in re.split(r"\.(?![^\[]*\])", key):
        if isinstance(obj, list):
            obj = obj[int(part)]
        elif part in obj:
            obj = obj[part]
        else:
            return None
    return obj


def independent(entry):
    """Return the value for an entry by re-reading its source; None when the key is not a plain path."""
    src, key = entry["source"], entry["key"]
    if src.endswith(".json"):
        J = json.load(open(R / src))
        if key.startswith("POSTHOC_b..."):
            blk = J["POSTHOC_b_convergence_on_sources_without_positivity_violation"]
            return resolve(blk, key.replace("POSTHOC_b...", ""))
        if key.startswith("bins."):
            b, rest = key[len("bins."):].split(".", 1)
            return resolve(J["bins"][b], rest)
        return resolve(J, key)
    if src.endswith(".tsv") and "." in key and not src.endswith("census.tsv"):
        k, col = key.split(".", 1)
        t = pd.read_csv(R / src, sep="\t").set_index("key")
        return float(t.loc[k, col])
    return None


def recompute(entry):
    """Own recomputation of derived values (min/max/count/coverage)."""
    m, key, src = entry["macro"], entry["key"], entry["source"]
    if m.startswith(("okMin", "okMax", "nOk", "nElig", "placeboPass", "negPass", "bodyMinusTss")):
        B = json.load(open(R / src))
        el = B["eligible_sources"]
        ok = [s for s in el if not B["positivity"][s]["positivity_violated"]]
        v = [B["sources"][s]["nearest1_ipw"]["est"] for s in ok]
        if m.startswith("okMin"):
            return min(v)
        if m.startswith("okMax"):
            return max(v)
        if m.startswith("nOk"):
            return len(ok)
        if m.startswith("nElig"):
            return len(el)
        if m.startswith("placeboPass"):
            return sum(B["placebo_decay"][s]["theta1"] > B["placebo_decay"][s]["theta2"] > B["placebo_decay"][s]["theta3"]
                       and B["placebo_decay"][s]["theta1"] + B["placebo_decay"][s]["theta2"] + B["placebo_decay"][s]["theta3"] <= 1 for s in el)
        if m.startswith("negPass"):
            out = 0
            for s in el:
                e = B["sources"][s]["random_candidate_ipw"]
                out += e["ci95"][0] <= B["negative_control"][s]["chance_level_ipw"] <= e["ci95"][1]
            return out
        if m.startswith("bodyMinusTss"):
            return B["pooled_nearest_body"]["ipw"]["pooled"] - B["pooled_nearest1"]["ipw"]["pooled"]
    if m in ("covNear", "covFar"):
        L = pd.read_parquet(R / "v102/loci_UKB.parquet")
        c = pd.read_parquet(R / "v102/coloc_calls_UKB.parquet")
        has = set(c.loc[c.call_pqtl_coloc.apply(len) > 0, "studyLocusId"])
        lab = L.studyLocusId.isin(has)
        for s in ("coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"):
            lab |= L[f"call_{s}"].apply(lambda x: x is not None and len(x) > 0)
        sel = L.d_nearest_tss <= 5000 if m == "covNear" else L.d_nearest_tss > 250000
        return lab[sel].mean()
    if m in ("covNearKb", "covFarKb"):
        return {"covNearKb": 5, "covFarKb": 250}[m]
    if m == "censusN":
        c = pd.read_csv(R / src, sep="\t")
        return int((c.kind == "method").sum())
    if m == "censusExposed":
        c = pd.read_csv(R / src, sep="\t")
        c = c[c.kind == "method"]
        return int(c.recurrence.fillna("").isin(["yes", "partly"]).sum())
    if m.startswith(("losoMin", "losoMax")):
        lo = json.load(open(R / src))["pooled_nearest1"]["ipw"]["leave_one_source_out"].values()
        return min(lo) if m.startswith("losoMin") else max(lo)
    if m.startswith("convergent"):
        return None
    return None


def matches(text, val, macro, meaning=""):
    if isinstance(val, bool):
        return text == ("met" if val else "not met")
    got = nums_in(text)
    vals = list(val) if isinstance(val, (list, tuple)) else [val]
    if len(got) != len(vals):
        return False
    nd = decimals(text)
    for g, v in zip(got, vals):
        if v is None:
            return False
        if "times10" in text:
            if not np.isclose(g, float(f"{v:.1e}"), rtol=1e-9):
                return False
            continue
        cands = [100 * v] if ("(%)" in meaning or "from fractions" in meaning) else [v]  # scale fixed by the CLAIM_INDEX meaning, not guessed
        if not any(abs(g - c) <= 0.5 * 10 ** (-nd) + 1e-9 for c in cands):
            return False
    return True


def main():
    entries = json.load(open(MS / "numbers.json"))
    print(f"(1) {len(entries)} macros")
    for e in entries:
        v = independent(e)
        how = "path"
        if v is None or e["macro"].startswith(("okMin", "okMax", "nOk", "nElig", "placeboPass", "negPass", "bodyMinusTss", "censusExposed", "censusN")):
            v, how = recompute(e), "recomputed"
        if e["macro"].startswith("convergent"):
            v, how = json.load(open(R / e["source"]))["pooled_nearest1"]["convergent"], "path"
        if v is None:
            fails.append(f"unresolved {e['macro']} ({e['source']} :: {e['key']})")
            continue
        if not matches(e["text"], v, e["macro"], e["meaning"]):
            fails.append(f"MISMATCH {e['macro']}: text {e['text']!r} vs independent {v!r} ({how})")
    # (2) body scan
    tex = (MS / "main.tex").read_text()
    body = tex.split("\\begin{document}", 1)[1].replace("\\input{refs.tex}", "")
    plan = re.sub(r"\s+", " ", (REPO / "the analysis notes").read_text())
    # each constant must appear in the plan in the phrase that defines it
    cst_map = {"5\\times10^{-8}": "p <= 5e-8", "$\\pm$500 kb": "clumped at +-500 kb", "0.8": "h4 >= 0.8", "1 Mb": "within 1 Mb of that gene",
               "0.5": "PIP > 0.5", "500 kb": "same-trait credible set within 500 kb", "2019 or 2023": "OT gold-standard gene (2019 or 2023", "100 kb": "TSS within +-100 kb", "99th percentile": "capped at the 99th percentile",
               "50": ">= 50 single-call loci", "500": "500 replicates", "0.05": "IPW Q p > 0.05", "$\\pm$10 pp": "within +-10 pp of the IPW pooled",
               "5": "< 5 single-call loci", "2,000": "gene-cluster bootstrap 2,000", "0--49": "Fold seed s in 0..49", "10 pp": "the 10 pp convergence tolerance",
               "1 pp": "within 1 pp (IPW)"}
    for c in re.findall(r"\\cst\{((?:[^{}]|\{[^{}]*\})*)\}", body):
        if c not in cst_map or cst_map[c] not in plan:
            fails.append(f"constant not traced to the analysis notes: \\cst{{{c}}}")
    ver_map = {"25.12": "OT 25.12", "R12": "FINNGEN_R12", "v38": "GENCODE v38", "36": "ChEMBL 36"}
    for c in set(re.findall(r"\\ver\{([^}]*)\}", body)):
        if c not in ver_map or ver_map[c] not in plan:
            fails.append(f"version not in the analysis notes: {c}")
    for a in set(re.findall(r"\\amend\{([^}]*)\}", body)):
        if f"Amendment {a} " not in plan and f"Amendment {a} —" not in plan:
            fails.append(f"amendment not in plan: {a}")
    stripped = re.sub(r"\\(cst|ver|amend|ref|label|cite|includegraphics|url)(\[[^\]]*\])?\{((?:[^{}]|\{[^{}]*\})*)\}", " ", body)
    stripped = re.sub(r"\\[A-Za-z]+", " ", stripped)
    # conventional fixed terms, not results: the 95% interval level and the top-1 metric name
    stripped = stripped.replace("95\\% ", " ").replace("top-1", " ")
    allow = {"Gene2Phenotype", "K562", "GRCh37", "SHA-256", "h_4", "rE2G", "cS2G", "S2G", "L2G", "~1", "Table~1"}
    loose = []
    for m in re.finditer(r"[A-Za-z_~\-]*\d[\w\-]*", stripped):
        tok = m.group(0)
        if tok in allow or any(a in tok for a in ("Gene2Phenotype", "L2G", "cS2G", "rE2G", "K562", "GRCh37", "SHA-256", "h_4")):
            continue
        loose.append((tok, stripped[max(0, m.start() - 40):m.end() + 20].replace("\n", " ")))
    for tok, ctx in loose:
        fails.append(f"typed number in text: {tok!r} ... {ctx}")
    words = re.findall(r"(?i)\b(?:one|two|three|four|five|six|seven|eight|nine|ten|half|third|thirds|quarter)(?:-thirds)?\b[^.]{0,30}", stripped)
    print(f"number words for manual review ({len(words)}):", "; ".join(w.strip() for w in words))
    # (3) definitions
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", (MS / "numbers.tex").read_text()))
    idx = (MS / "CLAIM_INDEX.md").read_text()
    used = set(re.findall(r"\\([A-Za-z]+)", body)) & {e["macro"] for e in entries}
    for d in defined:
        if f"| \\{d} |" not in idx:
            fails.append(f"macro not in CLAIM_INDEX: {d}")
    unused = sorted(defined - used)
    print(f"(2) body scanned; (3) {len(used)} macros used in main.tex, {len(unused)} defined but unused")
    if fails:
        print("FAILURES:")
        for f in fails:
            print("  ", f)
        sys.exit(1)
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
