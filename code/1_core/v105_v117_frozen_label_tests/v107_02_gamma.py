"""v107_02 — POST HOC (Amendment 14, labelled): selection on unobservables. If labelled loci over-represent nearest-correct
loci by an odds ratio G at fixed geometry, the population rate is p = q / (q + G (1 - q)); the G at which p = 1/3 is
G = 2q / (1 - q). Reported per source and for the pool (B registered IPW estimates) at the point estimate and both 95% CI
bounds. Writes results/v107/gamma.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v107/ (F6, F7, F10); amendments named in its code: Amendment 14.
  Inputs from earlier results (paths written in this file or its imports): v102.
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v107_02_gamma.py  (logged runtime 0 s, logs/A21/v107_02.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v107_02_gamma.py
End of reproduction notes.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def g13(q):
    return round(2 * q / (1 - q), 3) if q < 1 else None


def main():
    out = {"formula": "G(1/3) = 2q/(1-q); population rate p = q/(q + G(1-q))", "note": "POST HOC"}
    for u in ("UKB", "FinnGen"):
        B = json.load(open(REPO / f"results/v102/B_{u}.json"))
        r = {}
        for s, v in B["sources"].items():
            e = v.get("nearest1_ipw")
            if not e or e.get("ci95") is None:
                continue
            r[s] = {"q": e["est"], "ci95": e["ci95"], "G_at_point": g13(e["est"]), "G_at_lower": g13(e["ci95"][0]), "G_at_upper": g13(e["ci95"][1]),
                    "positivity_violated": B["positivity"][s].get("positivity_violated"), "eligible": s in B["eligible_sources"]}
        p = B["pooled_nearest1"]["ipw"]
        r["POOLED_inverse_variance"] = {"q": p["pooled"], "ci95": p["pooled_ci95"], "G_at_point": g13(p["pooled"]),
                                        "G_at_lower": g13(p["pooled_ci95"][0]), "G_at_upper": g13(p["pooled_ci95"][1])}
        out[u] = r
    (REPO / "results/v107").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(REPO / "results/v107/gamma.json", "w"), indent=1)
    for u in ("UKB", "FinnGen"):
        for s, v in out[u].items():
            print(u, s, v["q"], v["ci95"], "G", v["G_at_lower"], v["G_at_point"], v["G_at_upper"])


if __name__ == "__main__":
    main()
