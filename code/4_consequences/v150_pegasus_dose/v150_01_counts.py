"""v150_01 — descriptive counts for the Discussion: how many genes of the first PEGASUS registry list carry eQTL support, and
what share of L2G training positives the planned addition would be (Open Targets issue 4787). No outcome is computed; this
is a dose count for a decision announced by Open Targets, read against the training-cost results (F59).

Writes results/v150_pegasus_dose/counts.json and SUMMARY.md.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v150_pegasus_dose/ (F75).
  Raw inputs: Data/pegasus_registry/list.tsv (PEG list, study PEGSt000001), Data/pegasus_registry/opentargets_issue_4787.json.
  Run: .venv/bin/python code/4_consequences/v150_pegasus_dose/v150_01_counts.py  (seconds, well under 1 GB)
End of reproduction notes.
"""
import csv
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
D = REPO / "Data/pegasus_registry"
OUT = REPO / "results/v150_pegasus_dose"


def main():
    rows = list(csv.DictReader(open(D / "list.tsv"), delimiter="\t"))
    qtl = [r for r in rows if r["QTL"] == "TRUE"]
    body = json.load(open(D / "opentargets_issue_4787.json"))["body"]
    m = re.search(r"(\d+) training set positives \(([\d,]+) to ([\d,]+)\)", body)
    added, before, after = int(m.group(1)), int(m.group(2).replace(",", "")), int(m.group(3).replace(",", ""))
    assert before + added == after, (before, added, after)
    res = {
        "peg_list": {"study": "PEGSt000001 (Aragam et al. 2022, coronary artery disease)", "genes": len(rows), "genes_with_QTL_support": len(qtl),
                     "share_with_QTL_support_pct": round(100 * len(qtl) / len(rows), 1),
                     "fewest_other_evidence_lines_among_QTL_genes": min(int(r["INT_n_predictors"]) - 1 for r in qtl)},
        "issue_4787": {"training_positives_added": added, "before": before, "after": after,
                       "added_share_of_positives_pct": round(100 * added / after, 1),
                       "source": "Open Targets issue 4787 body, as stored in Data/pegasus_registry/opentargets_issue_4787.json"},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "counts.json", "w"), indent=1)
    p, i = res["peg_list"], res["issue_4787"]
    (OUT / "SUMMARY.md").write_text(
        "# v150: dose of QTL-supported labels in the planned PEGASUS addition to L2G training (descriptive)\n\n"
        f"- First registry list ({p['study']}): {p['genes']} genes, {p['genes_with_QTL_support']} with eQTL support ({p['share_with_QTL_support_pct']}%); "
        f"each of these also has at least {p['fewest_other_evidence_lines_among_QTL_genes']} other evidence lines.\n"
        f"- Open Targets issue 4787: {i['training_positives_added']} training positives added ({i['before']:,} to {i['after']:,}), "
        f"{i['added_share_of_positives_pct']}% of positives after the addition.\n"
        "- Read against F59: no training cost was detectable with up to a quarter of training genes from QTL-built labels. "
        "This is a dose count, not a test.\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
