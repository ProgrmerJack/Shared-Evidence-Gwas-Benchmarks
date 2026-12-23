"""Count ledger rows by status per level (parses VERIFICATION_LEDGER.md table)."""
import re, collections
rows = [l for l in open("<audit copy of the repository>/VERIFICATION_LEDGER.md") if re.match(r"^\| (C|T|F|M|R)\d", l)]
cnt = {L: collections.Counter() for L in ["L1", "L2", "L3", "L4"]}
for l in rows:
    c = [x.strip() for x in l.strip().strip("|").split("|")]
    for L, v in zip(["L1", "L2", "L3", "L4"], c[5:9]):
        cnt[L][v.split(" (")[0].split(" ")[0] if v else v] += 1
print("rows", len(rows))
for L in cnt: print(L, dict(cnt[L]))
