"""Compare a deposited output with a rerun output by parsed values (JSON leaves or TSV cells).
Usage: compare_outputs.py <deposited> <rerun> [--rtol 1e-9]
Prints n_compared, n_mismatch and up to 30 mismatches. Exit 0 if identical within tolerance, 3 otherwise."""
import sys, json, math, pandas as pd, numpy as np
def leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items(): yield from leaves(v, f"{p}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from leaves(v, f"{p}[{i}]")
    else: yield p, x
def eq(a, b, rtol):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if (a is None) or (b is None): return a == b
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb): return True
        return math.isclose(fa, fb, rel_tol=rtol, abs_tol=1e-12)
    return a == b
def main():
    dep, new = sys.argv[1], sys.argv[2]
    rtol = float(sys.argv[sys.argv.index("--rtol")+1]) if "--rtol" in sys.argv else 1e-9
    mism, n = [], 0
    if dep.endswith(".json"):
        A = dict(leaves(json.load(open(dep)))); B = dict(leaves(json.load(open(new))))
        for k in sorted(set(A) | set(B)):
            n += 1
            if k not in A or k not in B: mism.append((k, A.get(k, "<missing>"), B.get(k, "<missing>"))); continue
            if not eq(A[k], B[k], rtol): mism.append((k, A[k], B[k]))
    else:
        A = pd.read_csv(dep, sep="\t"); B = pd.read_csv(new, sep="\t")
        if A.shape != B.shape or list(A.columns) != list(B.columns):
            print(f"SHAPE/COLUMNS differ: {A.shape} {B.shape}"); mism.append(("shape", A.shape, B.shape))
        else:
            for c in A.columns:
                for i, (x, y) in enumerate(zip(A[c].tolist(), B[c].tolist())):
                    n += 1
                    if isinstance(x, float) and isinstance(y, float):
                        ok = (math.isnan(x) and math.isnan(y)) or math.isclose(x, y, rel_tol=rtol, abs_tol=1e-12)
                    else: ok = (x == y) or (str(x) == str(y))
                    if not ok: mism.append((f"{c}[{i}]", x, y))
    print(f"compared={n} mismatches={len(mism)} rtol={rtol}")
    for m in mism[:30]: print("  MISMATCH", m)
    sys.exit(0 if not mism else 3)
main()
