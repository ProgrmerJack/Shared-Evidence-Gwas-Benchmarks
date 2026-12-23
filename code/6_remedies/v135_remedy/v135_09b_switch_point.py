"""v135_09b — why v135_09 misses its 0.4-point limit in world 1 at a shared error of 50%: the own WEIGHTED version against the first code in all 72 cells, and the weights chosen there when the affected loci are weighted or drawn. Runs the first part of v135_09 and then this probe; prints only.

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Former path: scripts/28_v135/v135_09b_switch_point.py
End of reproduction notes.
"""
from pathlib import Path
src = Path(__file__).with_name("v135_09_verify_shared.py").read_text()
head,body=src.split("    def drawn(world, s, k, n=5):")
probe='''
    def weighted(world, s, k):
        h, ws = [], []
        for j in range(20):
            C = (1 - s) * (Ct[:, j] if world == 2 else Cf[:, j]) + s * Cs[:, j]; L = (1 - s) * Lt[:, j] + s * Lf[:, j] if world == 2 else Lf[:, j] * 1.0; c = 0
            for g in range(8):
                sc = (C[:k] * (wt * (t.g8.to_numpy() != g))).sum(1); w = int(np.nonzero(sc >= sc.max() - 1e-9)[0][0]); ws.append(grid[w]); y = qg == g; c += ((L[0, y] * 1.0 - L[w, y]) * wq[y]).sum()
            h.append(100 * c / wq.sum())
        return float(np.mean(h)), ws
    def drawnw(s, k, n=10):
        ws = []
        for j in range(20):
            for _ in range(n):
                e = rg.random(len(t)) < s; C = np.where(e, Cs[:, j], Cf[:, j]); sc = (C[:k] * wt).sum(1); ws.append(grid[int(np.nonzero(sc >= sc.max() - 1e-9)[0][0])])
        return ws
    from collections import Counter
    k = len(grid); mx = 0
    for n_, kk in (("weights up to the published", ip + 1), ("full range", k)):
        for W, nmw in ((2, "same error in both (world 2)"), (1, "A wrong everywhere (world 1)")):
            for s_ in ("0.0", "0.1", "0.25", "0.5", "0.75", "1.0"): mx = max(mx, abs(weighted(W, float(s_), kk)[0] - r[n_][nmw][s_]["no weight - cross"]["est"]))
    print(nm, "| own WEIGHTED version against first code, largest difference over 24 cells: %.2e" % mx); print("   world 1, 50%: weights chosen, weighted:", dict(Counter(weighted(1, .5, k)[1])), "| loci drawn:", dict(Counter(drawnw(.5, k))), flush=True)
'''
exec(head+probe)
