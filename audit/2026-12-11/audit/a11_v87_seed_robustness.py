"""Seed robustness of the v87 dose-response simulation (Spearman rho between N_loci/pool_size and LOLO-LOGO inflation). Uses v87's own functions; only the RNG seed changes."""
import importlib.util, json, numpy as np
from scipy.stats import spearmanr
spec = importlib.util.spec_from_file_location("v87", "<audit copy of the repository>/repo/scripts/02_benchmarks/v87_leakage_simulation.py")
v87 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v87)
out = []
for seed in [7, 1, 2, 3, 4, 5, 6, 8, 9, 10]:
    v87.RNG = np.random.RandomState(seed); xs, ys = [], []
    for ps in [1000, 400, 200, 100, 60, 40, 25]:
        df = v87.make_benchmark(ps); xs.append(v87.N_LOCI / ps); ys.append(100 * (v87.run(df, "locus") - v87.run(df, "gene")))
    rho, p = spearmanr(xs, ys); out.append({"seed": seed, "rho": round(float(rho), 3), "p": float(p), "inflation_pp": [round(y, 1) for y in ys]})
    print(out[-1])
r = np.array([o["rho"] for o in out]); print("rho mean", r.mean().round(3), "min", r.min(), "max", r.max())
json.dump(out, open("<audit copy of the repository>/audit_out/a11_v87_seed_robustness.json", "w"), indent=1)
