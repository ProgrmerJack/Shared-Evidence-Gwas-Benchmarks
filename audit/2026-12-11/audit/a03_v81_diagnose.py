"""Diagnose why v81 (FLAMES-native LOLO/LOCO/LOGO) does not reproduce. Imports v81's own functions.
Tests: run-to-run determinism; thread-count invariance; colsample_bytree=1.0 variant; spread over
model random_state x LOGO-fold seeds (how large is noise relative to the claimed +1.4 / <=0.4 pp)."""
import sys, json, importlib.util, itertools, numpy as np, xgboost as xgb
spec = importlib.util.spec_from_file_location("v81", "<audit copy of the repository>/repo/scripts/02_benchmarks/v81_flames_native_logo_audit.py")
v81 = importlib.util.module_from_spec(spec); spec.loader.exec_module(v81)
df = v81.load()
def run_all(model_seed, fold_seed, colsample=0.9, n_jobs=4):
    v81.make_model = lambda: xgb.XGBClassifier(objective='binary:logistic', eval_metric='rmse', n_estimators=100, max_depth=4,
        learning_rate=0.1, colsample_bytree=colsample, min_child_weight=4, random_state=model_seed, n_jobs=n_jobs)
    v81.rng = np.random.RandomState(fold_seed)
    out = {}
    for name, fn in [("LOLO", v81.eval_lolo), ("LOCO", v81.eval_loco), ("LOGO", v81.eval_logo)]:
        c, n = fn(df); out[name] = c / n
    out["LOLO_minus_LOGO_pp"] = round(100 * (out["LOLO"] - out["LOGO"]), 2)
    out["LOCO_minus_LOGO_pp"] = round(100 * (out["LOCO"] - out["LOGO"]), 2)
    return out
res = {}
res["as_shipped_run1"] = run_all(42, 42)
res["as_shipped_run2"] = run_all(42, 42)
res["as_shipped_njobs1"] = run_all(42, 42, n_jobs=1)
res["colsample_1.0"] = run_all(42, 42, colsample=1.0)
grid = []
for ms, fs in itertools.product([0, 1, 2, 3, 42], [0, 1, 2, 3, 42]):
    r = run_all(ms, fs); r.update(model_seed=ms, fold_seed=fs); grid.append(r)
d1 = np.array([g["LOLO_minus_LOGO_pp"] for g in grid]); d2 = np.array([g["LOCO_minus_LOGO_pp"] for g in grid])
res["seed_grid_25"] = {"LOLO_minus_LOGO_pp": {"mean": round(d1.mean(), 2), "sd": round(d1.std(ddof=1), 2), "min": float(d1.min()), "max": float(d1.max())},
                       "LOCO_minus_LOGO_pp": {"mean": round(d2.mean(), 2), "sd": round(d2.std(ddof=1), 2), "min": float(d2.min()), "max": float(d2.max())},
                       "abs_LOCO_minus_LOGO_le_0.4_count": int((np.abs(d2) <= 0.4).sum()), "runs": grid}
json.dump(res, open("<audit copy of the repository>/audit_out/a03_v81_diagnose.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "seed_grid_25"}, indent=1)); print(json.dumps({k: v for k, v in res["seed_grid_25"].items() if k != "runs"}))
