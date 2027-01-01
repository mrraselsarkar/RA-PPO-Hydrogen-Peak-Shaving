"""Summary of the v7 design pilot (validation months only), with the v5 design of pilot v6 and the validation
saving of MPC and of the reserve-floor rule alone for reference.  Writes revised_results/pilot_v7_runs.csv."""
import json

import numpy as np
import pandas as pd

from hess_core import FOLDS, MPC, NOMINAL, RESULTS_DIR, RLEVEL_DELTA, ReserveFloorRule, load_dataset, month_block, month_metrics, simulate

rows = []
for d in sorted((RESULTS_DIR / "models_pilot_v7").glob("*/fold*_seed*/summary.json")):
    s = json.load(open(d))
    c = pd.read_csv(d.parent / "curve.csv")
    rows.append({"design": s["method"], "fold": s["fold"], "seed": s["seed"], "best": s["best_J_val_usd"],
                 "last8": float(c["J_val_usd"].tail(8).mean()), "best_step": s["best_step"]})
r = pd.DataFrame(rows)
v6 = pd.read_csv(RESULTS_DIR / "pilot_v6_runs.csv")
r = pd.concat([v6[v6["design"] == "v5 scale (current)"], r], ignore_index=True)
r.to_csv(RESULTS_DIR / "pilot_v7_runs.csv", index=False)

df = load_dataset()
ref = {}
for k, f in FOLDS.items():
    b = month_block(df, f["val"][0])
    ref[k] = {"MPC": month_metrics(simulate(NOMINAL, b, MPC(), full_df=df))["net_saving_usd"],
              "rule alone": month_metrics(simulate(NOMINAL, b, ReserveFloorRule(RLEVEL_DELTA[k]), full_df=df))["net_saving_usd"]}
print("mean best validation score per design (8 runs), per-fold means, and references")
for des, g in r.groupby("design", sort=False):
    pf = g.groupby("fold")["best"].mean()
    print(f"  {des:22s} mean {g['best'].mean():6.1f}  last-8 {g['last8'].mean():6.1f}  folds "
          + " ".join(f"{pf.get(k, np.nan):6.1f}" for k in FOLDS))
for name in ("MPC", "rule alone"):
    vals = [ref[k][name] for k in FOLDS]
    print(f"  {name:22s} mean {np.mean(vals):6.1f}                folds " + " ".join(f"{v:6.1f}" for v in vals))
