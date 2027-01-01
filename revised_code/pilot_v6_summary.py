"""Summarize the v6 design pilot (validation months only).

For every design and fold: best validation saving J_val (mean of the two pilot seeds), the mean J_val of the
last eight evaluations (stability late in training), and the references MPC and Oracle on the same
validation month.  The v5 design is the adopted configuration of the v5 pilot (models_pilot_g999_ls_ch0).
"""
import json
from pathlib import Path

import pandas as pd

from hess_core import FOLDS, RESULTS_DIR

DESIGNS = {"v5 scale (current)": RESULTS_DIR / "models_pilot_g999_ls_ch0" / "ra_ppo"}
for m in ["ra_ppo_fc", "ra_ppo_lvl", "ra_ppo_lvlm", "ra_ppo_lvlmf"]:
    DESIGNS[m] = RESULTS_DIR / "models_pilot_v6" / m

mr = pd.read_csv(RESULTS_DIR / "monthly_results.csv")
ref = mr[mr["method"].isin(["mpc", "oracle"])].groupby(["method", "month"])["net_saving_usd"].mean()

rows = []
for name, base in DESIGNS.items():
    for k in FOLDS:
        for s in (901, 902):
            d = base / f"fold{k}_seed{s}"
            if not (d / "summary.json").exists():
                continue
            c = pd.read_csv(d / "curve.csv")
            rows.append({"design": name, "fold": k, "seed": s, "best": c["J_val_usd"].max(),
                         "last8": c["J_val_usd"].tail(8).mean(), "best_step": int(c.loc[c["J_val_usd"].idxmax(), "timesteps"])})
r = pd.DataFrame(rows)
tab = r.groupby(["design", "fold"])[["best", "last8"]].mean().unstack("fold").round(1)
print(tab.to_string())
print()
summ = r.groupby("design").agg(best=("best", "mean"), last8=("last8", "mean"), runs=("best", "size"),
                                best_step=("best_step", "mean")).round(1)
print(summ.to_string())
print()
vm = {k: FOLDS[k]["val"][0] for k in FOLDS}
print("validation months:", vm)
print("MPC   :", {k: round(ref[("mpc", m)], 1) for k, m in vm.items()}, "mean", round(sum(ref[("mpc", m)] for m in vm.values()) / 4, 1))
print("Oracle:", {k: round(ref[("oracle", m)], 1) for k, m in vm.items()}, "mean", round(sum(ref[("oracle", m)] for m in vm.values()) / 4, 1))
r.to_csv(RESULTS_DIR / "pilot_v6_runs.csv", index=False)
