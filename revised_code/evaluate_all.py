"""Evaluate every controller on every held-out test month (4-fold blocked cross-validation).

Outputs in revised_results/:
  monthly_results.csv     one row per (method, fold, seed, test month)
  selected_policies.csv   best-validation seed per (method, fold)
  rbres_tuning.csv        validation tuning of the reserve-aware rule
  timeseries/*.csv        hourly series used in the figures
  daily_peak_reduction.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO, SAC

from hess_core import (FOLDS, MPC, NOMINAL, RESULTS_DIR, AdaptiveThreshold, FPth, Lifted, Oracle, ReserveRule,
                       RLController, Typical, action_for_fold, daily_peak_reductions, load_dataset, month_block,
                       month_metrics, simulate)
from rl_env import METHODS

DELTA_GRID = np.arange(0.0, 16.5, 1.0)


def load_rl(method: str, path: Path):
    algo = SAC if METHODS[method]["algo"] == "sac" else PPO
    return algo.load(path, device="cpu")


def tune_rbres(df, fold: int) -> tuple[float, pd.DataFrame]:
    val = month_block(df, FOLDS[fold]["val"][0])
    rows = []
    for d in DELTA_GRID:
        m = month_metrics(simulate(NOMINAL, val, Lifted(ReserveRule(d))))
        rows.append({"fold": fold, "delta_kw": d, "J_val_usd": m["net_saving_usd"]})
    t = pd.DataFrame(rows)
    best = float(t.loc[t["J_val_usd"].idxmax(), "delta_kw"])
    return best, t


def main():
    torch.set_num_threads(4)
    out = RESULTS_DIR
    (out / "timeseries").mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    blocks = {m: month_block(df, m) for m in range(1, 13)}
    rows, sel_rows, tune_tabs, daily_rows, series = [], [], [], [], {}

    def record(name, label, kind, fold, seed, month, res, selected=False, extra=None):
        r = {"method": name, "label": label, "kind": kind, "fold": fold, "seed": seed, "selected": selected,
             "month": month, **month_metrics(res)}
        if extra:
            r.update(extra)
        rows.append(r)

    # ---------------------------------------------------------------- deterministic controllers
    deltas = {}
    for k in FOLDS:
        deltas[k], tab = tune_rbres(df, k)
        tune_tabs.append(tab)
    for m in range(1, 13):
        k = (m - 1) % 4
        # every rule uses the same minimum-output-aware command as RA-PPO (Lifted)
        ctrls = [("typical", "Typical", Typical()), ("fpth", "F-Pth", Lifted(FPth())),
                 ("at", "AT", Lifted(AdaptiveThreshold())), ("rbres", "RB-Res", Lifted(ReserveRule(deltas[k]))),
                 ("mpc", "MPC", MPC(48)), ("oracle", "Oracle", Oracle())]
        for name, label, c in ctrls:
            res = simulate(NOMINAL, blocks[m], c, full_df=df)
            record(name, label, "det", k, -1, m, res, extra={"rbres_delta_kw": deltas[k] if name == "rbres" else np.nan})
            for v in daily_peak_reductions(res):
                daily_rows.append({"method": name, "month": m, "daily_peak_red_pct": v})
            series[(name, m)] = res
        print(f"month {m}: deterministic controllers done")

    # ---------------------------------------------------------------- RL controllers
    mdir = out / "models"
    for method, cfg in METHODS.items():
        for k in FOLDS:
            runs = sorted((mdir / method).glob(f"fold{k}_seed*"))
            runs = [r for r in runs if (r / "summary.json").exists() and (r / "best_model.zip").exists()]
            if not runs:
                continue
            summ = [json.load(open(r / "summary.json")) for r in runs]
            best_seed = max(summ, key=lambda s: s["best_J_val_usd"])["seed"]
            for s in summ:
                sel_rows.append({"method": method, "fold": k, "seed": s["seed"], "best_J_val_usd": s["best_J_val_usd"],
                                 "best_step": s["best_step"], "selected": s["seed"] == best_seed,
                                 "wall_s": s["wall_s"]})
            for r, s in zip(runs, summ):
                model = load_rl(method, r / "best_model.zip")
                ctrl = RLController(model, action_for_fold(cfg["action"], k), cfg["label"])
                for m in FOLDS[k]["test"]:
                    res = simulate(NOMINAL, blocks[m], ctrl)
                    is_sel = s["seed"] == best_seed
                    record(method, cfg["label"], "rl", k, s["seed"], m, res, selected=is_sel)
                    if method == "ra_ppo" and is_sel:
                        series[("ra_ppo_sel", m)] = res
                        for v in daily_peak_reductions(res):
                            daily_rows.append({"method": "ra_ppo_sel", "month": m, "daily_peak_red_pct": v})
            print(f"{method} fold {k}: {len(runs)} seeds evaluated (selected seed {best_seed})")

    pd.DataFrame(rows).to_csv(out / "monthly_results.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(out / "selected_policies.csv", index=False)
    pd.concat(tune_tabs).to_csv(out / "rbres_tuning.csv", index=False)
    pd.DataFrame(daily_rows).to_csv(out / "daily_peak_reduction.csv", index=False)
    json.dump({str(k): v for k, v in deltas.items()}, open(out / "rbres_delta_by_fold.json", "w"), indent=2)

    # hourly series for every month and the main controllers (figures)
    for (name, m), res in series.items():
        pd.DataFrame({"timestamp": res["timestamp"], "load_kw": res["load"], "net_kw": res["net"],
                      "fc_kw": res["fc"], "el_kw": res["el"], "pv_kw": res["pv"],
                      "h2_pct": 100 * res["H"] / res["p"].tank_kwh}).to_csv(
            out / "timeseries" / f"{name}_m{m:02d}.csv", index=False)
    print("evaluation finished:", len(rows), "rows")


if __name__ == "__main__":
    main()
