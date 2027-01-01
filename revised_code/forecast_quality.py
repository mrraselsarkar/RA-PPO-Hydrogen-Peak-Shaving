"""Forecast-quality analysis of MPC (no learned policy is retrained or changed).

MPC plans with persistence forecasts of the load (the same hour of the most recent day).  Here the forecast of
every future hour j of the billing month is the persistence value multiplied by (1 + e), where
  hourly error:  e is drawn once for each hour j,            e ~ N(0, sigma^2);
  daily error:   e is drawn once for each day and shared by all hours of that day (a missed hot or cool day).
The errors are fixed for the month, so successive re-plans see the same erroneous forecast of an hour.  The load
of the current hour stays measured exactly, and sigma = 0 reproduces the MPC of the paper.  RA-PPO uses no
forecast and is unaffected; its annual saving is read from monthly_results.csv.

Outputs: revised_results/analysis/forecast_quality.csv (one row per error type, sigma and repetition)
         revised_results/analysis/forecast_quality_summary.json (means and break-even sigmas)
         revised_results/tables/forecast_quality_body.tex (body of the table in the manuscript)
Usage: python forecast_quality.py [workers]
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from hess_core import MPC, NOMINAL, RESULTS_DIR, _solve_peak_lp, fpth_command, in_window, load_dataset, \
    month_block, month_metrics, pv_power, simulate

SIGMAS = [0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.30]
KINDS = ["hourly", "daily"]
REPS = 5


class NoisyMPC(MPC):
    def __init__(self, kind: str, sigma: float, seed: int, horizon: int = 48):
        super().__init__(horizon)
        self.kind, self.sigma, self.seed = kind, sigma, seed

    def reset(self, s):
        super().reset(s)
        rng = np.random.default_rng(self.seed)
        if self.kind == "hourly":
            e = rng.normal(0.0, self.sigma, s.n)
        else:
            e = rng.normal(0.0, self.sigma, int(s.block["ndays"]))[s.block["day"]]
        self.factor = np.maximum(0.0, 1.0 + e)

    def command(self, s):                      # MPC.command with the erroneous load forecast
        p, t = s.p, s.t
        hour = int(s.block["hour"][t])
        if not in_window(p, hour):
            return 0.0
        N = min(self.N, s.n - t)
        load_series = np.concatenate([self.hist_load, np.asarray(s.meas[:t + 1], dtype=float)])
        pv_series = pv_power(self.mp, np.concatenate([self.hist_ghi, s.block["ghi"][:t + 1]]))
        T = self.nh + t
        k = np.arange(N)
        lag_load = np.where(k == 0, 0, 24 * np.ceil(k / 24.0)).astype(int)
        lag_pv = (24 * np.ceil(np.maximum(k, 1) / 24.0)).astype(int)
        load_f = load_series[np.clip(T + k - lag_load, 0, T)].copy()
        load_f[1:] *= self.factor[t + k[1:]]
        pv_f = pv_series[np.clip(T + k - lag_pv, 0, T)]
        hours = (hour + k) % 24
        win_f = (hours >= p.peak_start) & (hours < p.peak_end)
        out = _solve_peak_lp(self.mp, s.H, load_f, pv_f, win_f, s.M_prev)
        if out is None:
            return fpth_command(p, float(s.meas[t]), hour, s.H)
        return float(out[0][0])


_DF = None


def _run(args):
    kind, sigma, rep = args
    global _DF
    if _DF is None:
        _DF = load_dataset()
    tot, peak = 0.0, []
    for m in range(1, 13):
        res = simulate(NOMINAL, month_block(_DF, m), NoisyMPC(kind, sigma, 100_000 * rep + 100 * m + int(1000 * sigma)),
                       full_df=_DF)
        r = month_metrics(res)
        tot += r["net_saving_usd"]
        if 3 <= m <= 11:
            peak.append(r["peak_red_kw"])
    return {"kind": kind, "sigma": sigma, "rep": rep, "mpc_net_saving_usd": tot, "mpc_peak_red_kw": float(np.mean(peak))}


def crossing(sig, val, level):
    """Smallest sigma at which the (decreasing) mean curve falls below `level`, by linear interpolation."""
    for (s0, v0), (s1, v1) in zip(zip(sig, val), zip(sig[1:], val[1:])):
        if v0 >= level > v1:
            return s0 + (s1 - s0) * (v0 - level) / (v0 - v1)
    return None


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 18
    jobs = [(k, s, r) for k in KINDS for s in SIGMAS for r in (range(1) if s == 0 else range(REPS))]
    with Pool(workers) as pool:
        rows = pool.map(_run, jobs)
    d = pd.DataFrame(rows)
    (RESULTS_DIR / "analysis").mkdir(exist_ok=True)
    d.to_csv(RESULTS_DIR / "analysis" / "forecast_quality.csv", index=False)

    mr = pd.read_csv(RESULTS_DIR / "monthly_results.csv")
    ppo_mean = float(mr[mr.method == "ra_ppo"].groupby("seed")["net_saving_usd"].sum().mean())
    ppo_sel = float(mr[(mr.method == "ra_ppo") & mr.selected]["net_saving_usd"].sum())
    g = d.groupby(["kind", "sigma"])["mpc_net_saving_usd"].agg(["mean", "std", "min", "max"])
    summ = {"ra_ppo_mean_usd": ppo_mean, "ra_ppo_selected_usd": ppo_sel, "reps": REPS, "curves": {}, "break_even": {}}
    for k in KINDS:
        sub = g.loc[k]
        summ["curves"][k] = {f"{s:.3f}": round(float(v), 2) for s, v in sub["mean"].items()}
        summ["break_even"][k] = {"vs_mean": crossing(list(sub.index), list(sub["mean"]), ppo_mean),
                                 "vs_selected": crossing(list(sub.index), list(sub["mean"]), ppo_sel)}
    json.dump(summ, open(RESULTS_DIR / "analysis" / "forecast_quality_summary.json", "w"), indent=2)

    # table body: sigma | MPC with hourly error | MPC with daily error  (mean and range over repetitions)
    lines = []
    for s in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
        cells = []
        for k in KINDS:
            r = g.loc[(k, s)]
            cells.append(f"{r['mean']:.1f}" if s == 0 else f"{r['mean']:.1f} [{r['min']:.1f}, {r['max']:.1f}]")
        lines.append(f"{int(round(100 * s))}\\% & " + " & ".join(cells) + " \\\\")
    (RESULTS_DIR / "tables").mkdir(exist_ok=True)
    open(RESULTS_DIR / "tables" / "forecast_quality_body.tex", "w").write("\n".join(lines) + "\n")

    print(g.round(1).to_string())
    print(f"RA-PPO (no forecast): mean of seeds {ppo_mean:.1f} USD, selected policy {ppo_sel:.1f} USD")
    print("break-even sigma:", json.dumps(summ["break_even"]))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
