"""Figures for the revised manuscript in the user's paper style (paper_style.py).

Run after evaluate_all.py and analysis.py.  Figures are written to ../figures/ as PDF and PNG.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from hess_core import NOMINAL, RESULTS_DIR, load_dataset, pv_power

STYLE = Path(__file__).resolve().parent / "paper_style.py"
spec = importlib.util.spec_from_file_location("paper_style", STYLE)
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)
ps.apply(9.5)

FIG = RESULTS_DIR.parent / "figures" if "HESS_RESULTS" in __import__("os").environ else \
    Path(__file__).resolve().parents[1] / "figures"
AN = RESULTS_DIR / "analysis"
TS = RESULTS_DIR / "timeseries"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
LBL = {"fpth": "F-Pth", "at": "AT", "rbres": "RB-Res", "mpc": "MPC", "oracle": "Oracle", "ra_ppo": "RA-PPO",
       "ra_sac": "RA-SAC", "ppo_direct": "PPO direct", "ra_ppo_nores": "No reserve terms",
       "ra_ppo_noterm": "No terminal term", "ra_ppo_v1range": "Range [0.70, 1.05]",
       "ra_ppo_nolift": "No min. output", "ra_ppo_nofloor": "No floor", "ra_ppo_scale": "Scale action"}


def best_baseline(an: pd.DataFrame, methods=("fpth", "at", "rbres", "mpc")) -> str:
    det = an[(an["stat"] == "det") & an["method"].isin(list(methods))]
    return str(det.loc[det["net_saving_usd"].idxmax(), "method"])


def best_rule(an: pd.DataFrame) -> str:
    """Best controller with the same information as RA-PPO (no forecast and no solver): the main baseline."""
    return best_baseline(an, ("fpth", "at", "rbres"))


def fig_data_overview(df: pd.DataFrame):
    p = NOMINAL
    df = df.copy()
    df["pv"] = pv_power(p, df["ghi"])
    df["h2_prod"] = np.minimum(df["pv"], p.p_el_max) * p.eta_el
    win = (df["hour"] >= p.peak_start) & (df["hour"] < p.peak_end)
    df["need"] = np.where(win, np.clip(df["load_kw"] - p.p_th, 0, p.p_fc_max) / p.eta_fc, 0.0)
    daily = df.groupby(["month", "date"])[["h2_prod", "need"]].sum().groupby("month").mean()
    mmax = df.groupby("month")["load_kw"].max()
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.65))
    nums = [str(m) for m in range(1, 13)]
    ax[0].bar(np.arange(12), mmax.values, 0.6, color=ps.GRAY, linewidth=0)
    ps.reference_line(ax[0], p.p_th, "Peak threshold")
    ax[0].set_xticks(np.arange(12)); ax[0].set_xticklabels(nums)
    ax[0].set_xlabel("Month of 2024")
    ax[0].set_ylabel("Load (kW)"); ax[0].set_title("Monthly maximum load"); ax[0].set_ylim(0, 55)
    ps.grouped_bars(ax[1], nums, {"Electrolytic H$_2$ production": daily["h2_prod"].values,
                                  "H$_2$ demand of greedy clipping": daily["need"].values},
                    colors=[ps.EXTRA[0], ps.BLUE], rotate=0)
    ax[1].set_xlabel("Month of 2024")
    ax[1].set_ylabel("kWh$_{\\mathrm{H_2}}$ per day"); ax[1].set_title("Daily hydrogen supply and demand")
    fig.tight_layout(w_pad=2.5)
    ps.bottom_legend(fig, ax, y=-0.01)
    ps.save(fig, FIG / "fig_data_overview")


NARROW = (5.95, 2.35)    # printed at 0.85 of the text width (main.tex), so the text stays at 9-10 pt


def fig_month_operation(month: int, d0: int, d1: int, rule: str, ref: str = "mpc"):
    """Operation of RA-PPO against the best same-information rule (blue) and MPC (light blue)."""
    keys = ["typical", rule, ref, "ra_ppo_sel"]
    t = {k: pd.read_csv(TS / f"{k}_m{month:02d}.csv", parse_dates=["timestamp"]) for k in keys}
    sl = lambda d: d[(d["timestamp"].dt.day >= d0) & (d["timestamp"].dt.day <= d1)]
    fig, ax = plt.subplots(2, 1, figsize=(5.95, 3.25), sharex=True)
    a, b, c, r = sl(t["typical"]), sl(t[rule]), sl(t[ref]), sl(t["ra_ppo_sel"])
    ax[0].plot(a["timestamp"], a["load_kw"], color=ps.GRAY, lw=0.9, label="Original load")
    ax[0].plot(c["timestamp"], c["net_kw"], color=ps.LIGHT_BLUE, lw=1.1, label=LBL[ref])
    ax[0].plot(b["timestamp"], b["net_kw"], color=ps.BLUE, lw=1.1, label=LBL[rule])
    ax[0].plot(r["timestamp"], r["net_kw"], color=ps.RED, lw=1.3, label="RA-PPO")
    ps.reference_line(ax[0], NOMINAL.p_th, "Peak threshold")
    ax[0].set_ylabel("Net load (kW)"); ax[0].set_title("Net load after peak shaving")
    ax[1].plot(c["timestamp"], c["h2_pct"], color=ps.LIGHT_BLUE, lw=1.1)
    ax[1].plot(b["timestamp"], b["h2_pct"], color=ps.BLUE, lw=1.1)
    ax[1].plot(r["timestamp"], r["h2_pct"], color=ps.RED, lw=1.3)
    ax[1].axhline(NOMINAL.h_res_pct, color=ps.GRAY, lw=1.2, ls=(0, (1.5, 2)), label="Reserve target")
    ax[1].axhline(NOMINAL.h_min_pct, color=ps.GRAY, lw=1.2, ls="-.", label="Minimum level")
    ax[1].set_ylabel("Tank level (%)"); ax[1].set_title("Hydrogen tank level"); ax[1].set_ylim(0, 100)
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.tight_layout(h_pad=1.2)
    # two legend rows: reference lines and the original load, then the controllers (proposed first)
    hl = {}
    for a_ in ax:
        for h_, l_ in zip(*a_.get_legend_handles_labels()):
            hl.setdefault(l_, h_)
    rows = [["Peak threshold", "Reserve target", "Minimum level", "Original load"], ["RA-PPO", LBL[rule], LBL[ref]]]
    ncol = len(rows[0])
    order = [rows[r][c] for c in range(ncol) for r in range(2) if c < len(rows[r])]   # matplotlib fills by column
    fig.legend([hl[k] for k in order], order, loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=ncol,
               frameon=False, handlelength=2.2, columnspacing=2.4)
    ps.save(fig, FIG / "fig_month_operation")


def fig_peak_day(month: int, day: int, base: str):
    keys = ["typical", base, "ra_ppo_sel", "oracle"]
    t = {k: pd.read_csv(TS / f"{k}_m{month:02d}.csv", parse_dates=["timestamp"]) for k in keys}
    t = {k: v[v["timestamp"].dt.day == day] for k, v in t.items()}
    h = t["typical"]["timestamp"].dt.hour
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.45))
    ax[0].plot(h, t["typical"]["load_kw"], color=ps.GRAY, lw=0.9, label="Original load")
    ax[0].plot(h, t["oracle"]["net_kw"], color=ps.EXTRA[0], lw=1.0, ls="--", label="Oracle")
    bc = ps.LIGHT_BLUE if base == "mpc" else ps.BLUE        # MPC is a reference, the rules are the baselines
    ax[0].plot(h, t[base]["net_kw"], color=bc, lw=1.1, label=LBL[base])
    ax[0].plot(h, t["ra_ppo_sel"]["net_kw"], color=ps.RED, lw=1.3, label="RA-PPO")
    ps.reference_line(ax[0], NOMINAL.p_th, "Peak threshold")
    ax[0].set_ylabel("Net load (kW)"); ax[0].set_title("Net load")
    ax[1].step(h, t[base]["fc_kw"], where="mid", color=bc, lw=1.1)
    ax[1].step(h, t["ra_ppo_sel"]["fc_kw"], where="mid", color=ps.RED, lw=1.3)
    ax[1].step(h, t["oracle"]["fc_kw"], where="mid", color=ps.EXTRA[0], lw=1.0, ls="--")
    ax[1].set_ylabel("Power (kW)"); ax[1].set_title("Fuel-cell output")
    ax[2].plot(h, t[base]["h2_pct"], color=bc, lw=1.1)
    ax[2].plot(h, t["ra_ppo_sel"]["h2_pct"], color=ps.RED, lw=1.3)
    ax[2].plot(h, t["oracle"]["h2_pct"], color=ps.EXTRA[0], lw=1.0, ls="--")
    ax[2].set_ylabel("Tank level (%)"); ax[2].set_title("Hydrogen tank level"); ax[2].set_ylim(0, 100)
    for a in ax:
        a.set_xlabel("Hour of day"); a.set_xticks([0, 6, 12, 18, 23]); a.set_xlim(0, 23)
    fig.tight_layout(w_pad=1.6)
    ps.bottom_legend(fig, ax, ncol=5, y=-0.02)
    ps.save(fig, FIG / "fig_peak_day")


def fig_monthly(mr: pd.DataFrame, rule: str, ref: str = "mpc"):
    """RA-PPO against the best rule with the same information (blue) and the forecast-based MPC (light blue)."""
    sel = mr[mr["month"].isin(range(3, 12))]
    rl = sel[sel["method"] == "ra_ppo"].groupby("month")
    b = sel[sel["method"] == rule].set_index("month")
    o = sel[sel["method"] == ref].set_index("month")
    months = [MONTHS[m - 1] for m in range(3, 12)]
    fig, ax = plt.subplots(1, 2, figsize=NARROW)
    for i, (metric, title, ylab) in enumerate([("peak_red_kw", "Monthly peak reduction", "Reduction (kW)"),
                                                ("net_saving_usd", "Monthly net operating saving", "Saving (USD)")]):
        ps.grouped_bars(ax[i], months, {"RA-PPO (mean of seeds)": rl[metric].mean().values,
                                        LBL[rule]: b[metric].values, LBL[ref]: o[metric].values},
                        colors=[ps.RED, ps.BLUE, ps.LIGHT_BLUE], rotate=45)
        x = np.arange(len(months))
        ax[i].errorbar(x - 0.24, rl[metric].mean().values, yerr=rl[metric].std(ddof=1).values, fmt="none",
                       ecolor="black", elinewidth=0.7, capsize=1.6)
        ax[i].set_title(title); ax[i].set_ylabel(ylab)
        ax[i].axhline(0, color="black", lw=0.6)
    fig.tight_layout(w_pad=2.5)
    ps.bottom_legend(fig, ax, y=-0.01)
    ps.save(fig, FIG / "fig_monthly")


def fig_seeds(mr: pd.DataFrame, an: pd.DataFrame):
    methods = ["ra_ppo", "ra_ppo_nolift", "ra_ppo_nofloor", "ra_ppo_scale", "ppo_direct", "ra_sac"]
    methods = [m for m in methods if m in set(mr["method"])]
    cols = {"ra_ppo": ps.RED, "ra_ppo_nolift": ps.LIGHT_RED, "ra_ppo_nofloor": ps.LIGHT_RED,
            "ra_ppo_scale": ps.LIGHT_RED, "ppo_direct": ps.EXTRA[1], "ra_sac": ps.EXTRA[2]}
    fig, ax = plt.subplots(1, 2, figsize=NARROW)
    det = an[an["stat"] == "det"].set_index("method")
    for i, (metric, title, ylab) in enumerate([("net_saving_usd", "Annual net operating saving", "Saving (USD/yr)"),
                                                ("mean_peak_red_kw", "Mean monthly peak reduction", "Reduction (kW)")]):
        for j, m in enumerate(methods):
            d = mr[mr["method"] == m]
            vals = []
            for s, g in d.groupby("seed"):
                vals.append(g[metric].sum() if metric == "net_saving_usd"
                            else g[g["month"].isin(range(3, 12))]["peak_red_kw"].mean())
            vals = np.array(vals)
            ax[i].scatter(np.full(len(vals), j) + np.linspace(-0.12, 0.12, len(vals)), vals, s=14, color=cols[m],
                          linewidths=0, zorder=3)
            ax[i].hlines(vals.mean(), j - 0.28, j + 0.28, color="black", lw=1.0, zorder=4)
        for ref, ls, lab in [("oracle", (0, (4, 2.5)), "Oracle"), ("mpc", (0, (1.5, 2)), "MPC"), ("at", "-.", "AT")]:
            if ref in det.index:
                ax[i].axhline(det.loc[ref, metric], color=ps.GRAY, lw=1.2, ls=ls, label=lab, zorder=2)
        ax[i].set_xticks(range(len(methods)))
        ax[i].set_xticklabels([LBL[m] for m in methods], rotation=35, ha="right", rotation_mode="anchor")
        ax[i].set_title(title); ax[i].set_ylabel(ylab)
    fig.tight_layout(w_pad=2.5)
    ps.bottom_legend(fig, ax, y=-0.01)
    ps.save(fig, FIG / "fig_seeds")


def ppo_env_steps(curve: pd.DataFrame) -> pd.Series:
    """Actual environment steps of a PPO training curve.  Runs logged before the env_steps column existed record
    the requested budget (multiples of 25,000); PPO completes whole rollouts of 4 x 2,048 = 8,192 steps, so every
    25,000-step call ran 4 rollouts = 32,768 steps (checked against model.num_timesteps in the saved models)."""
    if "env_steps" in curve:
        return curve["env_steps"]
    return (curve["timesteps"] / 25_000 * 32_768).round().astype(int)


def fig_learning():
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.0), sharey=True)
    for k in range(4):
        curves = []
        for f in sorted((RESULTS_DIR / "models" / "ra_ppo").glob(f"fold{k}_seed*/curve.csv")):
            c0 = pd.read_csv(f)
            curves.append(c0.set_index(ppo_env_steps(c0))["J_val_usd"])
        c = pd.concat(curves, axis=1)
        x = c.index / 1e3
        ax[k].fill_between(x, c.min(axis=1), c.max(axis=1), color=ps.LIGHT_RED, alpha=0.5, linewidth=0,
                           label="Seed range")
        ax[k].plot(x, c.mean(axis=1), color=ps.RED, lw=1.3, label="Mean of five seeds")
        ax[k].set_title(f"Fold {k + 1}"); ax[k].set_xlabel("Steps (thousands)")
    ax[0].set_ylabel("Validation saving (USD)")
    fig.tight_layout(w_pad=0.8)
    ps.bottom_legend(fig, ax, y=-0.02)
    ps.save(fig, FIG / "fig_learning")


def fig_mc():
    mc = pd.read_csv(AN / "monte_carlo.csv")
    order = ["RA-PPO", "AT", "RB-Res", "F-Pth", "MPC", "Oracle"]
    cols = [ps.RED, ps.BLUE, ps.EXTRA[2], ps.EXTRA[1], ps.LIGHT_BLUE, ps.GRAY]
    fig, ax = plt.subplots(1, 2, figsize=NARROW)
    for i, (metric, title, ylab) in enumerate([("net_saving_usd", "Annual net operating saving", "Saving (USD/yr)"),
                                                ("peak_red_kw", "Mean monthly peak reduction", "Reduction (kW)")]):
        data = [mc[mc["controller"] == c][metric].values for c in order]
        bp = ax[i].boxplot(data, widths=0.55, patch_artist=True, showfliers=False, whis=(5, 95),
                           medianprops=dict(color="black", lw=1.0), whiskerprops=dict(lw=0.8),
                           capprops=dict(lw=0.8), boxprops=dict(lw=0))
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
        ax[i].set_xticks(range(1, len(order) + 1))
        ax[i].set_xticklabels(order, rotation=25, ha="right", rotation_mode="anchor")
        ax[i].set_title(title); ax[i].set_ylabel(ylab)
    fig.tight_layout(w_pad=2.5)
    ps.save(fig, FIG / "fig_monte_carlo")


def fig_oat(rule_label: str, ref_label: str = "MPC"):
    o = pd.read_csv(AN / "oat_sensitivity.csv")
    nom = o[o["parameter"] == "nominal"]
    panels = [("pv_kwp", "PV array size", "kWp", 10.0), ("p_el_max", "Electrolyzer rating", "kW", 6.0),
              ("tank_kwh", "Tank capacity", "kWh", 120.0), ("p_th", "Peak threshold", "kW", 32.0)]
    fig, ax = plt.subplots(1, 4, figsize=(7.16, 2.1), sharey=True)
    for i, (par, title, unit, v0) in enumerate(panels):
        d = pd.concat([o[o["parameter"] == par], nom.assign(value=v0)])
        for c, col, lw, ls in [("Oracle", ps.GRAY, 1.1, (0, (4, 2.5))), ("RA-PPO", ps.RED, 1.3, "-"),
                               (rule_label, ps.BLUE, 1.1, "-"), (ref_label, ps.LIGHT_BLUE, 1.0, "-")]:
            g = d[d["controller"] == c].sort_values("value")
            ax[i].plot(g["value"], g["net_saving_usd"], color=col, lw=lw, ls=ls, marker="o", ms=3, label=c)
        ax[i].set_title(title); ax[i].set_xlabel(unit)
        ax[i].axhline(0, color="black", lw=0.6)
    ax[0].set_ylabel("Annual saving (USD)")
    fig.tight_layout(w_pad=0.8)
    ps.bottom_legend(fig, ax, y=-0.02)
    ps.save(fig, FIG / "fig_sensitivity")


def main():
    df = load_dataset()
    mr = pd.read_csv(RESULTS_DIR / "monthly_results.csv")
    an = pd.read_csv(AN / "annual_summary.csv")
    base = best_baseline(an)            # strongest causal comparator overall (operation figures of the peak month)
    rule = best_rule(an)                # strongest comparator with the same information as RA-PPO
    peak = df.loc[df["load_kw"].idxmax()]
    fig_data_overview(df)
    # operation figure: the test month in which RA-PPO (pi*) and the best rule differed most, first 13 days
    ts = mr[(mr["method"] == "ra_ppo") & mr["selected"]].set_index("month")["net_saving_usd"]
    tr = mr[mr["method"] == rule].set_index("month")["net_saving_usd"]
    m_op = int((ts - tr).abs().idxmax())
    fig_month_operation(m_op, 1, 13, rule)
    fig_peak_day(int(peak["month"]), int(peak["timestamp"].day), base)
    fig_monthly(mr, rule)
    fig_seeds(mr, an)
    fig_learning()
    fig_mc()
    fig_oat(LBL[rule])
    print("figures written to", FIG, "| best baseline:", base, "| best rule:", rule)


if __name__ == "__main__":
    main()
