"""Write LaTeX table bodies and number macros from the analysis outputs (no hand transcription).

Outputs: revised_results/tables/*.tex and revised_results/tables/numbers.tex
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from hess_core import RESULTS_DIR

AN = RESULTS_DIR / "analysis"
TB = RESULTS_DIR / "tables"
LBL = {"typical": "Typical", "fpth": "F-Pth", "at": "AT", "rbres": "RB-Res", "mpc": "MPC", "oracle": "Oracle",
       "ra_ppo": "RA-PPO", "ra_sac": "RA-SAC", "ppo_direct": "PPO direct action",
       "ra_ppo_nores": "No reserve terms", "ra_ppo_noterm": "No terminal term",
       "ra_ppo_nolift": "No minimum-output command", "ra_ppo_nofloor": "No month-to-date floor",
       "ra_ppo_scale": "Scale action $\\alpha\\in[0,1]$",
       "ra_ppo_v1range": "Range $[0.70,1.05]$", "ra_ppo_wr_hi": "$w_{\\mathrm{r}}=0.20$",
       "ra_ppo_wv_hi": "$w_{\\mathrm{v}}=0.10$"}
MACROS: dict[str, str] = {}


def f(x, d=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:,.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def pm(m, s, d=1):
    return f"{f(m, d)} $\\pm$ {f(s, d)}"


def macro(name, value):
    MACROS[name] = value


def row(an, method, stat):
    r = an[(an["method"] == method) & (an["stat"] == stat)]
    return r.iloc[0] if len(r) else None


def main_table(an):
    lines = []
    cols = [("net_saving_usd", 1), ("share_of_oracle_pct", 1), ("mean_peak_red_kw", 2), ("mean_peak_red_pct", 1),
            ("mean_daily_peak_red_pct", 1), ("time_above_h", 0), ("violation_kwh", 0), ("fc_kwh", 0),
            ("fc_starts", 0), ("hours_below_reserve", 0)]
    # controllers without forecast and solver first; MPC and the Oracle below the rule as references
    order = [("typical", "det"), ("fpth", "det"), ("at", "det"), ("rbres", "det"),
             ("ra_sac", "mean"), ("ra_ppo", "mean"), ("ra_ppo", "selected"), ("midrule", None),
             ("mpc", "det"), ("oracle", "det")]
    for m, st in order:
        if m == "midrule":
            lines.append("\\midrule")
            continue
        r = row(an, m, st)
        if r is None:
            continue
        sd = row(an, m, "sd") if st == "mean" else None
        name = LBL[m] + (" ($\\pi^{*}$)" if st == "selected" else "")
        cells = []
        for c, d in cols:
            if c == "share_of_oracle_pct" and m in ("typical",):
                cells.append("0.0")
                continue
            if sd is not None and c != "share_of_oracle_pct":
                cells.append(pm(r[c], sd[c], d))
            else:
                cells.append(f(r[c], d))
        lines.append(" & ".join([("\\textbf{" + name + "}") if m == "ra_ppo" else name] + cells) + " \\\\")
    (TB / "main_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def ablation_table(an):
    lines = []
    for m in ["ra_ppo", "ra_ppo_nolift", "ra_ppo_nofloor", "ra_ppo_scale", "ppo_direct", "ra_ppo_nores",
              "ra_ppo_noterm", "ra_ppo_v1range", "ra_ppo_wr_hi", "ra_ppo_wv_hi", "ra_sac"]:
        r, sd = row(an, m, "mean"), row(an, m, "sd")
        if r is None:
            continue
        # single-column table: the seed count (5, or 3 for the weight variants) is stated in the caption
        cells = [pm(r["net_saving_usd"], sd["net_saving_usd"], 1), pm(r["mean_peak_red_kw"], sd["mean_peak_red_kw"], 2),
                 pm(r["fc_kwh"], sd["fc_kwh"], 0), pm(r["hours_below_reserve"], sd["hours_below_reserve"], 0)]
        lines.append(" & ".join([LBL[m]] + cells) + " \\\\")
    (TB / "ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def seed_table(ps):
    d = ps[ps["method"] == "ra_ppo"]
    lines = []
    for s, g in d.groupby("seed"):
        g = g.set_index("fold")
        cells = []
        for k in range(4):
            mark = "$^{*}$" if bool(g.loc[k, "selected"]) else ""
            cells.append(f"{f(g.loc[k, 'J_val_usd'], 1)} / {f(g.loc[k, 'test_net_saving_usd'], 1)}{mark}")
        cells.append(f(g["test_net_saving_usd"].sum(), 1))
        lines.append(" & ".join([str(int(s))] + cells) + " \\\\")
    (TB / "per_seed.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tests_table(t):
    """Net-saving tests (the peak-reduction tests stay in analysis/paired_tests.csv)."""
    lines = []
    for metric, unit, d in [("net_saving_usd", "USD", 1)]:
        g = t[t["metric"] == metric]
        for _, r in g.iterrows():
            lines.append(" & ".join([
                LBL.get(r["other"], r["other"]),
                f"{f(r['mean_diff'], d)} [{f(r['ci_lo'], d)}, {f(r['ci_hi'], d)}]",
                f"{int(r['wins'])}/{int(r['losses'])}",
                ("$<$0.001" if r["wilcoxon_p_holm"] < 0.001 else f(r["wilcoxon_p_holm"], 3)),
                ("$<$0.001" if r["ttest_p"] < 0.001 else f(r["ttest_p"], 3))]) + " \\\\")
    (TB / "paired_tests.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def breakeven_table(be):
    lines = []
    for c, g in be.groupby("controller", sort=False):
        g = g.set_index("c_h2")
        lines.append(" & ".join([c] + [f(g.loc[x, "break_even_c_d"], 2) for x in [0.0, 0.05, 0.10, 0.15]]) + " \\\\")
    (TB / "breakeven.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def mc_table(mc):
    lines = []
    for c in ["F-Pth", "AT", "RB-Res", "MPC", "RA-PPO", "Oracle"]:
        g = mc[mc["controller"] == c]
        if g.empty:
            continue
        q = g["net_saving_usd"].quantile([0.05, 0.5, 0.95]).to_numpy()
        k = g["peak_red_kw"].quantile([0.05, 0.5, 0.95]).to_numpy()
        lines.append(" & ".join([c, f"{f(q[1], 1)} [{f(q[0], 1)}, {f(q[2], 1)}]",
                                 f"{f(k[1], 2)} [{f(k[0], 2)}, {f(k[2], 2)}]"]) + " \\\\")
    (TB / "monte_carlo.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def loss_table(ml):
    lines = []
    base = ml[(ml["case"] == "dropout") & (ml["dropout_rate"] == 0.0)].groupby("controller")["net_saving_usd"].mean()
    for label, sel in [("No loss", (ml["case"] == "dropout") & (ml["dropout_rate"] == 0.0)),
                       ("5\\% of hours lost", (ml["case"] == "dropout") & (ml["dropout_rate"] == 0.05)),
                       ("20\\% of hours lost", (ml["case"] == "dropout") & (ml["dropout_rate"] == 0.20)),
                       ("One-hour lagged load", ml["case"] == "lag1h")]:
        g = ml[sel].groupby("controller")["net_saving_usd"].mean()
        lines.append(" & ".join([label] + [f(g.get(c, np.nan), 1) for c in ["F-Pth", "AT", "RB-Res", "MPC", "RA-PPO"]]) + " \\\\")
    (TB / "measurement_loss.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return base


def main():
    TB.mkdir(parents=True, exist_ok=True)
    an = pd.read_csv(AN / "annual_summary.csv")
    main_table(an)
    ablation_table(an)
    seed_table(pd.read_csv(AN / "per_seed.csv"))
    tests_table(pd.read_csv(AN / "paired_tests.csv"))
    breakeven_table(pd.read_csv(AN / "break_even.csv"))
    mc_table(pd.read_csv(AN / "monte_carlo.csv"))
    loss_table(pd.read_csv(AN / "measurement_loss.csv"))
    lat = json.load(open(AN / "latency.json"))
    json.dump({k: v for k, v in lat.items()}, open(TB / "latency_copy.json", "w"), indent=2)
    print("tables written to", TB)


if __name__ == "__main__":
    main()
