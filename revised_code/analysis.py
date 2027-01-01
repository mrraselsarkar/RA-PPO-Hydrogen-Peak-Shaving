"""Post-processing: annual tables, paired tests, economic sensitivity, Monte Carlo uncertainty,
one-at-a-time sensitivity, measurement-loss test and controller latency.

Run after evaluate_all.py.  Outputs go to revised_results/analysis/.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from hess_core import (FOLDS, MPC, NOMINAL, RESULTS_DIR, AdaptiveThreshold, FPth, Lifted, Oracle, ReserveRule,
                       RLController, action_for_fold, build_obs, hess_step, load_dataset, month_block, month_metrics,
                       rl_command, simulate)
from rl_env import METHODS

OUT = RESULTS_DIR / "analysis"
DET = ["fpth", "at", "rbres", "mpc", "oracle"]
RL_MAIN = ["ra_ppo", "ra_sac", "ppo_direct", "ra_ppo_nores", "ra_ppo_noterm", "ra_ppo_nolift", "ra_ppo_nofloor",
           "ra_ppo_scale", "ra_ppo_v1range", "ra_ppo_wr_hi", "ra_ppo_wv_hi"]
SUM_COLS = ["net_saving_usd", "demand_saving_usd", "h2_cost_usd", "deg_cost_usd", "peak_red_kw", "fc_kwh",
            "h2_used_kwh", "h2_produced_kwh", "time_above_h", "violation_kwh", "fc_starts", "hours_below_reserve"]
EXCEED_MONTHS = list(range(3, 12))      # months whose original peak exceeds P_th (Mar-Nov)


# ----------------------------------------------------------------------------- annual aggregation
def annual(df_m: pd.DataFrame) -> dict:
    a = {c: float(df_m[c].sum()) for c in SUM_COLS}
    ex = df_m[df_m["month"].isin(EXCEED_MONTHS)]
    a["mean_peak_red_kw"] = float(ex["peak_red_kw"].mean())
    a["mean_peak_red_pct"] = float(ex["peak_red_pct"].mean())
    a["mean_daily_peak_red_pct"] = float(ex["mean_daily_peak_red_pct"].mean())
    a["n_months"] = int(df_m["month"].nunique())
    return a


def annual_table(mr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in ["typical"] + DET:
        d = mr[mr["method"] == name]
        if len(d):
            rows.append({"method": name, "label": d["label"].iloc[0], "stat": "det", **annual(d)})
    for name in RL_MAIN:
        d = mr[mr["method"] == name]
        if d.empty:
            continue
        per_seed = pd.DataFrame([annual(g) for _, g in d.groupby("seed")])
        mean, sd = per_seed.mean(), per_seed.std(ddof=1)
        rows.append({"method": name, "label": d["label"].iloc[0], "stat": "mean", **mean.to_dict(),
                     "n_seeds": len(per_seed)})
        rows.append({"method": name, "label": d["label"].iloc[0], "stat": "sd", **sd.to_dict()})
        rows.append({"method": name, "label": d["label"].iloc[0], "stat": "selected",
                     **annual(d[d["selected"]])})
    t = pd.DataFrame(rows)
    orc = float(t.loc[t["method"] == "oracle", "net_saving_usd"].iloc[0])
    t["share_of_oracle_pct"] = np.where(t["stat"] != "sd", 100 * t["net_saving_usd"] / orc, np.nan)
    return t


def per_seed_table(mr: pd.DataFrame, sel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (name, k, s), g in mr[mr["kind"] == "rl"].groupby(["method", "fold", "seed"]):
        a = {c: float(g[c].sum()) for c in ["net_saving_usd", "peak_red_kw", "fc_kwh"]}
        j = sel[(sel["method"] == name) & (sel["fold"] == k) & (sel["seed"] == s)]
        rows.append({"method": name, "fold": k, "seed": s, "J_val_usd": float(j["best_J_val_usd"].iloc[0]),
                     "best_step": int(j["best_step"].iloc[0]), "selected": bool(j["selected"].iloc[0]),
                     "test_net_saving_usd": a["net_saving_usd"], "test_peak_red_kw_sum": a["peak_red_kw"],
                     "test_fc_kwh": a["fc_kwh"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- paired tests
def paired_tests(mr: pd.DataFrame, ref: str = "ra_ppo", n_boot: int = 10_000) -> pd.DataFrame:
    rng = np.random.default_rng(7)

    def monthly(name, metric):
        d = mr[mr["method"] == name]
        return d.groupby("month")[metric].mean().reindex(range(1, 13))

    rows = []
    for metric in ["net_saving_usd", "peak_red_kw"]:
        x = monthly(ref, metric)
        for other in ["fpth", "at", "rbres", "mpc", "ra_sac", "ppo_direct", "ra_ppo_nores", "ra_ppo_noterm",
                      "ra_ppo_nolift", "ra_ppo_nofloor", "ra_ppo_scale", "ra_ppo_v1range", "oracle"]:
            if other not in set(mr["method"]):
                continue
            y = monthly(other, metric)
            d = (x - y).to_numpy()
            nz = d[np.abs(d) > 1e-9]
            w_p = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 2 else np.nan
            t_p = float(stats.ttest_rel(x, y).pvalue) if np.std(d) > 1e-12 else np.nan
            boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
            rows.append({"metric": metric, "ref": ref, "other": other, "mean_diff": float(d.mean()),
                         "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5)),
                         "n_nonzero": int(len(nz)), "wins": int(np.sum(d > 1e-9)), "losses": int(np.sum(d < -1e-9)),
                         "wilcoxon_p": w_p, "ttest_p": t_p})
    t = pd.DataFrame(rows)
    for metric, g in t.groupby("metric"):          # Holm correction within each metric
        p = g["wilcoxon_p"].fillna(1.0).to_numpy()
        order = np.argsort(p)
        adj = np.empty_like(p)
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (len(p) - rank) * p[i]))
            adj[i] = running
        t.loc[g.index, "wilcoxon_p_holm"] = adj
    return t


# ----------------------------------------------------------------------------- economic sensitivity
def economic_sensitivity(mr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    groups = {"F-Pth": mr[mr["method"] == "fpth"], "AT": mr[mr["method"] == "at"],
              "RB-Res": mr[mr["method"] == "rbres"], "MPC": mr[mr["method"] == "mpc"],
              "RA-PPO (mean of seeds)": mr[mr["method"] == "ra_ppo"], "Oracle": mr[mr["method"] == "oracle"]}
    rows, be = [], []
    for label, d in groups.items():
        nseed = max(1, d["seed"].nunique()) if label.startswith("RA-PPO") else 1
        pk = d["peak_red_kw"].sum() / nseed
        h2 = d["h2_used_kwh"].sum() / nseed
        fc = d["fc_kwh"].sum() / nseed
        for cd in [2.5, 5.0, 10.0, 15.0, 20.0]:
            for ch2 in [0.0, 0.05, 0.10, 0.15]:
                rows.append({"controller": label, "c_d": cd, "c_h2": ch2,
                             "annual_net_saving_usd": cd * pk - ch2 * h2 - NOMINAL.c_deg * fc})
        for ch2 in [0.0, 0.05, 0.10, 0.15]:
            be.append({"controller": label, "c_h2": ch2,
                       "break_even_c_d": (ch2 * h2 + NOMINAL.c_deg * fc) / pk if pk > 1e-9 else np.inf})
    return pd.DataFrame(rows), pd.DataFrame(be)


# ----------------------------------------------------------------------------- shared policy loading
_MODELS: dict = {}
_DELTA: dict = {}
_DF = None


def _init_worker():
    global _MODELS, _DELTA, _DF
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    _DF = load_dataset()
    sel = pd.read_csv(RESULTS_DIR / "selected_policies.csv")
    for k in FOLDS:
        s = int(sel[(sel["method"] == "ra_ppo") & (sel["fold"] == k) & (sel["selected"])]["seed"].iloc[0])
        _MODELS[k] = PPO.load(RESULTS_DIR / "models" / "ra_ppo" / f"fold{k}_seed{s}" / "best_model.zip", device="cpu")
    _DELTA = {int(k): v for k, v in json.load(open(RESULTS_DIR / "rbres_delta_by_fold.json")).items()}


def _controllers(k: int, with_mpc=True, with_oracle=True, mpc_model=None):
    # every rule uses the same minimum-output-aware command as RA-PPO
    c = [("F-Pth", Lifted(FPth())), ("AT", Lifted(AdaptiveThreshold())), ("RB-Res", Lifted(ReserveRule(_DELTA[k]))),
         ("RA-PPO", RLController(_MODELS[k], action_for_fold(METHODS["ra_ppo"]["action"], k)))]
    if with_mpc:
        c.append(("MPC", MPC(48, model_params=mpc_model)))
    if with_oracle:
        c.append(("Oracle", Oracle()))
    return c


def _year(p, load_mult_fn=None, meas_fn=None, with_mpc=True, with_oracle=True, rng=None, mpc_model=None):
    acc = {}
    for m in range(1, 13):
        k = (m - 1) % 4
        blk = month_block(_DF, m)
        mult = load_mult_fn(blk, rng) if load_mult_fn else None
        load = blk["load"] * (1.0 if mult is None else mult)
        meas = meas_fn(load, rng) if meas_fn else load
        for name, c in _controllers(k, with_mpc, with_oracle, mpc_model=mpc_model):
            r = month_metrics(simulate(p, blk, c, load_mult=mult, meas_override=meas, full_df=_DF))
            a = acc.setdefault(name, {"net_saving_usd": 0.0, "peak_red_kw": [], "fc_kwh": 0.0,
                                      "violation_kwh": 0.0, "hours_below_reserve": 0})
            a["net_saving_usd"] += r["net_saving_usd"]
            a["fc_kwh"] += r["fc_kwh"]
            a["violation_kwh"] += r["violation_kwh"]
            a["hours_below_reserve"] += r["hours_below_reserve"]
            if m in EXCEED_MONTHS:
                a["peak_red_kw"].append(r["peak_red_kw"])
    return [{"controller": n, **{k: (float(np.mean(v)) if isinstance(v, list) else v) for k, v in a.items()}}
            for n, a in acc.items()]


# ----------------------------------------------------------------------------- Monte Carlo
MC_DIST = {
    "daily_load_factor_sd": 0.05,      # N(1, 0.05) per day, clipped to [0.85, 1.15]
    "hourly_noise_sd": 0.02,           # N(0, 0.02) relative, per hour
    "eta_fc": (0.50, 0.62),            # uniform
    "eta_el": (0.58, 0.70),            # uniform
    "pv_pr": (0.70, 0.88),             # uniform
    "h_init_pct": (40.0, 85.0),        # uniform
}


def _mc_sample(i: int):
    rng = np.random.default_rng(10_000 + i)
    p = replace(NOMINAL, eta_fc=float(rng.uniform(*MC_DIST["eta_fc"])), eta_el=float(rng.uniform(*MC_DIST["eta_el"])),
                pv_pr=float(rng.uniform(*MC_DIST["pv_pr"])), h_init_pct=float(rng.uniform(*MC_DIST["h_init_pct"])))

    def mult(blk, r):
        days = blk["day"]
        f = np.clip(r.normal(1.0, MC_DIST["daily_load_factor_sd"], days.max() + 1), 0.85, 1.15)
        return f[days] * (1.0 + r.normal(0.0, MC_DIST["hourly_noise_sd"], len(days)))

    # the MPC plans with the nominal model: it does not know the sampled efficiencies or PV ratio
    rows = _year(p, load_mult_fn=mult, rng=rng, mpc_model=replace(NOMINAL, h_init_pct=p.h_init_pct))
    for r in rows:
        r.update({"sample": i, "eta_fc": p.eta_fc, "eta_el": p.eta_el, "pv_pr": p.pv_pr, "h_init_pct": p.h_init_pct})
    return rows


# ----------------------------------------------------------------------------- one-at-a-time sensitivity
OAT = [("nominal", {}), ("pv_kwp", {"pv_kwp": 5.0}), ("pv_kwp", {"pv_kwp": 15.0}),
       ("p_el_max", {"p_el_max": 3.0}), ("p_el_max", {"p_el_max": 9.0}),
       ("tank_kwh", {"tank_kwh": 90.0}), ("tank_kwh", {"tank_kwh": 180.0}),
       ("p_th", {"p_th": 30.0}), ("p_th", {"p_th": 35.0}),
       ("p_fc_max", {"p_fc_max": 10.0}), ("p_fc_max", {"p_fc_max": 20.0})]


def _oat_case(i: int):
    name, kw = OAT[i]
    p = replace(NOMINAL, **kw)
    rows = _year(p, with_mpc=True)
    val = list(kw.values())[0] if kw else np.nan
    for r in rows:
        r.update({"parameter": name, "value": val})
    return rows


# ----------------------------------------------------------------------------- measurement loss
def _dropout_case(args):
    rate, rep = args
    rng = np.random.default_rng(500 + rep + int(rate * 1000))

    def meas(load, r):
        out = load.copy()
        lost = r.random(len(load)) < rate
        for t in range(1, len(load)):
            if lost[t]:
                out[t] = out[t - 1]            # sample-and-hold of the last valid measurement
        return out

    rows = _year(NOMINAL, meas_fn=meas, with_mpc=True, with_oracle=False, rng=rng)
    for r in rows:
        r.update({"case": "dropout", "dropout_rate": rate, "rep": rep})
    return rows


def _lag_case(_):
    """Controllers observe the load of the previous hour instead of the current hour (leakage check)."""
    def meas(load, r):
        out = np.empty_like(load)
        out[0] = load[0]
        out[1:] = load[:-1]
        return out

    rows = _year(NOMINAL, meas_fn=meas, with_mpc=True, with_oracle=False)
    for r in rows:
        r.update({"case": "lag1h", "dropout_rate": np.nan, "rep": 0})
    return rows


# ----------------------------------------------------------------------------- latency
def latency() -> dict:
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    sel = pd.read_csv(RESULTS_DIR / "selected_policies.csv")
    s = int(sel[(sel["method"] == "ra_ppo") & (sel["fold"] == 0) & (sel["selected"])]["seed"].iloc[0])
    path = RESULTS_DIR / "models" / "ra_ppo" / f"fold0_seed{s}" / "best_model.zip"
    model = PPO.load(path, device="cpu")
    pol = model.policy
    actor = torch.nn.Sequential(pol.mlp_extractor.policy_net, pol.action_net).eval()
    n_actor = sum(p.numel() for p in actor.parameters())
    n_total = sum(p.numel() for p in pol.parameters())
    x = torch.zeros(1, 15)
    with torch.no_grad():
        for _ in range(200):
            actor(x)
        t0 = time.perf_counter()
        for _ in range(20_000):
            actor(x)
        t_fwd = (time.perf_counter() - t0) / 20_000
    # numpy-only forward (what an embedded controller would run)
    W = [(l.weight.detach().numpy(), l.bias.detach().numpy()) for l in actor.modules() if isinstance(l, torch.nn.Linear)]
    xn = np.zeros(15, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(20_000):
        h = np.tanh(W[0][0] @ xn + W[0][1])
        h = np.tanh(W[1][0] @ h + W[1][1])
        _ = W[2][0] @ h + W[2][1]
    t_np = (time.perf_counter() - t0) / 20_000
    # complete control step: features + inference + action map + constraint layer
    df = load_dataset()
    blk = month_block(df, 5)
    load = blk["load"]
    t0 = time.perf_counter()
    H, M = NOMINAL.h_init, NOMINAL.p_th
    for t in range(len(load)):
        o = build_obs(NOMINAL, load, t, H, 0.0, M, 0.0, int(blk["hour"][t]), int(blk["day"][t]), blk["ndays"])
        a, _ = model.predict(o, deterministic=True)
        c = rl_command(METHODS["ra_ppo"]["action"], float(a[0]), NOMINAL, float(load[t]), int(blk["hour"][t]), H, M)
        _, _, H, net = hess_step(NOMINAL, float(load[t]), 0.0, int(blk["hour"][t]), H, c)
        M = max(M, net)
    t_step = (time.perf_counter() - t0) / len(load)
    macs = sum(w.shape[0] * w.shape[1] for w, _ in W)
    try:
        cpu = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        cpu = platform.processor()
    return {"cpu": cpu, "threads": 1, "actor_params": int(n_actor), "policy_params_total": int(n_total),
            "actor_float32_kb": n_actor * 4 / 1024, "model_zip_kb": os.path.getsize(path) / 1024,
            "actor_macs": int(macs), "torch_forward_us": t_fwd * 1e6, "numpy_forward_us": t_np * 1e6,
            "full_step_us": t_step * 1e6}


# ----------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mr = pd.read_csv(RESULTS_DIR / "monthly_results.csv")
    sel = pd.read_csv(RESULTS_DIR / "selected_policies.csv")

    annual_table(mr).to_csv(OUT / "annual_summary.csv", index=False)
    per_seed_table(mr, sel).to_csv(OUT / "per_seed.csv", index=False)
    paired_tests(mr).to_csv(OUT / "paired_tests.csv", index=False)
    grid, be = economic_sensitivity(mr)
    grid.to_csv(OUT / "economic_grid.csv", index=False)
    be.to_csv(OUT / "break_even.csv", index=False)
    print("tables written", flush=True)

    with Pool(16, initializer=_init_worker) as pool:
        mc = [r for rows in pool.map(_mc_sample, range(int(os.environ.get("HESS_MC_N", 200)))) for r in rows]
        pd.DataFrame(mc).to_csv(OUT / "monte_carlo.csv", index=False)
        print("Monte Carlo done", flush=True)
        oat = [r for rows in pool.map(_oat_case, range(len(OAT))) for r in rows]
        pd.DataFrame(oat).to_csv(OUT / "oat_sensitivity.csv", index=False)
        print("OAT done", flush=True)
        cases = [(rate, rep) for rate in [0.0, 0.05, 0.20] for rep in range(10)]
        dl = [r for rows in pool.map(_dropout_case, cases) for r in rows]
        dl += [r for rows in pool.map(_lag_case, [0]) for r in rows]
        pd.DataFrame(dl).to_csv(OUT / "measurement_loss.csv", index=False)
        print("measurement-loss test done", flush=True)

    json.dump(latency(), open(OUT / "latency.json", "w"), indent=2)
    json.dump(MC_DIST, open(OUT / "mc_distributions.json", "w"), indent=2)
    print("analysis finished", flush=True)


if __name__ == "__main__":
    main()
