"""Core model of the revised study (revision v5).

Corrections relative to the submitted notebook (v4.2):
  * dates are parsed day-first (format "%d/%m/%Y %H:%M"), so all 8,760 hourly rows are used;
  * the simulation step equals the data resolution (dt = 1 h);
  * the tank is recharged by a PV-powered electrolyser driven by the NASA POWER irradiance
    column of the same dataset;
  * demand charges are billed per calendar month;
  * the reward, the action map and the model-selection score are exactly the ones in the paper
    (no hidden clamps, no F-Pth-relative bonuses).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

import os

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Dhalar_Char_Pabna_Bangladesh_AI_Peak_Shaving_Final.csv"
RESULTS_DIR = Path(os.environ.get("HESS_RESULTS", ROOT / "revised_results"))   # override only for pipeline tests

LOAD_SCALE_KW = 50.0          # fixed observation scaling
OBS_DIM = 15                  # base state of Table 6
OBS_DIM_FCST = 20             # base state + 5 causal persistence-forecast features (obs="fcst")


# ----------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class Params:
    dt_h: float = 1.0
    # fuel cell
    p_fc_max: float = 15.0          # kW
    p_fc_min_frac: float = 0.10     # minimum stable output as a fraction of rating
    eta_fc: float = 0.60            # net system efficiency, LHV basis
    # hydrogen tank (kWh_H2, LHV)
    tank_kwh: float = 120.0
    h_min_pct: float = 20.0
    h_max_pct: float = 90.0
    h_init_pct: float = 65.0
    h_res_pct: float = 40.0
    # peak shaving
    p_th: float = 32.0              # kW
    peak_start: int = 18            # window [18:00, 22:00)
    peak_end: int = 22
    # PV-powered electrolyser
    pv_kwp: float = 10.0
    pv_pr: float = 0.80             # PV performance ratio
    p_el_max: float = 6.0           # kW electrical input
    eta_el: float = 0.65            # LHV basis
    # economics
    c_d: float = 10.0               # USD per kW per month (billed on the monthly maximum)
    c_h2: float = 0.0               # USD per kWh_H2 consumed: marginal cost of on-site PV hydrogen whose
                                    # surplus is otherwise curtailed (0.05-0.15 tested in the sensitivity;
                                    # 0.10 was the purchased-hydrogen value of the first submission)
    c_deg: float = 0.03             # USD per kWh_e of fuel-cell output

    @property
    def h_min(self) -> float:
        return self.tank_kwh * self.h_min_pct / 100.0

    @property
    def h_max(self) -> float:
        return self.tank_kwh * self.h_max_pct / 100.0

    @property
    def h_init(self) -> float:
        return self.tank_kwh * self.h_init_pct / 100.0

    @property
    def h_res(self) -> float:
        return self.tank_kwh * self.h_res_pct / 100.0

    @property
    def p_fc_min(self) -> float:
        return self.p_fc_min_frac * self.p_fc_max

    @property
    def fc_cost_per_kwh(self) -> float:
        """USD per kWh_e of fuel-cell output (hydrogen + degradation)."""
        return self.c_h2 / self.eta_fc + self.c_deg


NOMINAL = Params()


@dataclass(frozen=True)
class RewardCfg:
    kappa: float = 10.0     # USD per reward unit
    w_v: float = 0.02       # per kWh of peak-window threshold violation
    w_r: float = 0.05       # per unit of reserve gap (fraction of tank), per step
    w_t: float = 10.0       # terminal: per unit of final reserve shortfall (fraction of tank)


# 4-fold blocked cross-validation by calendar month: every month of 2024 is a test month once.
FOLDS = {
    0: {"test": [1, 5, 9], "val": [6]},
    1: {"test": [2, 6, 10], "val": [7]},
    2: {"test": [3, 7, 11], "val": [8]},
    3: {"test": [4, 8, 12], "val": [9]},
}


def train_months(fold: int) -> list[int]:
    f = FOLDS[fold]
    return [m for m in range(1, 13) if m not in f["test"] and m not in f["val"]]


def fold_of_month(month: int) -> int:
    return (month - 1) % 4


# ----------------------------------------------------------------------------- data
def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    raw = pd.read_csv(path)
    ts = pd.to_datetime(raw["Time"], format="%d/%m/%Y %H:%M")
    df = pd.DataFrame({
        "timestamp": ts,
        "load_kw": raw["Load_W"].astype(float) / 1000.0,
        "ghi": raw["Solar_Irradiance_Wm2"].astype(float),
        "temp_c": raw["Ambient_Temperature_C"].astype(float),
        "wind_ms": raw["Wind_Speed_ms"].astype(float),
        "season_label": raw["Season"],
    }).sort_values("timestamp").reset_index(drop=True)
    df["month"] = df["timestamp"].dt.month
    df["hour"] = df["timestamp"].dt.hour
    df["date"] = df["timestamp"].dt.date
    return df


def make_block(df: pd.DataFrame, mask) -> dict:
    sub = df.loc[mask].reset_index()
    day_index = (sub["timestamp"].dt.normalize() - sub["timestamp"].dt.normalize().iloc[0]).dt.days.to_numpy()
    return {
        "global_index": sub["index"].to_numpy(),
        "timestamp": sub["timestamp"].to_numpy(),
        "load": sub["load_kw"].to_numpy(dtype=float),
        "ghi": sub["ghi"].to_numpy(dtype=float),
        "hour": sub["hour"].to_numpy(dtype=int),
        "day": day_index.astype(int),
        "ndays": int(day_index.max()) + 1,
    }


def month_block(df: pd.DataFrame, month: int) -> dict:
    return make_block(df, df["month"] == month)


def contiguous_train_blocks(df: pd.DataFrame, fold: int) -> list[dict]:
    months = sorted(train_months(fold))
    runs, cur = [], [months[0]]
    for m in months[1:]:
        if m == cur[-1] + 1:
            cur.append(m)
        else:
            runs.append(cur)
            cur = [m]
    runs.append(cur)
    return [make_block(df, df["month"].isin(r)) for r in runs]


def pv_power(p: Params, ghi) -> np.ndarray:
    return np.asarray(ghi, dtype=float) / 1000.0 * p.pv_kwp * p.pv_pr


# ----------------------------------------------------------------------------- physics
def in_window(p: Params, hour: int) -> bool:
    return p.peak_start <= hour < p.peak_end


def hess_step(p: Params, load: float, pv_kw: float, hour: int, H: float, cmd: float):
    """One step of the H2-ESS. Returns (p_fc, p_el, H_next, net_load)."""
    cmd = max(0.0, float(cmd)) if in_window(p, hour) else 0.0
    avail = max(0.0, (H - p.h_min) * p.eta_fc / p.dt_h)
    p_fc = min(cmd, p.p_fc_max, avail)
    if p_fc < p.p_fc_min - 1e-9:
        p_fc = 0.0
    H1 = H - p_fc * p.dt_h / p.eta_fc
    headroom = max(0.0, (p.h_max - H1) / (p.eta_el * p.dt_h))
    p_el = min(max(pv_kw, 0.0), p.p_el_max, headroom)
    H2 = min(H1 + p_el * p.eta_el * p.dt_h, p.h_max)
    net = max(0.0, load - p_fc)
    return p_fc, p_el, H2, net


def fpth_command(p: Params, load: float, hour: int, H: float, threshold: float | None = None) -> float:
    th = p.p_th if threshold is None else threshold
    if in_window(p, hour) and load > th + 1e-9 and H > p.h_min + 1e-9:
        return min(p.p_fc_max, load - th)
    return 0.0


# ----------------------------------------------------------------------------- simulation
class SimState:
    """Information available to a controller at step t (causal)."""

    def __init__(self, p: Params, block: dict, meas: np.ndarray, pv: np.ndarray, full_df: pd.DataFrame | None):
        self.p, self.block, self.meas, self.pv, self.full_df = p, block, meas, pv, full_df
        self.n = len(meas)
        self.t = 0
        self.H = p.h_init
        self.M_prev = p.p_th
        self.prev_fc = 0.0
        self.h2_prod = np.zeros(self.n)     # kWh_H2 produced at each step


def build_obs(p: Params, meas: np.ndarray, t: int, H: float, prev_fc: float, M_prev: float,
              h2_24h: float, hour: int, day_idx: int, ndays: int) -> np.ndarray:
    S = LOAD_SCALE_KW
    L = float(meas[t])
    Lp = float(meas[t - 1]) if t > 0 else L
    mean3 = float(np.mean(meas[max(0, t - 2):t + 1]))
    max24 = float(np.max(meas[max(0, t - 23):t + 1]))
    win = 1.0 if in_window(p, hour) else 0.0
    return np.array([
        L / S, Lp / S, (L - Lp) / S,
        math.sin(2 * math.pi * hour / 24.0), math.cos(2 * math.pi * hour / 24.0),
        H / p.tank_kwh,
        prev_fc / p.p_fc_max,
        win * max(0.0, L - p.p_th) / S,
        mean3 / S, max24 / S,
        M_prev / S,
        win,
        max(0.0, p.h_res - H) / p.tank_kwh,
        h2_24h / p.tank_kwh,
        (ndays - day_idx) / 31.0,
    ], dtype=np.float32)


def forecast_feats(p: Params, meas: np.ndarray, t: int, hour: int, M_prev: float) -> np.ndarray:
    """Causal persistence information of the kind the MPC uses (same hour of the previous day).

    Only loads of the current billing month (or training episode) up to hour t are used, so no value of
    another month enters the state.  Features (divided by the load scale where they are powers):
      1. f_eve: persistence forecast of the maximum load over the rest of the current evening window,
         or over the next window outside it (yesterday's load at the same hours);
      2. f_eve - M_prev: how far that forecast exceeds the month-to-date billed peak;
      3. maximum and 4. mean of the last seven 24-h load maxima;
      5. share of these seven maxima above M_prev (how often recent days would have raised the bill)."""
    S = LOAD_SCALE_KW
    vals, started = [], False
    for k in range(1, 25):
        h = (hour + k) % 24
        if in_window(p, h):
            i = t + k - 24
            vals.append(float(meas[i]) if i >= 0 else float(meas[t]))
            started = True
        elif started:
            break
    f_eve = max(vals) if vals else 0.0
    maxima = [float(np.max(meas[t - 24 * (j + 1) + 1:t - 24 * j + 1])) for j in range(7) if t - 24 * (j + 1) + 1 >= 0]
    if not maxima:
        maxima = [float(np.max(meas[:t + 1]))]
    d7 = np.asarray(maxima)
    return np.array([f_eve / S, (f_eve - M_prev) / S, d7.max() / S, d7.mean() / S, float(np.mean(d7 > M_prev))],
                    dtype=np.float32)


def obs_from_state(s: SimState, obs_mode: str = "base") -> np.ndarray:
    t = s.t
    h2_24h = float(np.sum(s.h2_prod[max(0, t - 24):t]))
    hour = int(s.block["hour"][t])
    o = build_obs(s.p, s.meas, t, s.H, s.prev_fc, s.M_prev, h2_24h, hour, int(s.block["day"][t]),
                  int(s.block["ndays"]))
    if obs_mode == "fcst":
        o = np.concatenate([o, forecast_feats(s.p, s.meas, t, hour, s.M_prev)])
    return o


def simulate(p: Params, block: dict, controller, load_mult=None, meas_override=None,
             full_df: pd.DataFrame | None = None) -> dict:
    load = block["load"] * (1.0 if load_mult is None else load_mult)
    meas = load if meas_override is None else meas_override
    pv = pv_power(p, block["ghi"])
    s = SimState(p, block, meas, pv, full_df)
    n = s.n
    fc, el, Hs, net, cmds = (np.zeros(n) for _ in range(5))
    controller.reset(s)
    H, M, prev_fc = p.h_init, p.p_th, 0.0
    for t in range(n):
        s.t, s.H, s.M_prev, s.prev_fc = t, H, M, prev_fc
        cmd = controller.command(s)
        p_fc, p_el, H, n_t = hess_step(p, load[t], pv[t], int(block["hour"][t]), H, cmd)
        s.h2_prod[t] = p_el * p.eta_el * p.dt_h
        fc[t], el[t], Hs[t], net[t], cmds[t] = p_fc, p_el, H, n_t, cmd
        M = max(M, n_t)
        prev_fc = p_fc
    return {"load": load, "pv": pv, "fc": fc, "el": el, "H": Hs, "net": net, "cmd": cmds,
            "hour": block["hour"], "day": block["day"], "timestamp": block["timestamp"], "p": p}


# ----------------------------------------------------------------------------- metrics
def month_metrics(res: dict) -> dict:
    p: Params = res["p"]
    load, net, fc, H = res["load"], res["net"], res["fc"], res["H"]
    win = (res["hour"] >= p.peak_start) & (res["hour"] < p.peak_end)
    dt = p.dt_h
    peak_before, peak_after = float(load.max()), float(net.max())
    vio = np.maximum(0.0, net - p.p_th) * win
    fc_kwh = float(fc.sum() * dt)
    h2_used = fc_kwh / p.eta_fc
    starts = int(np.sum((fc[1:] > 0) & (fc[:-1] <= 0)) + (fc[0] > 0))
    days = res["day"]
    daily_before = np.array([load[days == d].max() for d in np.unique(days)])
    daily_after = np.array([net[days == d].max() for d in np.unique(days)])
    dpr = 100.0 * (daily_before - daily_after) / daily_before
    exceed_days = daily_before > p.p_th
    off_win_max = float(load[~win].max())
    demand_saving = (peak_before - peak_after) * p.c_d
    h2_cost = h2_used * p.c_h2
    deg_cost = fc_kwh * p.c_deg
    return {
        "peak_before_kw": peak_before,
        "peak_after_kw": peak_after,
        "peak_red_kw": peak_before - peak_after,
        "peak_red_pct": 100.0 * (peak_before - peak_after) / peak_before,
        "off_window_max_kw": off_win_max,
        "p95_net_kw": float(np.percentile(net, 95)),
        "time_above_h": float(np.sum(vio > 1e-9) * dt),
        "violation_kwh": float(vio.sum() * dt),
        "fc_kwh": fc_kwh,
        "h2_used_kwh": h2_used,
        "h2_produced_kwh": float(np.sum(res["el"]) * p.eta_el * dt),
        "fc_starts": starts,
        "final_h2_pct": float(100.0 * H[-1] / p.tank_kwh),
        "min_h2_pct": float(100.0 * H.min() / p.tank_kwh),
        "mean_h2_pct": float(100.0 * H.mean() / p.tank_kwh),
        "hours_below_reserve": int(np.sum(H < p.h_res - 1e-9)),
        "mean_daily_peak_red_pct": float(dpr[exceed_days].mean()) if exceed_days.any() else 0.0,
        "demand_saving_usd": demand_saving,
        "h2_cost_usd": h2_cost,
        "deg_cost_usd": deg_cost,
        "net_saving_usd": demand_saving - h2_cost - deg_cost,
        "kw_per_mwh_fc": (peak_before - peak_after) / (fc_kwh / 1000.0) if fc_kwh > 1e-9 else 0.0,
    }


def daily_peak_reductions(res: dict) -> np.ndarray:
    """Per-day peak reduction (%) on days whose original daily peak exceeds the threshold."""
    p = res["p"]
    out = []
    for d in np.unique(res["day"]):
        m = res["day"] == d
        b, a = res["load"][m].max(), res["net"][m].max()
        if b > p.p_th:
            out.append(100.0 * (b - a) / b)
    return np.array(out)


# ----------------------------------------------------------------------------- rule controllers
class Typical:
    name = "Typical"

    def reset(self, s):
        pass

    def command(self, s):
        return 0.0


class FPth:
    name = "F-Pth"

    def reset(self, s):
        pass

    def command(self, s):
        return fpth_command(s.p, float(s.meas[s.t]), int(s.block["hour"][s.t]), s.H)


class AdaptiveThreshold:
    """Shaves only above the month-to-date peak (no benefit below an already billed peak)."""
    name = "AT"

    def reset(self, s):
        pass

    def command(self, s):
        th = max(s.p.p_th, s.M_prev)
        return fpth_command(s.p, float(s.meas[s.t]), int(s.block["hour"][s.t]), s.H, threshold=th)


class ReserveRule:
    """Hydrogen-level-dependent threshold: rises linearly by `delta` kW as H falls from H_res to H_min."""
    name = "RB-Res"

    def __init__(self, delta: float):
        self.delta = float(delta)

    def reset(self, s):
        pass

    def command(self, s):
        p = s.p
        frac = min(1.0, max(0.0, (p.h_res - s.H) / max(p.h_res - p.h_min, 1e-9)))
        th = p.p_th + self.delta * frac
        return fpth_command(p, float(s.meas[s.t]), int(s.block["hour"][s.t]), s.H, threshold=th)


# ----------------------------------------------------------------------------- LP-based controllers
def _solve_peak_lp(p: Params, H0: float, load_f: np.ndarray, pv_f: np.ndarray, win_f: np.ndarray,
                   z_floor: float, time_limit: float = 60.0):
    """Mixed-integer program used by MPC and Oracle:
        min C_d z + c_fc sum f - eps (production + final level)
        s.t. tank dynamics, z >= load - f, z >= z_floor,
             f_k * dt / eta_fc <= h_{k-1} - H_min   (hydrogen present at the start of the hour, as in hess_step)
             f_k = 0 or P_min <= f_k <= P_max       (binary on/off variable u_k, as in hess_step)
    Every plan is thus executable by the simulator without modification."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix, vstack
    N = len(load_f)
    eps = 1e-4
    dt = p.dt_h
    win_f = np.asarray(win_f, dtype=bool)
    # variables x = [f (N), e (N), h (N), z, u (N)]; h_k is the tank energy after step k
    iF, iE, iH, iZ, iU = 0, N, 2 * N, 3 * N, 3 * N + 1
    nv = 4 * N + 1
    c = np.zeros(nv)
    c[iF:iF + N] = p.fc_cost_per_kwh * dt
    c[iE:iE + N] = -eps * p.eta_el * dt          # tie-break: prefer producing hydrogen
    c[iH + N - 1] = -eps                          # tie-break: prefer a fuller tank at the end
    c[iZ] = p.c_d
    k = np.arange(N)
    # dynamics: h_k - h_{k-1} + (dt/eta_fc) f_k - eta_el dt e_k = 0   (h_{-1} = H0)
    rows = np.concatenate([k, k[1:], k, k])
    cols = np.concatenate([iH + k, iH + k[1:] - 1, iF + k, iE + k])
    vals = np.concatenate([np.ones(N), -np.ones(N - 1), np.full(N, dt / p.eta_fc), np.full(N, -p.eta_el * dt)])
    A_dyn = coo_matrix((vals, (rows, cols)), shape=(N, nv))
    b_dyn = np.zeros(N)
    b_dyn[0] = H0
    # peak: -f_k - z <= -load_k
    A_pk = coo_matrix((np.concatenate([-np.ones(N), -np.ones(N)]), (np.concatenate([k, k]),
                       np.concatenate([iF + k, np.full(N, iZ)]))), shape=(N, nv))
    # start-of-hour availability: (dt/eta) f_k - h_{k-1} <= -H_min  (k >= 1);  (dt/eta) f_0 <= H0 - H_min
    rows = np.concatenate([k, k[1:]])
    cols = np.concatenate([iF + k, iH + k[1:] - 1])
    vals = np.concatenate([np.full(N, dt / p.eta_fc), -np.ones(N - 1)])
    A_av = coo_matrix((vals, (rows, cols)), shape=(N, nv))
    ub_av = np.full(N, -p.h_min)
    ub_av[0] = H0 - p.h_min
    # on/off: f_k - (P_min + tol) u_k >= 0 ;  f_k - P_max u_k <= 0
    pmin = p.p_fc_min + 1e-4
    A_lo = coo_matrix((np.concatenate([np.ones(N), np.full(N, -pmin)]),
                       (np.concatenate([k, k]), np.concatenate([iF + k, iU + k]))), shape=(N, nv))
    A_hi = coo_matrix((np.concatenate([np.ones(N), np.full(N, -p.p_fc_max)]),
                       (np.concatenate([k, k]), np.concatenate([iF + k, iU + k]))), shape=(N, nv))
    A = vstack([A_dyn, A_pk, A_av, A_lo, A_hi]).tocsr()
    lb = np.concatenate([b_dyn, np.full(N, -np.inf), np.full(N, -np.inf), np.zeros(N), np.full(N, -np.inf)])
    ub = np.concatenate([b_dyn, -np.asarray(load_f, dtype=float), ub_av, np.full(N, np.inf), np.zeros(N)])
    xl = np.concatenate([np.zeros(N), np.zeros(N), np.full(N, p.h_min), [z_floor], np.zeros(N)])
    xu = np.concatenate([np.where(win_f, p.p_fc_max, 0.0),
                         np.minimum(p.p_el_max, np.maximum(np.asarray(pv_f, dtype=float), 0.0)),
                         np.full(N, p.h_max), [np.inf], win_f.astype(float)])
    integrality = np.concatenate([np.zeros(3 * N + 1), np.ones(N)])
    sol = milp(c, constraints=LinearConstraint(A, lb, ub), bounds=Bounds(xl, xu), integrality=integrality,
               options={"time_limit": time_limit, "mip_rel_gap": 1e-6})
    if sol.x is None:
        return None
    f = sol.x[iF:iF + N].copy()
    f[f < p.p_fc_min] = 0.0                        # numerical cleanup of off-state values
    return f, sol.x[iZ]


class MPC:
    """Rolling-horizon MILP with persistence forecasts.

    The forecast of hour t+k is the most recent measured value of the same hour of day at or before t,
    i.e. index t + k - 24*ceil(k/24) for k >= 1, and the measured load for k = 0.  No future value is used.
    `model_params` is the internal model of the controller (None: the true design parameters).  In the
    Monte Carlo analysis it is set to the nominal parameters, so the MPC does not know the sampled
    efficiencies or the sampled PV performance ratio."""
    name = "MPC"

    def __init__(self, horizon: int = 48, model_params: Params | None = None):
        self.N = horizon
        self.model_params = model_params

    def reset(self, s):
        self.mp = self.model_params if self.model_params is not None else s.p
        df = s.full_df
        g0 = int(s.block["global_index"][0])
        lo = max(0, g0 - 48)
        self.hist_load = df["load_kw"].to_numpy(dtype=float)[lo:g0]
        self.hist_ghi = df["ghi"].to_numpy(dtype=float)[lo:g0]
        self.nh = len(self.hist_load)

    def command(self, s):
        p, t = s.p, s.t
        hour = int(s.block["hour"][t])
        if not in_window(p, hour):
            return 0.0
        N = min(self.N, s.n - t)                                    # do not plan beyond the billing month
        load_series = np.concatenate([self.hist_load, np.asarray(s.meas[:t + 1], dtype=float)])
        pv_series = pv_power(self.mp, np.concatenate([self.hist_ghi, s.block["ghi"][:t + 1]]))
        T = self.nh + t                                             # current hour in the series
        k = np.arange(N)
        lag_load = np.where(k == 0, 0, 24 * np.ceil(k / 24.0)).astype(int)
        lag_pv = (24 * np.ceil(np.maximum(k, 1) / 24.0)).astype(int)
        load_f = load_series[np.clip(T + k - lag_load, 0, T)]
        pv_f = pv_series[np.clip(T + k - lag_pv, 0, T)]
        hours = (hour + k) % 24
        win_f = (hours >= p.peak_start) & (hours < p.peak_end)
        out = _solve_peak_lp(self.mp, s.H, load_f, pv_f, win_f, s.M_prev)
        if out is None:
            return fpth_command(p, float(s.meas[t]), hour, s.H)
        return float(out[0][0])


class Oracle:
    """Perfect-foresight MILP over the whole billing month (upper bound, not a causal controller).
    It knows the true load and PV of the month and uses the same constraints as the simulator,
    including the minimum fuel-cell output (binary on/off variables in _solve_peak_lp).
    Like every other controller it shaves only above the contractual threshold P_th."""
    name = "Oracle"

    def reset(self, s):
        p = s.p
        win = (s.block["hour"] >= p.peak_start) & (s.block["hour"] < p.peak_end)
        out = _solve_peak_lp(p, p.h_init, np.asarray(s.meas, dtype=float), s.pv, win, p.p_th)
        self.plan = out[0] if out is not None else np.zeros(s.n)

    def command(self, s):
        return float(self.plan[s.t])


# ----------------------------------------------------------------------------- RL action map
@dataclass(frozen=True)
class ActionCfg:
    mode: str = "scale"          # "scale" (alpha x F-Pth command), "level" (shaving level of the F-Pth rule),
                                 # "rlevel" (residual on the threshold of the reserve-floor rule) or "direct"
    alpha_lo: float = 0.0
    alpha_hi: float = 1.0
    level_span: float = 20.0     # "level": the shaving level L lies in [P_th, P_th + level_span] kW
    mtd_floor: bool = False      # "level": never shave below the month-to-date billed peak, L >= M(t-1)
    obs: str = "base"            # "base": state of Table 6; "fcst": plus the persistence features
    lift: bool = False           # minimum-output-aware command: a positive command below P_min becomes P_min
    base_delta: float = 0.0      # "rlevel": slope of the reserve-floor rule (set per fold by action_for_fold)
    res_span: float = 10.0       # "rlevel": the residual moves the threshold offset by at most +-res_span kW
    level_max: float = 25.0      # "rlevel": the threshold offset lies in [0, level_max] kW


# Slope delta (kW) of the reserve-floor rule per fold, chosen on the eight TRAINING months of each fold
# (base_rule_delta.py); no validation or test month enters the choice.
RLEVEL_DELTA = {0: 8.0, 1: 19.0, 2: 14.0, 3: 14.0}


def action_for_fold(cfg: ActionCfg, fold: int) -> ActionCfg:
    return replace(cfg, base_delta=RLEVEL_DELTA[fold]) if cfg.mode == "rlevel" else cfg


def obs_dim(cfg: ActionCfg) -> int:
    return OBS_DIM_FCST if cfg.obs == "fcst" else OBS_DIM


def lift_min_output(p: Params, cmd: float) -> float:
    """Minimum-output-aware command: the fuel cell cannot run between 0 and P_min, so a positive request below
    P_min is raised to P_min instead of being discarded by the constraint layer."""
    return p.p_fc_min if 0.0 < cmd < p.p_fc_min else cmd


def reserve_floor_threshold(p: Params, M_prev: float, offset: float) -> float:
    """Never shave below the month-to-date billed peak M(t-1): that would spend hydrogen without lowering the bill."""
    return max(p.p_th + offset, M_prev)


def reserve_fraction(p: Params, H: float) -> float:
    """0 at or above the reserve target H_res, 1 at the minimum level H_min."""
    return min(1.0, max(0.0, (p.h_res - H) / max(p.h_res - p.h_min, 1e-9)))


def rl_command(cfg: ActionCfg, a: float, p: Params, load_meas: float, hour: int, H: float,
               M_prev: float | None = None) -> float:
    a = float(np.clip(a, -1.0, 1.0))
    if cfg.mode == "scale":
        alpha = cfg.alpha_lo + (a + 1.0) / 2.0 * (cfg.alpha_hi - cfg.alpha_lo)
        cmd = alpha * fpth_command(p, load_meas, hour, H)
    elif cfg.mode == "level":
        # the policy raises the threshold of the F-Pth rule; the command never exceeds the F-Pth command
        level = p.p_th + (a + 1.0) / 2.0 * cfg.level_span
        if cfg.mtd_floor and M_prev is not None:
            level = max(level, M_prev)
        cmd = fpth_command(p, load_meas, hour, H, threshold=level)
    elif cfg.mode == "rlevel":
        # residual on the reserve-floor rule: offset = delta * reserve fraction + a * res_span, never below M(t-1)
        offset = min(cfg.level_max, max(0.0, cfg.base_delta * reserve_fraction(p, H) + a * cfg.res_span))
        th = reserve_floor_threshold(p, p.p_th if M_prev is None else M_prev, offset)
        cmd = fpth_command(p, load_meas, hour, H, threshold=th)
    else:
        cmd = (a + 1.0) / 2.0 * p.p_fc_max if in_window(p, hour) else 0.0
    return lift_min_output(p, cmd) if cfg.lift else cmd


class ReserveFloorRule:
    """Deterministic base rule of the residual design: threshold max(P_th + delta * reserve fraction, M(t-1)) with
    the minimum-output-aware command (the 'rule alone' of the ablation study)."""
    name = "RF-Rule"

    def __init__(self, delta: float):
        self.delta = float(delta)

    def reset(self, s):
        pass

    def command(self, s):
        p = s.p
        th = reserve_floor_threshold(p, s.M_prev, self.delta * reserve_fraction(p, s.H))
        return lift_min_output(p, fpth_command(p, float(s.meas[s.t]), int(s.block["hour"][s.t]), s.H, threshold=th))


class Lifted:
    """Wraps a rule controller with the minimum-output-aware command."""

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name

    def reset(self, s):
        self.inner.reset(s)

    def command(self, s):
        return lift_min_output(s.p, self.inner.command(s))


class RLController:
    def __init__(self, model, action_cfg: ActionCfg, name: str = "RA-PPO"):
        self.model, self.cfg, self.name = model, action_cfg, name

    def reset(self, s):
        pass

    def command(self, s):
        obs = obs_from_state(s, self.cfg.obs)
        a, _ = self.model.predict(obs, deterministic=True)
        return rl_command(self.cfg, float(np.asarray(a).ravel()[0]), s.p, float(s.meas[s.t]),
                          int(s.block["hour"][s.t]), s.H, s.M_prev)


def with_params(p: Params, **kw) -> Params:
    return replace(p, **kw)
