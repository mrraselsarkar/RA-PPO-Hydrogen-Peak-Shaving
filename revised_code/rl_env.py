"""Gymnasium environment and method registry for the RL controllers."""
from __future__ import annotations

from dataclasses import replace

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from hess_core import (ActionCfg, Params, RewardCfg, build_obs, forecast_feats, hess_step, in_window, obs_dim,
                       pv_power, rl_command)

EPISODE_DAYS = 30                       # one billing period per episode
RAND_LOAD = (0.90, 1.10)                # load multiplier, uniform, per episode
RAND_H_INIT = (50.0, 85.0)              # initial H2 level (%), uniform
RAND_TANK = (100.0, 150.0)              # tank capacity (kWh_H2), uniform
RAND_PV_PR = (0.70, 0.90)               # PV performance ratio, uniform

# Action map of RA-PPO (revision v7, adopted in pilot_design_v7.py on validation months): the policy sets the
# shaving level of the F-Pth rule, the level never falls below the month-to-date billed peak, and a positive
# command below the minimum stable output is raised to it.
LEVEL = ActionCfg("level", mtd_floor=True, lift=True)

METHODS = {
    # name: algorithm, action map, reward, seeds
    "ra_ppo":         dict(algo="ppo", action=LEVEL, reward=RewardCfg(), label="RA-PPO"),
    "ra_ppo_nores":   dict(algo="ppo", action=LEVEL, reward=RewardCfg(w_r=0.0, w_t=0.0),
                           label="RA-PPO w/o reserve terms"),
    "ra_ppo_noterm":  dict(algo="ppo", action=LEVEL, reward=RewardCfg(w_t=0.0),
                           label="RA-PPO w/o terminal term"),
    "ra_ppo_nolift":  dict(algo="ppo", action=ActionCfg("level", mtd_floor=True), reward=RewardCfg(),
                           label="RA-PPO w/o minimum-output-aware command"),
    "ra_ppo_nofloor": dict(algo="ppo", action=ActionCfg("level", lift=True), reward=RewardCfg(),
                           label="RA-PPO w/o month-to-date floor"),
    "ra_ppo_scale":   dict(algo="ppo", action=ActionCfg("scale", 0.0, 1.0), reward=RewardCfg(),
                           label="RA-PPO, scale action of revision 1"),
    "ppo_direct":     dict(algo="ppo", action=ActionCfg("direct", lift=True), reward=RewardCfg(),
                           label="PPO direct action"),
    "ra_ppo_v1range": dict(algo="ppo", action=ActionCfg("scale", 0.70, 1.05), reward=RewardCfg(),
                           label="RA-PPO, alpha in [0.70, 1.05]"),
    "ra_sac":         dict(algo="sac", action=LEVEL, reward=RewardCfg(), label="RA-SAC"),
    "ra_ppo_wr_hi":   dict(algo="ppo", action=LEVEL, reward=RewardCfg(w_r=0.20), label="RA-PPO, w_r x4"),
    "ra_ppo_wv_hi":   dict(algo="ppo", action=LEVEL, reward=RewardCfg(w_v=0.10), label="RA-PPO, w_v x5"),
    # design study (revision v6): shaving-level action (A) and persistence-forecast state (B)
    "ra_ppo_lvl":     dict(algo="ppo", action=ActionCfg("level"), reward=RewardCfg(),
                           label="RA-PPO, level action"),
    "ra_ppo_lvlm":    dict(algo="ppo", action=ActionCfg("level", mtd_floor=True), reward=RewardCfg(),
                           label="RA-PPO, level action with month-to-date floor"),
    "ra_ppo_lvlmf":   dict(algo="ppo", action=ActionCfg("level", mtd_floor=True, obs="fcst"), reward=RewardCfg(),
                           label="RA-PPO, level action, month-to-date floor and forecast state"),
    "ra_ppo_fc":      dict(algo="ppo", action=ActionCfg("scale", 0.0, 1.0, obs="fcst"), reward=RewardCfg(),
                           label="RA-PPO, scale action and forecast state"),
    # design study (revision v7): minimum-output-aware command (lift) and residual on the reserve-floor rule
    "ra_ppo_rlevel":  dict(algo="ppo", action=ActionCfg("rlevel", lift=True), reward=RewardCfg(),
                           label="RA-PPO, residual threshold on the reserve-floor rule"),
    "ra_ppo_lvlm_lift": dict(algo="ppo", action=ActionCfg("level", mtd_floor=True, lift=True), reward=RewardCfg(),
                             label="RA-PPO, level action with month-to-date floor and lift"),
    "ra_ppo_scale_lift": dict(algo="ppo", action=ActionCfg("scale", 0.0, 1.0, lift=True), reward=RewardCfg(),
                              label="RA-PPO, scale action with lift"),
}


class PeakShavingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, blocks: list[dict], base_p: Params, action_cfg: ActionCfg, reward_cfg: RewardCfg,
                 episode_days: int = EPISODE_DAYS, randomize: bool = True):
        super().__init__()
        self.blocks, self.base_p = blocks, base_p
        self.acfg, self.rcfg = action_cfg, reward_cfg
        self.E, self.randomize = episode_days, randomize
        self.obs_dim = obs_dim(action_cfg)
        self.observation_space = spaces.Box(-5.0, 5.0, (self.obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.n_starts = np.array([max(1, b["ndays"] - self.E + 1) for b in blocks], dtype=float)

    # ------------------------------------------------------------------ helpers
    def _obs(self) -> np.ndarray:
        t = self.t
        h2_24h = float(np.sum(self.h2_prod[max(0, t - 24):t]))
        o = build_obs(self.p, self.load, t, self.H, self.prev_fc, self.M, h2_24h,
                      int(self.hour[t]), int(self.day[t]), self.ndays)
        if self.acfg.obs == "fcst":       # loads of this episode only, as in the test months
            o = np.concatenate([o, forecast_feats(self.p, self.load, t, int(self.hour[t]), self.M)])
        return o

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        bi = int(rng.choice(len(self.blocks), p=self.n_starts / self.n_starts.sum()))
        b = self.blocks[bi]
        d0 = int(rng.integers(0, int(self.n_starts[bi])))
        m = (b["day"] >= d0) & (b["day"] < d0 + self.E)
        p = self.base_p
        mult = 1.0
        if self.randomize:
            p = replace(p, tank_kwh=float(rng.uniform(*RAND_TANK)), h_init_pct=float(rng.uniform(*RAND_H_INIT)),
                        pv_pr=float(rng.uniform(*RAND_PV_PR)))
            mult = float(rng.uniform(*RAND_LOAD))
        self.p = p
        self.load = b["load"][m] * mult
        self.pv = pv_power(p, b["ghi"][m])
        self.hour = b["hour"][m]
        self.day = b["day"][m] - d0
        self.ndays = int(self.day.max()) + 1
        self.n = len(self.load)
        self.t, self.H, self.M, self.prev_fc = 0, p.h_init, p.p_th, 0.0
        self.h2_prod = np.zeros(self.n)
        return self._obs(), {}

    def step(self, action):
        p, r_cfg, t = self.p, self.rcfg, self.t
        L, hour = float(self.load[t]), int(self.hour[t])
        cmd = rl_command(self.acfg, float(np.asarray(action).ravel()[0]), p, L, hour, self.H, self.M)
        p_fc, p_el, H_next, net = hess_step(p, L, float(self.pv[t]), hour, self.H, cmd)
        inc = max(0.0, net - self.M)
        vio = max(0.0, net - p.p_th) if in_window(p, hour) else 0.0
        cost = p.c_d * inc + p.fc_cost_per_kwh * p_fc * p.dt_h
        gap = max(0.0, p.h_res - H_next) / p.tank_kwh
        reward = -cost / r_cfg.kappa - r_cfg.w_v * vio * p.dt_h - r_cfg.w_r * gap
        self.h2_prod[t] = p_el * p.eta_el * p.dt_h
        self.M = max(self.M, net)
        self.H, self.prev_fc = H_next, p_fc
        self.t += 1
        terminated = self.t >= self.n
        if terminated:
            reward -= r_cfg.w_t * max(0.0, p.h_res - self.H) / p.tank_kwh
            obs = np.zeros(self.obs_dim, dtype=np.float32)
        else:
            obs = self._obs()
        return obs, float(reward), terminated, False, {}
