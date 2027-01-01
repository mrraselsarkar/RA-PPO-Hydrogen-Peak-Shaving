"""Train one RL controller for one fold and one seed.

Usage: python train_rl.py --method ra_ppo --fold 0 --seed 11 [--steps 350000] [--eval-every 20000]
Outputs (revised_results/models/<method>/fold<k>_seed<s>/): best_model.zip, curve.csv, summary.json
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from hess_core import (FOLDS, NOMINAL, RESULTS_DIR, RLController, action_for_fold, contiguous_train_blocks,
                       load_dataset, month_block, month_metrics, simulate)
from rl_env import METHODS, PeakShavingEnv

N_ENVS_PPO = 4


# Chosen in the design pilot (pilot_grid.py, validation months only): gamma 0.999 and an initial
# log standard deviation of -1 gave the highest mean best validation score (59.7 USD over 8 runs).
GAMMA = 0.999
LOG_STD_INIT = -1.0
STEPS = 600_000
EVAL_EVERY = 25_000


def make_model(method: str, env, seed: int, gamma: float = GAMMA, log_std_init: float = LOG_STD_INIT):
    cfg = METHODS[method]
    if cfg["algo"] == "ppo":
        return PPO("MlpPolicy", env, learning_rate=1.5e-4, n_steps=2048, batch_size=256, n_epochs=10,
                   gamma=gamma, gae_lambda=0.97, clip_range=0.20, ent_coef=0.001, vf_coef=0.50,
                   max_grad_norm=0.50, target_kl=0.02,
                   policy_kwargs=dict(net_arch=[256, 256], activation_fn=torch.nn.Tanh, ortho_init=False,
                                      log_std_init=log_std_init),
                   seed=seed, device="cpu", verbose=0)
    return SAC("MlpPolicy", env, learning_rate=3e-4, buffer_size=400_000, learning_starts=5_000, batch_size=256,
               tau=0.005, gamma=gamma, train_freq=1, gradient_steps=1,
               policy_kwargs=dict(net_arch=[256, 256]), seed=seed, device="cpu", verbose=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    ap.add_argument("--gamma", type=float, default=GAMMA)
    ap.add_argument("--log-std-init", type=float, default=LOG_STD_INIT)
    ap.add_argument("--c-h2", type=float, default=None, help="override hydrogen cost (USD/kWh_H2)")
    ap.add_argument("--tag", default="", help="suffix for the output folder (pilot runs)")
    args = ap.parse_args()

    torch.set_num_threads(1)
    cfg = dict(METHODS[args.method])
    cfg["action"] = action_for_fold(cfg["action"], args.fold)      # per-fold base rule of the residual design
    out = RESULTS_DIR / ("models" + args.tag) / args.method / f"fold{args.fold}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    base_p = NOMINAL if args.c_h2 is None else replace(NOMINAL, c_h2=args.c_h2)

    df = load_dataset()
    blocks = contiguous_train_blocks(df, args.fold)
    val_block = month_block(df, FOLDS[args.fold]["val"][0])

    def make_env(rank: int):
        def _f():
            env = PeakShavingEnv(blocks, base_p, cfg["action"], cfg["reward"])
            env.reset(seed=args.seed * 1000 + rank)
            return Monitor(env)
        return _f

    n_envs = N_ENVS_PPO if cfg["algo"] == "ppo" else 1
    vec = DummyVecEnv([make_env(i) for i in range(n_envs)])
    model = make_model(args.method, vec, args.seed, gamma=args.gamma, log_std_init=args.log_std_init)

    curve, best_j, best_step, best_env, done = [], -np.inf, 0, 0, 0
    t0 = time.time()
    while done < args.steps:
        chunk = min(args.eval_every, args.steps - done)
        model.learn(total_timesteps=chunk, reset_num_timesteps=False, progress_bar=False)
        done += chunk
        res = simulate(base_p, val_block, RLController(model, cfg["action"]))
        m = month_metrics(res)
        ep_rew = [e["r"] for e in model.ep_info_buffer] if len(model.ep_info_buffer) else [np.nan]
        # "timesteps" is the requested budget so far.  PPO collects whole rollouts (4 x 2048 = 8,192 steps), so each
        # learn(25,000) call runs 32,768 environment steps; "env_steps" records the actual count (model.num_timesteps).
        curve.append({"timesteps": done, "env_steps": int(model.num_timesteps), "J_val_usd": m["net_saving_usd"],
                      "val_peak_red_pct": m["peak_red_pct"],
                      "val_fc_kwh": m["fc_kwh"], "val_final_h2_pct": m["final_h2_pct"],
                      "val_hours_below_reserve": m["hours_below_reserve"],
                      "train_ep_reward_mean": float(np.mean(ep_rew)), "wall_s": time.time() - t0})
        if m["net_saving_usd"] > best_j + 1e-9:
            best_j, best_step, best_env = m["net_saving_usd"], done, int(model.num_timesteps)
            model.save(out / "best_model")
        pd.DataFrame(curve).to_csv(out / "curve.csv", index=False)

    json.dump({"method": args.method, "fold": args.fold, "seed": args.seed, "best_J_val_usd": best_j,
               "best_step": best_step, "total_steps": done, "best_env_steps": best_env,
               "total_env_steps": int(model.num_timesteps), "wall_s": time.time() - t0},
              open(out / "summary.json", "w"), indent=2)
    print(f"done {args.method} fold{args.fold} seed{args.seed}: best J_val={best_j:.2f} USD at {best_step} "
          f"steps, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
