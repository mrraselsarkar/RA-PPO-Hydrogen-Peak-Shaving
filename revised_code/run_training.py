"""Launch every training run in parallel (resumable: finished runs are skipped).

Usage: python run_training.py [--workers 18] [--steps 350000]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from hess_core import FOLDS, RESULTS_DIR

SEEDS = [11, 22, 33, 44, 55]
# SAC performs one gradient update per environment step, so 300,000 steps give 300,000 updates,
# far more than PPO performs in 600,000 steps (about 23,000 minibatch updates).
SAC_STEPS = 300_000
PLAN = {   # method: seeds
    "ra_sac": SEEDS,
    "ra_ppo": SEEDS,
    "ra_ppo_nores": SEEDS,
    "ra_ppo_noterm": SEEDS,
    "ra_ppo_nolift": SEEDS,
    "ra_ppo_nofloor": SEEDS,
    "ra_ppo_scale": SEEDS,
    "ppo_direct": SEEDS,
    "ra_ppo_v1range": SEEDS,
    "ra_ppo_wr_hi": SEEDS[:3],
    "ra_ppo_wv_hi": SEEDS[:3],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--steps", type=int, default=600_000)
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    log_dir = RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for method, seeds in PLAN.items():          # SAC first: it is the slowest
        for k in FOLDS:
            for s in seeds:
                if not (RESULTS_DIR / "models" / method / f"fold{k}_seed{s}" / "summary.json").exists():
                    jobs.append((method, k, s))
    print(f"{len(jobs)} runs to train with {args.workers} workers", flush=True)

    running, t0 = [], time.time()
    while jobs or running:
        while jobs and len(running) < args.workers:
            method, k, s = jobs.pop(0)
            log = open(log_dir / f"{method}_fold{k}_seed{s}.log", "w")
            steps = SAC_STEPS if method == "ra_sac" else args.steps
            cmd = [sys.executable, str(here / "train_rl.py"), "--method", method, "--fold", str(k),
                   "--seed", str(s), "--steps", str(steps)]
            running.append((subprocess.Popen(cmd, cwd=here, stdout=log, stderr=subprocess.STDOUT), log, (method, k, s)))
        time.sleep(5)
        still = []
        for proc, log, tag in running:
            if proc.poll() is None:
                still.append((proc, log, tag))
            else:
                log.close()
                status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
                print(f"[{time.time() - t0:7.0f} s] {tag[0]} fold{tag[1]} seed{tag[2]}: {status}", flush=True)
        running = still
    print(f"all runs finished in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
