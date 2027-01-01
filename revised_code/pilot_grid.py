"""Design pilot on training/validation data only (no test month is used).

Stage 1 (stopped early): with c_H2 = 0.10 USD/kWh_H2 every RA-PPO configuration converged to the
idle policy (J_val = 0), so the base case uses the marginal cost of PV hydrogen (c_H2 = 0).
Stage 2 (this script): discount factor and initial policy noise under c_H2 = 0.
Results: revised_results/models_pilot_<cfg>/ra_ppo/fold<k>_seed<s>/curve.csv
"""
import subprocess
import sys
import time
from pathlib import Path

CFGS = {
    "g995_ch0": ["--gamma", "0.995", "--c-h2", "0"],
    "g999_ch0": ["--gamma", "0.999", "--c-h2", "0"],
    "g9995_ch0": ["--gamma", "0.9995", "--c-h2", "0"],
    "g999_ls_ch0": ["--gamma", "0.999", "--log-std-init", "-1", "--c-h2", "0"],
}
here = Path(__file__).resolve().parent
res = here.parent / "revised_results"
skip = {("g999_ch0", 0, 901)}                      # already running from stage 1
jobs = [(c, k, s) for c in CFGS for k in (0, 1, 2, 3) for s in (901, 902) if (c, k, s) not in skip]
running, workers = [], int(sys.argv[1]) if len(sys.argv) > 1 else 16
while jobs or running:
    while jobs and len(running) < workers:
        c, k, s = jobs.pop(0)
        cmd = [sys.executable, str(here / "train_rl.py"), "--method", "ra_ppo", "--fold", str(k), "--seed", str(s),
               "--steps", "600000", "--eval-every", "25000", "--tag", f"_pilot_{c}"] + CFGS[c]
        running.append(subprocess.Popen(cmd, cwd=here, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    time.sleep(3)
    running = [p for p in running if p.poll() is None]
print("pilot grid done")
