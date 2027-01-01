"""Design pilot of revision v6 on training/validation data only (no test month is used).

Compares four action/state designs with the adopted v5 design (scale action, base state) under the
settings of the v5 pilot: gamma 0.999, initial log std -1, two pilot seeds per fold (901, 902),
600,000 steps, evaluation on the validation month every 25,000 steps.
  ra_ppo_lvl    level action (the policy raises the F-Pth threshold)
  ra_ppo_lvlm   level action, never below the month-to-date billed peak
  ra_ppo_lvlmf  level action, month-to-date floor, persistence-forecast state
  ra_ppo_fc     scale action, persistence-forecast state
Results: revised_results/models_pilot_v6/<method>/fold<k>_seed<s>/{curve.csv, summary.json}
Usage: python pilot_design_v6.py [workers]
"""
import subprocess
import sys
import time
from pathlib import Path

METHODS = ["ra_ppo_lvlmf", "ra_ppo_lvlm", "ra_ppo_lvl", "ra_ppo_fc"]
here = Path(__file__).resolve().parent
res = here.parent / "revised_results" / "models_pilot_v6"
jobs = [(m, k, s) for m in METHODS for k in (0, 1, 2, 3) for s in (901, 902)
        if not (res / m / f"fold{k}_seed{s}" / "summary.json").exists()]
workers = int(sys.argv[1]) if len(sys.argv) > 1 else 18
running, t0 = [], time.time()
print(f"{len(jobs)} pilot runs, {workers} workers", flush=True)
while jobs or running:
    while jobs and len(running) < workers:
        m, k, s = jobs.pop(0)
        cmd = [sys.executable, str(here / "train_rl.py"), "--method", m, "--fold", str(k), "--seed", str(s),
               "--steps", "600000", "--eval-every", "25000", "--tag", "_pilot_v6"]
        running.append((subprocess.Popen(cmd, cwd=here, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), (m, k, s)))
    time.sleep(5)
    still = []
    for p, tag in running:
        if p.poll() is None:
            still.append((p, tag))
        else:
            print(f"[{time.time() - t0:6.0f} s] {tag}: {'ok' if p.returncode == 0 else 'FAILED'}", flush=True)
    running = still
print(f"pilot v6 done in {time.time() - t0:.0f} s", flush=True)
