"""Design pilot of revision v7 on training/validation data only (no test month is used).

Same protocol as pilot_design_v6.py (gamma 0.999, initial log std -1, pilot seeds 901 and 902, 600,000 steps,
evaluation on the validation month every 25,000 steps).  Designs:
  ra_ppo_rlevel      residual threshold on the reserve-floor rule (month-to-date floor, minimum-output-aware
                     command, per-fold slope from base_rule_delta.py)
  ra_ppo_lvlm_lift   level action with month-to-date floor and minimum-output-aware command
  ra_ppo_scale_lift  adopted v5 scale action with the minimum-output-aware command

Decision rule, fixed before the runs: a design replaces the v5 design only if its mean best validation score over
the 8 pilot runs exceeds both the v5 design (59.6 USD) and the mean validation saving of MPC (65.7 USD).
Results: revised_results/models_pilot_v7/<method>/fold<k>_seed<s>/{curve.csv, summary.json}
Usage: python pilot_design_v7.py [workers]
"""
import subprocess
import sys
import time
from pathlib import Path

METHODS = ["ra_ppo_rlevel", "ra_ppo_lvlm_lift", "ra_ppo_scale_lift"]
here = Path(__file__).resolve().parent
res = here.parent / "revised_results" / "models_pilot_v7"
jobs = [(m, k, s) for m in METHODS for k in (0, 1, 2, 3) for s in (901, 902)
        if not (res / m / f"fold{k}_seed{s}" / "summary.json").exists()]
workers = int(sys.argv[1]) if len(sys.argv) > 1 else 18
running, t0 = [], time.time()
print(f"{len(jobs)} pilot runs, {workers} workers", flush=True)
while jobs or running:
    while jobs and len(running) < workers:
        m, k, s = jobs.pop(0)
        cmd = [sys.executable, str(here / "train_rl.py"), "--method", m, "--fold", str(k), "--seed", str(s),
               "--steps", "600000", "--eval-every", "25000", "--tag", "_pilot_v7"]
        running.append((subprocess.Popen(cmd, cwd=here, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL), (m, k, s)))
    time.sleep(5)
    still = []
    for p, tag in running:
        if p.poll() is None:
            still.append((p, tag))
        else:
            print(f"[{time.time() - t0:6.0f} s] {tag}: {'ok' if p.returncode == 0 else 'FAILED'}", flush=True)
    running = still
print(f"pilot v7 done in {time.time() - t0:.0f} s", flush=True)
