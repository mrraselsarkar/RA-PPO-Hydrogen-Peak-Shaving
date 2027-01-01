# Revised code: reserve-aware PPO for hydrogen peak shaving (revision v7)

This folder replaces the notebook `code of the model.ipynb` of the first submission.

## What changed relative to the notebook (v4.2)

| Issue in v4.2 | Fix in v5 |
|---|---|
| `pd.to_datetime(..., errors="coerce")` read the day-first dates month-first and silently dropped every row with day > 12 (3,456 of 8,760 rows kept, order scrambled) | Dates parsed with `format="%d/%m/%Y %H:%M"`; all 8,760 hourly rows used |
| `dt_minutes = 5` on hourly data (every kWh 1/12 of its true value) | `dt_h = 1.0`, equal to the data resolution |
| Pre-charged tank, no refilling | PV-powered electrolyser driven by the irradiance column of the same CSV |
| One demand charge over the whole test horizon | Demand charge per calendar month |
| Hidden alpha clamps and F-Pth-relative bonuses in the reward | Reward, action map and selection score exactly as in the paper |
| One chronological split (22 days of test data after the date bug) | 4-fold blocked cross-validation; every month of 2024 is a test month once |
| Only Typical and F-Pth as references | AT, RB-Res, MPC and Oracle; MPC and Oracle are MILPs with the same constraints as the simulator (minimum FC output as binary, start-of-hour hydrogen), MPC forecasts by causal persistence |
| Commands below the minimum fuel-cell output (1.5 kW) were set to zero by the constraint layer, so small excesses passed unshaved | Every threshold controller raises such a command to the minimum output (`lift_min_output`, rules wrapped in `Lifted`) |
| RA-PPO scaled the F-Pth command by alpha | RA-PPO (v7) sets the shaving level L = P_th + 20 kW (a+1)/2 of the rule, never below the month-to-date peak (`ActionCfg("level", mtd_floor=True, lift=True)`); the scale action is kept as the ablation `ra_ppo_scale` |

## Files

- `hess_core.py`: parameters, data loading, H2-ESS physics, rule controllers, MPC, Oracle LP, metrics
- `rl_env.py`: Gymnasium environment and the registry of RL methods and ablations
- `train_rl.py`: trains one method, fold and seed; keeps the best validation checkpoint
- `pilot_grid.py`: design pilot on validation months (discount factor, initial policy noise)
- `run_training.py`: launches all training runs in parallel (resumable)
- `evaluate_all.py`: evaluates every controller on every held-out test month
- `analysis.py`: annual tables, paired tests, economics, Monte Carlo, sensitivity, measurement loss, latency
- `forecast_quality.py`: annual saving of MPC with an added hourly or daily forecast error (Table of Section 5.6)
- `pilot_design_v6.py`, `pilot_v6_summary.py`: second design pilot on validation months (level action and
  persistence-forecast state; neither was adopted)
- `base_rule_delta.py`: slope of the reserve-floor rule per fold, chosen on training months (residual design of the
  third pilot)
- `pilot_design_v7.py`, `pilot_v7_summary.py`: third design pilot on validation months (minimum-output-aware command;
  the level action with month-to-date floor was adopted under a rule fixed before the runs)
- `make_tables.py`: LaTeX table bodies of the manuscript from the analysis outputs
- `figures.py`, `paper_style.py`: figures of the manuscript
- `data_summary.py`: descriptive statistics of the dataset

## Reproduce

```
python -m venv venv
venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python data_summary.py
venv\Scripts\python run_training.py --workers 18      # about 2 h on 20 CPU threads
venv\Scripts\python evaluate_all.py
venv\Scripts\python analysis.py
venv\Scripts\python forecast_quality.py
venv\Scripts\python make_tables.py
venv\Scripts\python figures.py
```

Results are written to `../revised_results/` and figures to `../figures/`.
