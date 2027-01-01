# RA-PPO for hydrogen peak shaving: code and data

Code and data of the article "Intelligent Peak Load Shaving in Community Microgrids Using
Reserve-Aware PPO and Hydrogen Energy Storage" (*Energy Storage*). This repository holds the hourly dataset, the complete
simulation, training and evaluation code, the result files behind every table and figure, and the trained RA-PPO
policies. The same material is provided as Supporting Information S1 of the article.

Authors: Md Momin Hossain, Md Rasel Sarkar, Usha Akter, Moslem Uddin and Md Meftahul Ferdaus.

## Contents

| Path | Content |
|---|---|
| `Dhalar_Char_Pabna_Bangladesh_AI_Peak_Shaving_Final.csv` | Hourly dataset for Dhalar Char, Pabna, Bangladesh, 1 January to 31 December 2024 (8,760 records; 29 February is absent) |
| `revised_code/` | Python code; `revised_code/README.md` describes every script |
| `revised_results/monthly_results.csv` | Monthly metrics of every controller, fold and seed on the held-out test months |
| `revised_results/selected_policies.csv` | Validation scores and the selected policy of each fold |
| `revised_results/analysis/` | Annual summaries, paired tests, break-even, Monte Carlo, sensitivity, measurement-loss and forecast-quality results |
| `revised_results/tables/` | Table bodies generated for the manuscript |
| `revised_results/timeseries/` | Hourly operation of the controllers in each test month |
| `revised_results/models/<method>/fold<k>_seed<s>/` | Learning curve (`curve.csv`) and run summary (`summary.json`) of every learned controller |
| `revised_results/models/ra_ppo/fold<k>_seed<s>/best_model.zip` | Trained RA-PPO policies (4 folds x 5 seeds, Stable-Baselines3 format) |
| `revised_results/models_pilot_*/`, `revised_results/pilot_*.csv` | Learning curves, run summaries and score tables of the design pilots on the validation months (Section 4.6) |

## Dataset columns

| Column | Unit | Description |
|---|---|---|
| `Time` | day/month/year hour:minute | Start of the hour (parse day-first) |
| `Season` | - | Season label of the source file (not used by the models) |
| `Solar_Irradiance_Wm2` | W/m2 | Global horizontal irradiance |
| `Wind_Speed_ms` | m/s | Wind speed (not used by the models) |
| `Ambient_Temperature_C` | deg C | Ambient temperature |
| `Load_W` | W | Hourly community load (aggregate demand of the community) |

The load is measured electricity consumption collected in the Dhalar Char area. The meteorological variables were
prepared from the NASA POWER service for the site (about 23.83 N, 89.68 E). Both sources were combined into one hourly
file. Section 3.1 of the article describes the dataset.

## Reproducing the results

Python 3.12 with the package versions of `revised_code/requirements.txt`. From the `revised_code` folder:

```
python -m venv venv
venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python data_summary.py         # Table 3
venv\Scripts\python run_training.py         # all learned controllers (about 2 h on 20 CPU threads)
venv\Scripts\python evaluate_all.py         # every controller on every held-out test month
venv\Scripts\python analysis.py             # Tables 9-14 and 16
venv\Scripts\python forecast_quality.py     # Table 15
venv\Scripts\python make_tables.py          # table bodies
venv\Scripts\python figures.py              # Figs. 1-8
```

On Linux or macOS, use `venv/bin/` instead of `venv\Scripts\`.

The repository includes the trained RA-PPO policies. The other learned controllers (ablations, PPO with direct action
and RA-SAC) are included as learning curves and summaries without their weights to keep the repository small.
`run_training.py` retrains them with the same seeds. `evaluate_all.py` evaluates only the runs whose weights are
present, so run `run_training.py` first to reproduce every row of the tables. The result files of the article are
included in `revised_results/` and can be inspected without running any code.

## License

The code is released under the MIT License (see `LICENSE`).
