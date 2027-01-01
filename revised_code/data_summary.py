"""Descriptive statistics of the dataset (Table: data summary)."""
import json

import numpy as np

from hess_core import NOMINAL, RESULTS_DIR, load_dataset, pv_power

df = load_dataset()
p = NOMINAL
load = df["load_kw"]
win = (df["hour"] >= p.peak_start) & (df["hour"] < p.peak_end)
daily_ghi = df.groupby("date")["ghi"].sum() / 1000.0
pv = pv_power(p, df["ghi"])
h2 = np.minimum(pv, p.p_el_max) * p.eta_el
out = {
    "records": int(len(df)),
    "start": str(df["timestamp"].min()), "end": str(df["timestamp"].max()),
    "missing_values": int(df.isna().sum().sum()),
    "duplicated_timestamps": int(df["timestamp"].duplicated().sum()),
    "load_min_kw": float(load.min()), "load_mean_kw": float(load.mean()), "load_max_kw": float(load.max()),
    "load_p95_kw": float(load.quantile(0.95)),
    "annual_energy_mwh": float(load.sum() / 1000.0),
    "load_factor": float(load.mean() / load.max()),
    "max_time": str(df.loc[load.idxmax(), "timestamp"]),
    "evenings_above_th": int(df[win & (load > p.p_th)]["date"].nunique()),
    "window_hours_above_th": int((win & (load > p.p_th)).sum()),
    "offwindow_hours_above_th": int((~win & (load > p.p_th)).sum()),
    "monthly_max_kw": {int(m): float(v) for m, v in df.groupby("month")["load_kw"].max().items()},
    "ghi_mean_daily_kwh_m2": float(daily_ghi.mean()),
    "pv_yield_kwh_per_kwp": float(pv.sum() / p.pv_kwp),
    "h2_potential_kwh_year": float(h2.sum()),
    "temp_min_c": float(df["temp_c"].min()), "temp_mean_c": float(df["temp_c"].mean()),
    "temp_max_c": float(df["temp_c"].max()),
    "wind_mean_ms": float(df["wind_ms"].mean()),
    "corr_load_temp": float(np.corrcoef(load, df["temp_c"])[0, 1]),
}
(RESULTS_DIR / "analysis").mkdir(parents=True, exist_ok=True)
json.dump(out, open(RESULTS_DIR / "analysis" / "data_summary.json", "w"), indent=2)
print(json.dumps(out, indent=2))
