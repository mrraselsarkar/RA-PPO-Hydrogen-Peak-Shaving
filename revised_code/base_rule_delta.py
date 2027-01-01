"""Slope delta of the reserve-floor rule (base rule of RA-PPO, revision v7), chosen per fold on the eight
TRAINING months of the fold.  No validation or test month enters the choice.  The result is stored in
hess_core.RLEVEL_DELTA.

Usage: python base_rule_delta.py
"""
import json

from hess_core import FOLDS, NOMINAL, RESULTS_DIR, ReserveFloorRule, load_dataset, month_block, month_metrics, simulate, train_months

GRID = list(range(0, 21))


def main():
    df = load_dataset()
    sav = {d: {m: month_metrics(simulate(NOMINAL, month_block(df, m), ReserveFloorRule(d), full_df=df))["net_saving_usd"]
               for m in range(1, 13)} for d in GRID}
    out = {}
    for f in FOLDS:
        tr = train_months(f)
        best = max(GRID, key=lambda d: sum(sav[d][m] for m in tr))
        out[f] = float(best)
        print(f"fold {f}: delta {best} kW (training-month saving {sum(sav[best][m] for m in tr):.1f} USD)")
    json.dump(out, open(RESULTS_DIR / "rlevel_delta_by_fold.json", "w"), indent=2)


if __name__ == "__main__":
    main()
