"""
Walk-forward validation: pretend it is 1 Jan of some year, simulate the next 252 trading days
using ONLY earlier data, then compare against what actually happened.

If a model is well calibrated, the actual outcome should land inside the simulated
5th-95th percentile range about 90% of the time, and its rank among the simulations
should be spread evenly between 0 and 100.

Run:  python walk_forward_test.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core import (OUTPUT_DIR, SEED, TRADING_DAYS, load_close, log_returns,
                  save_fig, simulate_returns, to_paths)

MODELS = ("bootstrap", "gbm", "garch")
DEMO_CUTOFF = "2015-01-01"
FIRST_YEAR = 2011          # earlier cutoffs have too little history to fit anything
MIN_HISTORY = 500          # trading days of past data required before a cutoff
N_PATHS = 1_000
BLOCK = 20


def walk_forward(close, cutoff, model="bootstrap", n_paths=N_PATHS, n_days=TRADING_DAYS,
                 block=BLOCK, seed=SEED, keep_paths=False):
    """Run one test. Returns a dict of results, or None if there is not enough data."""
    cutoff = pd.Timestamp(cutoff)
    past = close[close.index < cutoff]                         # the model only sees this
    future = close[close.index >= cutoff].iloc[:n_days]        # what actually happened
    if len(future) < n_days:
        return None
    rets = log_returns(past).values
    if len(rets) < MIN_HISTORY:
        return None

    S0 = float(past.iloc[-1])                                  # last close before the cutoff
    paths = to_paths(S0, simulate_returns(model, rets, n_days, n_paths, block, seed))
    actual = np.concatenate([[S0], future.values])

    final = paths[:, -1]
    low, med, high = np.percentile(final, [5, 50, 95])
    result = {
        "year": cutoff.year, "model": model, "start_level": S0,
        "history_start": past.index[0].date(), "history_end": past.index[-1].date(),
        "n_history_days": len(rets),
        "p5": low, "median": med, "p95": high, "actual": actual[-1],
        "rank": (final < actual[-1]).mean() * 100,
        "inside": bool(low <= actual[-1] <= high),
    }
    if keep_paths:
        result["paths"], result["actual_path"] = paths, actual
    return result


def print_result(r):
    print(f"--- {r['model']} | test as of {r['year']}-01-01 ---")
    print(f"History used: {r['history_start']} to {r['history_end']} ({r['n_history_days']:,} trading days)")
    print(f"Starting level: {r['start_level']:,.0f}")
    print(f"Simulated final level -> 5th: {r['p5']:,.0f} | median: {r['median']:,.0f} | 95th: {r['p95']:,.0f}")
    print(f"Actual final level: {r['actual']:,.0f} (higher than {r['rank']:.0f}% of simulations)")
    print(f"Inside the 5th-95th range: {r['inside']}")


def plot_result(r, n_show=100):
    paths, actual = r["paths"], r["actual_path"]
    n_days = paths.shape[1] - 1
    band_lo, band_hi = np.percentile(paths, [5, 95], axis=0)
    plt.figure(figsize=(9, 5))
    plt.plot(paths[:n_show].T, color="steelblue", alpha=0.3, linewidth=0.5)
    plt.fill_between(range(n_days + 1), band_lo, band_hi, color="steelblue", alpha=0.15,
                     label="5th-95th percentile range")
    plt.plot(np.median(paths, axis=0), color="black", linewidth=2, label="Median simulated path")
    plt.plot(actual, color="red", linewidth=3, label="What actually happened")
    plt.title(f"Nifty 50 ({r['model']}): simulated from {r['year']}-01-01 using only earlier data")
    plt.xlabel("Trading days after cutoff")
    plt.ylabel("Nifty 50 level")
    plt.legend()
    save_fig(f"walk_forward_{r['model']}_{r['year']}.png")


def main():
    close = load_close()
    print(f"Data: {close.index[0].date()} to {close.index[-1].date()}\n")

    # 1. One detailed example, with a chart
    demo = walk_forward(close, DEMO_CUTOFF, "bootstrap", keep_paths=True)
    if demo is None:
        raise SystemExit(f"Not enough data around {DEMO_CUTOFF} for the demo test.")
    print_result(demo)
    plot_result(demo)

    # 2. Every year x every model
    print("\nRunning all years and models (the GARCH fits take a little while)...")
    rows = []
    for year in range(FIRST_YEAR, close.index[-1].year + 1):
        for model in MODELS:
            r = walk_forward(close, f"{year}-01-01", model)
            if r is not None:
                rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No complete test windows available.")

    summary = (df.groupby("model")
                 .agg(tests=("inside", "size"), inside_90pct_range=("inside", "sum"),
                      mean_rank=("rank", "mean"))
                 .reindex(list(MODELS)))
    summary["coverage"] = (summary["inside_90pct_range"] / summary["tests"]).map("{:.0%}".format)
    print("\nRank of the actual outcome among simulations, by year (50 = dead centre):")
    print(df.pivot(index="year", columns="model", values="rank")[list(MODELS)].round(0).to_string())
    print("\nCoverage summary (a calibrated model sits near 90% coverage and a mean rank near 50):")
    print(summary.to_string())

    OUTPUT_DIR.mkdir(exist_ok=True)
    out = OUTPUT_DIR / "walk_forward_results.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved results -> {out.name}")
    plt.show()


if __name__ == "__main__":
    main()
