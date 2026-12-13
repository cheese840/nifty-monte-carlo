"""
One-year Nifty 50 forecast using GJR-GARCH(1,1,1) with Student-t shocks.
Unlike the bootstrap, volatility here changes from day to day inside each simulated path.

Run:  python garch_forecast.py
"""
import matplotlib.pyplot as plt
import numpy as np

from core import SEED, TRADING_DAYS, fit_garch, garch_returns, load_close, log_returns, save_fig, to_paths

N_PATHS = 1_000
N_DAYS = TRADING_DAYS


def main():
    close = load_close()
    rets = log_returns(close).values
    S0 = float(close.iloc[-1])
    print(f"Data: {close.index[0].date()} to {close.index[-1].date()} ({len(rets):,} daily returns)\n")

    res = fit_garch(rets)
    print(res.summary())

    paths = to_paths(S0, garch_returns(res, N_DAYS, N_PATHS, seed=SEED))

    final = paths[:, -1]
    low, med, high = np.percentile(final, [5, 50, 95])
    print(f"\nStarting level: {S0:,.0f}   ({N_PATHS:,} paths x {N_DAYS} days)")
    print(f"5th percentile: {low:,.0f} | median: {med:,.0f} | 95th: {high:,.0f}")
    print(f"Chance of losing money over 1 year: {(final < S0).mean():.1%}")

    plt.figure(figsize=(9, 5))
    plt.plot(paths[:100].T, alpha=0.3, linewidth=0.8)
    plt.plot(np.median(paths, axis=0), color="black", linewidth=2, label="Median path")
    plt.axhline(S0, color="red", linestyle="--", label="Today's level")
    plt.title(f"Nifty 50: GJR-GARCH(1,1,1) simulation (100 of {N_PATHS:,} paths)")
    plt.xlabel("Trading days from today")
    plt.ylabel("Nifty 50 level")
    plt.legend()
    save_fig("garch_forecast.png")
    plt.show()


if __name__ == "__main__":
    main()
