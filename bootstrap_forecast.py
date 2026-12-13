"""
One-year Nifty 50 forecast using a block bootstrap of historical daily returns.

Run:  python bootstrap_forecast.py
"""
import matplotlib.pyplot as plt
import numpy as np

from core import SEED, TRADING_DAYS, block_bootstrap, load_close, log_returns, save_fig, to_paths

N_PATHS = 5_000
N_DAYS = TRADING_DAYS
BLOCK = 20          # ~1 trading month per block


def main():
    close = load_close()
    rets = log_returns(close).values
    S0 = float(close.iloc[-1])
    print(f"Data: {close.index[0].date()} to {close.index[-1].date()} ({len(rets):,} daily returns)")
    print(f"Worst single day in sample: {rets.min():.1%} (log return)")

    rng = np.random.default_rng(SEED)
    paths = to_paths(S0, block_bootstrap(rets, N_DAYS, N_PATHS, BLOCK, rng))

    final = paths[:, -1]
    low, med, high = np.percentile(final, [5, 50, 95])
    print(f"\nStarting level: {S0:,.0f}   ({N_PATHS:,} paths x {N_DAYS} days, {BLOCK}-day blocks)")
    print(f"5th percentile: {low:,.0f} | median: {med:,.0f} | 95th: {high:,.0f}")
    print(f"Chance of losing money over 1 year: {(final < S0).mean():.1%}")

    plt.figure(figsize=(9, 5))
    plt.plot(paths[:50].T, alpha=0.4, linewidth=0.8)
    plt.plot(np.median(paths, axis=0), color="black", linewidth=2, label="Median path")
    plt.axhline(S0, color="red", linestyle="--", label="Today's level")
    plt.title(f"Nifty 50: block-bootstrap simulation (50 of {N_PATHS:,} paths)")
    plt.xlabel("Trading days from today")
    plt.ylabel("Nifty 50 level")
    plt.legend()
    save_fig("bootstrap_forecast.png")
    plt.show()


if __name__ == "__main__":
    main()
