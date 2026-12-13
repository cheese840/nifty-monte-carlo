"""
What could happen to a lump-sum investment in the Nifty 50?

Part 1: base case (block bootstrap of history) with optional "returns cut" pessimism.
Part 2: a stress test: a depression-style crash injected on top of the bootstrapped returns.

Everything is NOMINAL (no inflation), pre-tax and pre-cost, on a price index (no dividends).

Run:  python invest_simulation.py
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np

from core import SEED, TRADING_DAYS, block_bootstrap, load_close, log_returns, save_fig

# ---------------------------- settings you can change ---------------------------- #
AMOUNT = 100_000      # rupees invested today
YEARS = 10            # how long you stay invested
THRESHOLD = 10_000    # the profit/loss size (rupees) you care about
BLOCK = 20

# Stress test. The crash is INJECTED on top of normal bootstrapped returns (which carry
# a positive historical drift), so the realised fall is smaller than the drawn drop.
CRASH_YEAR = 3        # year the crash starts; use None for a random start in every simulation
CRASH_MONTHS = 30     # how long the fall lasts
DROP_MIN, DROP_MAX = 0.50, 0.85   # each simulation draws an injected fall in this range (0.50 = -50%)
RECOVERY_YEARS = 8    # window over which an extra rebound is spread
RECOVERY_FRACTION = 0.0   # share of the lost value won back as an EXTRA rebound (0 = none)
# --------------------------------------------------------------------------------- #


def invest_simulation(rets, amount=AMOUNT, years=YEARS, n_paths=5_000, block=BLOCK,
                      annual_haircut=0.0, seed=SEED):
    """Final value of `amount` after `years`, one number per simulated life."""
    n_days = years * TRADING_DAYS
    rng = np.random.default_rng(seed)       # same seed -> same draws, so haircut runs are comparable
    adj = rets - annual_haircut / TRADING_DAYS          # optional pessimism: lowers every day's return
    sims = block_bootstrap(adj, n_days, n_paths, block, rng)
    return amount * np.exp(sims.sum(axis=1))


def report(final, amount=AMOUNT, threshold=THRESHOLD, years=YEARS):
    low, med, high = np.percentile(final, [5, 50, 95])
    print(f"\n=== Rs {amount:,} invested for {years} years ({len(final):,} simulations) ===")
    print(f"Chance of ANY loss:               {(final < amount).mean():.1%}")
    print(f"Chance of losing Rs {threshold:,}+:      {(final <= amount - threshold).mean():.1%}")
    print(f"Chance of ANY profit:             {(final > amount).mean():.1%}")
    print(f"Chance of profit of Rs {threshold:,}+:   {(final >= amount + threshold).mean():.1%}")
    print(f"Chance of doubling your money:    {(final >= 2 * amount).mean():.1%}")
    print(f"Final value -> 5th pct: Rs {low:,.0f} | median: Rs {med:,.0f} | 95th pct: Rs {high:,.0f}")

    plt.figure(figsize=(9, 5))
    plt.hist(final, bins=60, color="steelblue", alpha=0.8)
    plt.axvline(amount, color="red", linestyle="--", label="Amount invested")
    plt.axvline(amount - threshold, color="orange", linestyle="--", label=f"Loss of Rs {threshold:,}")
    plt.title(f"Value of Rs {amount:,} after {years} years ({len(final):,} simulations)")
    plt.xlabel("Final value (Rs)")
    plt.ylabel("Number of simulations")
    plt.legend()
    save_fig("invest_base_case.png")


def depression_scenario(rets, amount=AMOUNT, years=YEARS, n_paths=3_000, block=BLOCK,
                        crash_year=CRASH_YEAR, crash_months=CRASH_MONTHS,
                        drop_min=DROP_MIN, drop_max=DROP_MAX,
                        recovery_years=RECOVERY_YEARS, recovery_fraction=RECOVERY_FRACTION,
                        annual_haircut=0.0, seed=SEED):
    """Returns (values, crash_start_day, crash_days); values has shape (n_paths, n_days + 1)."""
    n_days = years * TRADING_DAYS
    crash_days = int(round(crash_months * 21))
    rec_days = int(round(recovery_years * TRADING_DAYS))

    if not 0 <= drop_min <= drop_max < 1:
        raise ValueError("Need 0 <= DROP_MIN <= DROP_MAX < 1 (0.5 means a 50% fall).")
    if crash_days < 1 or crash_days > n_days:
        raise ValueError("The crash must last at least 1 day and fit inside the investment horizon.")
    if recovery_fraction > 0 and rec_days < 1:
        raise ValueError("RECOVERY_FRACTION > 0 needs RECOVERY_YEARS > 0.")

    rng = np.random.default_rng(seed)

    # 1. Normal history-based daily log returns (same bootstrap as the base case)
    sims = block_bootstrap(rets - annual_haircut / TRADING_DAYS, n_days, n_paths, block, rng)

    # 2. When does the crash start, and how big is it?
    if crash_year is None:
        start = rng.integers(0, n_days - crash_days + 1, size=n_paths)
    else:
        start = np.full(n_paths, int(round(crash_year * TRADING_DAYS)))
        if start[0] + crash_days > n_days:
            raise ValueError(f"Crash starting in year {crash_year} and lasting {crash_months} months "
                             f"does not fit inside a {years}-year horizon.")
    if recovery_fraction > 0 and (start + crash_days + rec_days).max() > n_days:
        warnings.warn("The recovery window runs past the end of the horizon, so less than "
                      "RECOVERY_FRACTION of the lost value is actually won back.")
    drop = rng.uniform(drop_min, drop_max, n_paths)
    crash_log = np.log1p(-drop)                       # the same fall as a log return (negative)

    days = np.arange(n_days)[None, :]
    s = start[:, None]
    in_crash = (days >= s) & (days < s + crash_days)
    in_recovery = (days >= s + crash_days) & (days < s + crash_days + rec_days)

    # 3. Spread the fall over the crash window, and any extra rebound over the recovery window
    sims = sims + in_crash * (crash_log / crash_days)[:, None]
    if recovery_fraction > 0:
        sims = sims + in_recovery * (-crash_log * recovery_fraction / rec_days)[:, None]

    values = amount * np.exp(np.hstack([np.zeros((n_paths, 1)), np.cumsum(sims, axis=1)]))
    return values, start, crash_days


def depression_report(values, start, crash_days, amount=AMOUNT, years=YEARS,
                      crash_year=CRASH_YEAR, crash_months=CRASH_MONTHS):
    n_paths, n_cols = values.shape
    cols = np.arange(n_cols)[None, :]
    pre = values[np.arange(n_paths), start]                      # value just before the crash begins
    after_fall = cols >= (start + crash_days)[:, None]           # only look once the fall has ended
    regained = (values >= pre[:, None]) & after_fall
    ever = regained.any(axis=1)
    yrs_to_recover = (regained.argmax(axis=1) - start) / TRADING_DAYS
    trough = np.where(cols >= start[:, None], values, np.inf).min(axis=1)
    final = values[:, -1]
    low, med, high = np.percentile(final, [5, 50, 95])

    print(f"\n=== Depression scenario: Rs {amount:,} for {years} years ({n_paths:,} simulations) ===")
    print(f"Median fall from pre-crash level to the bottom: {np.median(1 - trough / pre):.0%}")
    print(f"Regained the pre-crash level by year {years}: {ever.mean():.0%} of simulations")
    if ever.any():
        print(f"Median years from crash start to recovery (those that recovered): "
              f"{np.median(yrs_to_recover[ever]):.1f}")
    print(f"Final value -> 5th pct: Rs {low:,.0f} | median: Rs {med:,.0f} | 95th pct: Rs {high:,.0f}")
    print(f"Chance of ending below the Rs {amount:,} you invested: {(final < amount).mean():.1%}")

    x = np.arange(n_cols) / TRADING_DAYS
    band_lo, band_hi = np.percentile(values, [5, 95], axis=0)
    plt.figure(figsize=(9, 5))
    plt.plot(x, values[:100].T, color="steelblue", alpha=0.2, linewidth=0.7)
    plt.fill_between(x, band_lo, band_hi, color="steelblue", alpha=0.15, label="5th-95th percentile range")
    plt.plot(x, np.median(values, axis=0), color="black", linewidth=2, label="Median path")
    plt.axhline(amount, color="red", linestyle="--", label="Amount invested")
    if crash_year is not None:
        plt.axvspan(crash_year, crash_year + crash_months / 12, color="orange", alpha=0.3, label="Crash window")
    when = f"year {crash_year}" if crash_year is not None else "random year"
    plt.title(f"Rs {amount:,} with a depression-style crash ({when})")
    plt.xlabel("Years from today")
    plt.ylabel("Portfolio value (Rs, log scale)")
    plt.yscale("log")
    plt.legend()
    save_fig("invest_depression_scenario.png")


def main():
    close = load_close()
    rets = log_returns(close).values
    print(f"Data: {close.index[0].date()} to {close.index[-1].date()} ({len(rets):,} daily returns)")

    # Part 1: base case
    report(invest_simulation(rets))
    print("\nSensitivity: what if the future is worse than the past?")
    for cut in (0.0, 0.03, 0.06):
        f = invest_simulation(rets, annual_haircut=cut)
        print(f"Returns cut by {cut:.0%}/yr -> chance of losing Rs {THRESHOLD:,}+: "
              f"{(f <= AMOUNT - THRESHOLD).mean():.1%} | chance of any profit: {(f > AMOUNT).mean():.1%}")

    # Part 2: stress test
    values, start, crash_days = depression_scenario(rets)
    depression_report(values, start, crash_days)
    plt.show()


if __name__ == "__main__":
    main()
