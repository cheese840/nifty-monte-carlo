"""
core.py - shared data loading and simulation helpers for the Nifty 50 Monte Carlo project.

Every script in this repo imports from here, so the data cleaning and the
simulators exist in exactly one place.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

TICKER = "^NSEI"
DATA_START = "2007-09-17"      # Yahoo's ^NSEI daily history starts here
TRADING_DAYS = 252             # trading days in one year
SEED = 42

ROOT = Path(__file__).resolve().parent
CACHE_FILE = ROOT / "data" / "nifty_close.csv"
OUTPUT_DIR = ROOT / "outputs"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def _clean(close: pd.Series) -> pd.Series:
    """Numeric, positive, tz-naive, sorted, no duplicate dates."""
    close = pd.to_numeric(close, errors="coerce").dropna()
    close = close[close > 0]
    close.index = pd.DatetimeIndex(close.index).tz_localize(None)
    close = close[~close.index.duplicated()].sort_index()
    close.name = "Close"
    return close


def _download() -> pd.Series:
    import yfinance as yf

    raw = yf.download(TICKER, start=DATA_START, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(
            "Yahoo Finance returned no data for ^NSEI (network problem or rate limit). "
            "Wait a few minutes and try again."
        )
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):      # newer yfinance returns one column per ticker
        close = close.iloc[:, 0]
    return _clean(close)


def _read_cache() -> pd.Series:
    cached = pd.read_csv(CACHE_FILE, index_col=0, parse_dates=True)["Close"]
    return _clean(cached)


def load_close(max_age_days: float = 1.0, refresh: bool = False) -> pd.Series:
    """
    Nifty 50 daily closing level (a price index: dividends are NOT included).

    Downloads from Yahoo Finance, caches to data/nifty_close.csv, and re-uses the cache
    for `max_age_days`. If a download fails but a cache exists, the cache is used.
    """
    cache_is_fresh = (
        CACHE_FILE.exists()
        and (time.time() - CACHE_FILE.stat().st_mtime) < max_age_days * 86_400
    )
    if cache_is_fresh and not refresh:
        return _read_cache()
    try:
        close = _download()
    except Exception as err:
        if CACHE_FILE.exists():
            warnings.warn(f"Download failed ({err}). Using cached data instead.")
            return _read_cache()
        raise
    CACHE_FILE.parent.mkdir(exist_ok=True)
    close.to_csv(CACHE_FILE, header=True)
    return close


def log_returns(close: pd.Series) -> pd.Series:
    """Daily log returns: ln(P_t / P_{t-1})."""
    return np.log(close / close.shift(1)).dropna()


# --------------------------------------------------------------------------- #
# Simulators. Each returns an array of daily LOG returns, shape (n_paths, n_days).
# --------------------------------------------------------------------------- #
def block_bootstrap(rets, n_days, n_paths, block=20, rng=None) -> np.ndarray:
    """
    Resample history in consecutive blocks of `block` days. Keeping days together
    preserves volatility clustering and fat tails, which plain day-by-day resampling destroys.
    """
    rets = np.asarray(rets, dtype=float)
    if len(rets) <= block:
        raise ValueError(f"Need more than {block} returns to bootstrap, got {len(rets)}.")
    rng = np.random.default_rng(SEED) if rng is None else rng
    n_blocks = -(-n_days // block)                                    # ceil division
    # high is exclusive, so +1 lets the very last block (and the last day of data) be sampled
    starts = rng.integers(0, len(rets) - block + 1, size=(n_paths, n_blocks))
    idx = starts[:, :, None] + np.arange(block)                       # (paths, blocks, block)
    return rets[idx].reshape(n_paths, -1)[:, :n_days]


def gbm_returns(rets, n_days, n_paths, rng=None) -> np.ndarray:
    """Geometric Brownian motion in log form: i.i.d. normal returns with the historical mean and std."""
    rets = np.asarray(rets, dtype=float)
    rng = np.random.default_rng(SEED) if rng is None else rng
    return rng.normal(rets.mean(), rets.std(ddof=1), size=(n_paths, n_days))


def fit_garch(rets):
    """
    Fit GJR-GARCH(1,1,1) with Student-t shocks (GJR = GARCH plus a leverage term, o=1,
    so that falls raise volatility more than rises). `arch` expects returns in percent.
    """
    from arch import arch_model

    model = arch_model(np.asarray(rets, dtype=float) * 100,
                       mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t")
    res = model.fit(disp="off")
    if res.convergence_flag != 0:
        warnings.warn("GARCH optimiser did not converge cleanly - treat its output with caution.")
    return res


def garch_returns(res, n_days, n_paths, seed=SEED) -> np.ndarray:
    """
    Simulate daily log returns forward from the end of the sample; volatility evolves day to day.

    NOTE: in `arch`, `random_state` is only used by the 'bootstrap' forecast method. For
    method='simulation' the shocks come from the `rng` callable, so we supply our own seeded
    one (standardised Student-t, unit variance). Without this the results change every run.
    """
    nu = float(res.params["nu"])
    rs = np.random.RandomState(seed)

    def seeded_t_shocks(size):
        return rs.standard_t(nu, size) * np.sqrt((nu - 2) / nu)

    fc = res.forecast(horizon=n_days, method="simulation", simulations=n_paths,
                      reindex=False, rng=seeded_t_shocks)
    sims = fc.simulations.values[-1] / 100                            # percent -> log return
    assert sims.shape == (n_paths, n_days), sims.shape
    return sims


def simulate_returns(model, rets, n_days, n_paths, block=20, seed=SEED) -> np.ndarray:
    """One entry point for all three models: 'bootstrap', 'gbm' or 'garch'."""
    if model == "bootstrap":
        return block_bootstrap(rets, n_days, n_paths, block, np.random.default_rng(seed))
    if model == "gbm":
        return gbm_returns(rets, n_days, n_paths, np.random.default_rng(seed))
    if model == "garch":
        return garch_returns(fit_garch(rets), n_days, n_paths, seed)
    raise ValueError(f"Unknown model '{model}'. Use 'bootstrap', 'gbm' or 'garch'.")


def to_paths(S0: float, log_rets: np.ndarray) -> np.ndarray:
    """Turn daily log returns into price/level paths, shape (n_paths, n_days + 1); column 0 is S0."""
    cum = np.cumsum(log_rets, axis=1)
    return S0 * np.exp(np.concatenate([np.zeros((log_rets.shape[0], 1)), cum], axis=1))


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def save_fig(name: str) -> Path:
    """Save the current matplotlib figure to outputs/<name>."""
    import matplotlib.pyplot as plt

    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / name
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved chart -> {path.relative_to(ROOT)}")
    return path
