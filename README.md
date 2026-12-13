# Nifty 50 Monte Carlo

Monte Carlo simulations of the Nifty 50 index in Python, forecasting one year ahead, testing whether those forecasts were actually any good, and stress-testing a lump-sum investment.

Three models are implemented and compared:

 Model  

 **Block bootstrap**  Resample real history in 20-day blocks. Keeps fat tails and volatility clustering without assuming a distribution. 
 **GJR-GARCH(1,1,1), Student-t**  Volatility changes day to day, rises more after falls (leverage effect), shocks have fat tails. 
 **GBM** (baseline)  i.i.d. normal returns with historical mean and volatility. The "textbook" model the other two should beat.

## What's in the repo

| File | What it does |
|---|---|
| `core.py` | Data download + caching, and all three simulators. Everything else imports from here. |
| `bootstrap_forecast.py` | 1-year forecast with the block bootstrap (5,000 paths). |
| `garch_forecast.py` | 1-year forecast with GJR-GARCH-t (1,000 paths), prints the fitted parameters. |
| `walk_forward_test.py` | Pretends it is 1 Jan of each year from 2011, simulates the next 252 trading days using only earlier data, and checks the result against reality for all three models. |
| `invest_simulation.py` | Rs 100,000 lump sum: chance of loss/profit over 10 years, a "returns are worse than history" sensitivity check, and a depression-style stress test. |

## Run it

```bash
pip install -r requirements.txt
python bootstrap_forecast.py
python garch_forecast.py
python walk_forward_test.py
python invest_simulation.py
```

Data comes from Yahoo Finance (`^NSEI`, history starts Sept 2007) and is cached in `data/`. Charts and a results CSV are saved to `outputs/`. All random seeds are fixed, so runs are reproducible on the same data (results will shift slightly as new trading days are added).

## How to read the walk-forward test

If a model is well calibrated, the real outcome should fall inside its simulated 5th-95th percentile range about **90%** of the time, and its rank among the simulations should be spread evenly (average near 50). A model that is systematically too confident, too gloomy, or too optimistic shows up immediately.

## Results

Walk-forward test: 15 yearly windows (2011-2025), 1,000 paths each, real Nifty 50 data from 2007.

| Model | Windows inside 5th-95th range | Mean rank of actual outcome | Rank spread (std; ~29 = ideal) |
|---|---|---|---|
| Block bootstrap | 15/15 | 55.6 | 19.2 |
| GBM (baseline) | 15/15 | 54.5 | 19.9 |
| GJR-GARCH-t | 15/15 | 48.0 | 27.2 |

![Walk-forward test from 2015](outputs/walk_forward_bootstrap_2015.png)

**What this shows**
- Every model captured all 15 outcomes in its 90% range. A calibrated model would capture about 13.5, so the ranges are probably too wide rather than too narrow (though 15/15 happens by chance about 1 in 5 times, so 15 windows cannot settle it).
- Bootstrap and GBM ranges were roughly twice as wide as needed: real outcomes clustered near the middle of the simulated distribution. GARCH, which adapts its volatility to recent conditions, was much closer to calibrated.
- The models do not predict direction. Central forecasts were often far off (2011: simulated median +5%, actual -21%; 2012: -2% vs +31%) because expected return cannot be estimated reliably from a few years of data. The test validates the spread of outcomes, not point forecasts.
- Block bootstrap and plain GBM performed almost identically at a one-year horizon.

## Limitations (read before trusting any number)

- **Short sample.** About 19 years of data, containing one crash (2008), one pandemic crash (2020) and a long bull run. Bootstrapping resamples *that* history, so the drift of the past is baked into the future. The "returns cut by X%/yr" check in `invest_simulation.py` exists for this reason.
- **Price index, not total return.** `^NSEI` excludes dividends, so long-run results understate true returns slightly.
- **Nominal, pre-tax, pre-cost.** No inflation, STT, brokerage or capital gains tax.
- **Blocks break long memory.** A 20-day block bootstrap keeps short-term clustering but cannot reproduce multi-year bull/bear regimes.
- **15 yearly tests prove very little.** Coverage like 12/15 vs 14/15 is well within luck. The walk-forward test is a sanity check, not a certificate.
- **The depression scenario is a stress test, not a forecast.** The crash is injected on top of normal bootstrapped returns (which drift upward), so the realised fall is smaller than the drawn drop. The script reports the realised fall.
- **Yahoo data is imperfect.** Occasional missing days or bad prints are possible.

Nothing here is investment advice.
