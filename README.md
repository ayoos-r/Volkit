# volkit

Option pricing, implied-volatility surfaces (SVI with no-arbitrage checks), volatility forecasting and honest backtesting, for **SPY** and **NIFTY**. It turns the notebooks of this project into an installable, tested Python package with a command-line interface.

> **Status: alpha, now run on live SPY data. Read this before trusting anything.**
> * The code is tested on **synthetic data with a known truth** (82 tests). The Yahoo (SPY) adapter and the research pipeline have now also been **run by hand on live data** (results below). The NSE (NIFTY) adapter has **not** been run live yet, and live runs are not part of the automated tests.
> * "Production-oriented" means: structured, configurable, defensive, logged and tested. It does **not** mean battle-tested, monitored or deployed. See "What this is not".
> * This is a learning project: the results below are an honest exercise in measuring, not a discovery of a trading edge.
> * Not investment advice. Backtests exclude costs, margin, spreads and hedging.

---

## Quick start

```bash
pip install -e ".[dev,yahoo,nse,plots,app]"  # extras are optional: yahoo, nse, plots, app, dev
pytest                                        # 82 tests, about 1.5 minutes
volkit demo --out volkit_out/demo --plots     # offline end-to-end run on SYNTHETIC data, about 15 seconds
volkit app                                    # Streamlit front end (needs the `app` extra); the demo data need no internet
```

Real data (you must supply the risk-free rate; there is deliberately no default):

```bash
# one option-chain snapshot -> cleaned quotes -> SVI surface -> checks -> report (run during market hours)
volkit snapshot --market SPY   --rate 0.04  --plots
volkit snapshot --market NIFTY --rate 0.065 --plots          # NSE adapter; fallback: --source csv --csv PATH

# add a one-snapshot comparison of the 30-day at-the-money vol with model forecasts
volkit snapshot --market SPY --rate 0.04 --history yahoo

# multi-year research on index history: forecast race, haircut grid, break-even, leak test
volkit research --market SPY   --history yahoo
volkit research --market NIFTY --history yahoo
```

Python API:

```python
from volkit.config import get_market
from volkit.data.providers import SyntheticChainProvider        # or YahooChainProvider / NseChainProvider / CsvChainProvider
from volkit.surface import build_surface

spec = get_market("SPY", rate=0.04)
snap = SyntheticChainProvider().fetch()
surf, quotes = build_surface(snap, spec)
print(surf.atm_vol(30 / 365), surf.iv(snap.spot * 0.95, 0.25))   # implied vol at any strike and expiry
print(surf.checks["butterfly"], surf.checks["calendar"])         # no-arbitrage verdicts
```

---

## Results so far (live SPY, history from 2009)

Screenshots are from the Streamlit app (`volkit app`) on Yahoo Finance data: 3,978 evaluation days, calendar of 252 trading days a year and 21 per month.

**1. Forecast race: who predicts next month's volatility best?** Loss is QLIKE (lower is better). A rival only counts as different from GJR-GARCH if its bootstrap range excludes zero **and** the corrected Diebold-Mariano p-value is below 0.05.

| Forecaster | Mean QLIKE | Verdict vs GJR-GARCH (0.3907) |
|---|---|---|
| implied vol (debiased) | 0.3794 | not distinguishable |
| implied vol (raw) | 0.3799 | not distinguishable |
| HAR-RV + IV | 0.3900 | not distinguishable |
| HAR-RV | 0.4009 | not distinguishable |
| EWMA 0.94 | 0.5290 | GJR better (p = 0.011) |
| long-run constant | 0.6193 | GJR better (p = 0.005) |

Reading: the sophisticated forecasters are statistically tied; only the two crude baselines are clearly worse. Adding implied vol to HAR-RV did not help detectably (loss difference +0.0109, 90% range -0.0308 to +0.0492, p = 0.663). The average implied-over-realised premium was +3.58 volatility points.

![Forecast race](docs/img/forecast_race.webp)

**2. Kupiec coverage at the 5% tail** (does each forecast, used as a one-day VaR limit, get breached about 5% of the time?):

| Forecaster | Breach rate | p-value | Verdict |
|---|---|---|---|
| GJR-GARCH | 3.97% | 0.002 | too few breaches |
| HAR-RV | 4.17% | 0.014 | too few breaches |
| HAR-RV + IV | 4.73% | 0.424 | pass |
| EWMA 0.94 | 5.73% | 0.038 | too many breaches |
| long-run constant | 3.54% | < 0.001 | too few breaches |
| implied vol (raw) | 2.89% | < 0.001 | too few breaches |
| implied vol (debiased) | 4.73% | 0.424 | pass |

Reading: most limits are too cautious (too few breaches). Raw implied vol is the most cautious, as expected because it contains a risk premium; removing the premium fixes it. EWMA is the only one that is too aggressive. A caveat that matters: the forecasts are month-average volatilities used as a one-day scale, so treat this as a calibration check, not a production VaR model.

![Kupiec coverage](docs/img/kupiec_coverage.webp)

**3. Selling a monthly at-the-money straddle.** Average premium 4.18% of spot against an average payout of 3.48%; the **break-even haircut is 0.832** (selling stays profitable until the implied vol used for pricing is cut to about 83% of its level). At no haircut:

| Strategy | Trades | Avg P&L (% of spot / month) | Sharpe (90% range) |
|---|---|---|---|
| always sell | 190 | 0.70 | 1.06 (0.56 to 1.68) |
| timed by GJR signal | 54 | 0.18 | 0.45 (0.07 to 0.89) |
| timed by HAR signal | 50 | 0.21 | 0.54 (0.14 to 0.98) |

Reading: selling volatility has paid on average (the premium above), but the Sharpe ranges are wide, the "honest timing" signals did not beat always selling, and **costs, margin, spreads, hedging and tail blow-ups are not modelled**, so this says nothing about a tradeable strategy.

![Straddle selling](docs/img/straddle_selling.webp)

**4. Option surface on a live SPY chain.** SVI fit per expiry on cleaned out-of-the-money quotes, with butterfly and calendar no-arbitrage checks.

![Option surface](docs/img/option_surface_3d.webp)

What the checks found (see `docs/img/surface_checks.webp`):
* Butterfly check: PASS on the expiries shown.
* **Calendar arbitrage: several FAILs between adjacent short-dated expiries** (smallest gaps between about -0.0004 and -0.0024 of total variance). Each expiry is fitted independently, so this is expected and is the main motivation for SSVI (roadmap).
* **Short expiries are unstable:** some fitted vols reach 75.9% against a typical 24.8%, usually a short expiry with few quotes whose smile extrapolates badly. The app flags this; it is a known weakness, not a result.
* SPY options are American-style but priced as European (Black-76); the app prints this warning.

![Surface checks](docs/img/surface_checks.webp)

---

## How the notebooks map to the package

| Notebook | Became | Command |
|---|---|---|
| 01 Black-Scholes | `volkit.pricing.black` (Black-Scholes, Black-76) | |
| 02 Greeks, Newton vs bisection | `pricing.black.bs_greeks` (calls and puts); `pricing.implied_vol` (vectorised safeguarded Newton/bisection solver) | |
| 03 GARCH forecasting | `vol.forecast` (GJR-GARCH, EWMA, constant) | `research` |
| 04 Implied vol and the smile | `surface.cleaning` (reason-coded quote filters), `surface.forward` (forward from put-call parity), `data.schema` | `snapshot` |
| 05 SVI and no-arbitrage | `surface.svi` (random-restart fit, Gatheral g(k), optional butterfly penalty), `surface.arbitrage` | `snapshot` |
| 06 End-to-end pipeline | `surface.surface` (`build_surface`, `VolSurface`), `pipeline.snapshot` | `snapshot` |
| 07 Premium and honest backtest | `backtest.straddle` (legs, haircut, exact break-even, **truncation leak test**) | `research` |
| 08 Validation | `vol.scoring` (QLIKE, Diebold-Mariano with overlap correction, block bootstrap) | `research` |
| 09 to 11 Real data, HAR-RV, range inputs | `data.history`, `vol.forecast.har_forecast`, `vol.range_estimators`, `pipeline.research` | `research` |
| *(new, not in the notebooks)* VaR coverage | `vol.scoring.kupiec_pof`, `vol.scoring.var_backtest` | `research` |
| *(new)* Front end | `app.py` (Streamlit) | `volkit app` |

**Not ported** (they stay in the notebooks): the delta-hedging experiment and P&L attribution, the Newton-vs-bisection teaching plots, and the skewed-t / kappa investigation (a research result, not a production feature).

The forecasting, scoring and backtest modules were **verified to reproduce the research code exactly**: 50 individual comparisons (25 per calendar, for 252/21 and 247/20), every one bit-for-bit identical, run before the global calendar state was replaced by an explicit `Calendar` object. Frozen reference values from that comparison are in `tests/test_vol_backtest.py`.

---

## Layout

```
src/volkit/
  config.py            market presets (SPY, NIFTY), cleaning/SVI settings, TOML overrides; no hidden rate default
  calendar.py          trading days per year and horizon, inferred from the data
  exceptions.py        DataError, ProviderError, InsufficientDataError, ConfigError
  pricing/             Black-Scholes / Black-76, Greeks, vectorised implied-vol solver
  data/
    schema.py          the standard option-chain schema, validation, time to expiry at the exchange close
    providers/         yahoo_options.py (SPY), nse_options.py (NIFTY), csv_chain.py, synthetic.py, _retry.py
    store.py           atomic snapshot store (CSV + sidecar JSON)
    history.py         index + implied-vol-index history, data checks, calendar inference
    synthetic_history.py   known-truth histories for tests and the demo
  surface/             cleaning, forward, svi, arbitrage, surface (VolSurface, build_surface)
  vol/                 forecast, scoring (QLIKE, Diebold-Mariano, Kupiec), range_estimators
  backtest/            straddle
  pipeline/            snapshot, research, plots
  cli.py               volkit demo | snapshot | research | app
  app.py               Streamlit front end (forecast race, Kupiec coverage, straddle selling, option surface)
tests/                 82 tests (pricing, surface, vol/backtest, providers/store/history, CLI/pipelines)
examples/config.toml   annotated configuration example
```

---

## Design decisions worth knowing

* **No global mutable state.** The research notebooks used a module-level calendar setting; here an explicit `Calendar` is passed around, so two markets cannot contaminate each other.
* **No silent defaults for market data.** The risk-free rate must be supplied; a missing rate is an error with a message, not a quiet 4%.
* **Nothing is dropped silently.** Every rejected quote carries a reason code (`no_bid`, `spread_too_wide`, `mid_too_small`, `expiry_too_near`, `outside_moneyness_band`, ...), written to the quotes CSV and summarised in the report. A forward that cannot be estimated from put-call parity is omitted unless you explicitly allow a cost-of-carry fallback, and fallbacks are flagged.
* **Cleaning thresholds are scale-free** (a fraction of spot), so the same rules apply at any price level; tested on synthetic chains at spots of 100 and 24,000.
* **Reports store curves, not just SVI parameters.** A 1e-15 change in the input moved fitted SVI parameters by up to 0.03 while the at-the-money implied vol moved by 5e-7 (found while writing the snapshot round-trip test). Parameters are poorly identified; the curve is what is stable. Reports therefore include implied vols on a fixed log-moneyness grid, and the parameter field is named to warn you not to compare it across snapshots.
* **Two independent butterfly checks.** The density from second differences of call prices (on a strike grid that is uniform, as the formula requires) and Gatheral's closed-form g(k). A first version of the density check was wrong (uneven grid); it was caught only by comparing it with g(k), and both views are now tested to agree on a clean smile and on a published violating one.
* **Calendar arbitrage is reported, not repaired.** Slices are fitted independently; if they cross, the report says FAIL. A calendar-free parameterisation (SSVI) is on the roadmap.
* **Honest statistics by default.** The Diebold-Mariano test is overlap-corrected, uncertainty comes from block bootstraps, and a recorded rule says when a difference counts: the range excludes zero **and** the p-value is below 0.05 (the corrected test still falsely rejects about 9% of the time at a nominal 5% in this project's simulations).
* **Kupiec coverage test.** `vol.var_backtest` turns each forecast into a one-day Value-at-Risk limit (tail quantile of a normal or unit-variance Student-t shock times the forecast volatility, scaled to a day, zero mean). A breach is the NEXT day's return falling below the limit, so a forecast never sees the return it is judged on (tested). `kupiec_pof` is the 1995 proportion-of-failures likelihood-ratio test against a chi-square with one degree of freedom, checked against a hand computation and for size and power on simulated returns. Limits, stated plainly: the forecasts are month-average volatilities used as a one-day scale; the test counts breaches only and does not detect clustering (a Christoffersen independence test would be the natural next step); implied vol carries a premium, so it is expected to be conservative and a rejection there is not evidence of a bad volatility forecast; a normal shock tends to understate the 1% tail of fat-tailed returns, so compare the `t` option.
* **The leak detector is a library function.** `backtest.truncation_test(signal_fn, data, days)` works on any signal without reading its code.

---

## Data sources and what can go wrong

| Topic | What to know |
|---|---|
| **SPY options are American-style** | They are priced here as European (Black-76). Early exercise is ignored, which biases forwards from put-call parity and the prices of in-the-money options. Only out-of-the-money quotes are used for the smile, which limits the effect but does not remove it. The report prints this warning for SPY. NIFTY index options are European-style. |
| **Yahoo (SPY)** | Snapshot of the current chain only (no history). Bid/ask are often zero or stale outside market hours: run during the session. Yahoo's own implied-vol column is ignored. Yahoo's terms apply. |
| **NSE (NIFTY)** | Uses the website's JSON endpoint, which needs browser-like headers and cookies, may rate-limit, change fields or block automated access. Check NSE's terms of use. If it fails, download the chain yourself and use `--source csv`. |
| **History of real surfaces** | Free sources give only the current chain. The only free way to build a history is to **run `volkit snapshot` every trading day** and keep the files (the store is atomic and replayable). Historical option data otherwise needs a paid vendor. |
| **Expiry times** | Time to expiry is measured to a fixed local close on the expiry date (16:00 America/New_York for SPY, 15:30 Asia/Kolkata for NIFTY). This is an approximation: some ETF options may trade slightly later than 16:00, and settlement conventions differ by product, so check yours and edit the preset if needed. |
| **Rates** | Supplied by you, continuously compounded. The forward comes from parity, so dividends need no assumption, but the discount factor depends on the rate. |
| **Index history** | `^GSPC` + `^VIX` and `^NSEI` + `^INDIAVIX` from Yahoo. Volatility indices are not at-the-money implied vols; the straddle backtest has a `haircut` for that. The data checks (stale implied vol, one-day jumps, OHLC validity, inferred calendar) print warnings you should read. |

Scheduling a daily snapshot (Linux/macOS cron; on Windows run the same command from Task Scheduler):

```
55 15 * * 1-5  cd /path/to/project && volkit snapshot --market SPY --rate 0.04 --out data   # set the time for your time zone; run before the close
```

---

## The Streamlit app

`volkit app` opens four views: forecast race against GJR-GARCH (with the strict reading rule), Kupiec coverage by tail level, straddle selling with a haircut slider and the exact break-even, and an option surface built from a synthetic chain, an uploaded chain, or (untested) a live fetch. It calls the same library functions as the command line and the table-building code is separated from the widgets. Demo data are synthetic and labelled. The risk-free rate has no default for real chains, as on the command line.

**Status of the app:** the app has been run on live Yahoo SPY data (screenshots above) and the helper functions are covered by tests, but the widget layer itself is not covered by automated tests. The NSE live fetch is untested. One known cosmetic issue: the app still shows a banner saying the Yahoo adapter has not been tested live; that text is out of date for SPY.

## What the tests cover, and what they cannot

| Covered (82 tests, all passing) | Not covered |
|---|---|
| Pricing against textbook values, parity, finite-difference Greeks | Anything on **live** Yahoo or NSE data in an automated way (SPY was run by hand; NIFTY not yet) |
| Implied-vol solver round trip on 2,000 random quotes including far out-of-the-money; arbitrage-violating prices rejected | How real quote noise, stale prices and zero-day expiries behave |
| Forward estimation (within 0.2% of truth), cleaning with reason codes, SVI parameter and curve recovery, surface accuracy near the money on synthetic chains (measured errors 0.01 to 0.17 vol points; test limits 1.5 at SPY scale and 1.0 at NIFTY scale) | Whether the default cleaning thresholds suit real chains: expect to tune them |
| Butterfly checks agree on a clean and on a published violating smile; soft penalty removes a forced violation at a measured cost; calendar crossing detected | Behaviour on thin or one-sided chains beyond the error paths tested |
| Forecasters, scoring and backtest reproduce the research code exactly (frozen reference values); leak test clears honest signals and catches the leaky one; the naive significance test's overconfidence is reproduced | Whether results on real data resemble the synthetic ones (that is what the research command is for) |
| Provider adapters against fakes, including retries, a missing library, an HTTP 403, a changed JSON shape; a NIFTY-scale chain; snapshot store round trip; CLI exit codes; strict-JSON reports | Concurrency, very large chains, long-running operation |

**Performance (measured on one CPU core):** the implied-vol solver processes about 200,000 quotes per second (1,000,000 quotes in 4.9 s, 99.5% converged). Building a full surface for a 25-expiry, 6,050-quote chain takes about 37 to 40 s, almost all of it SVI random restarts. `svi.n_jobs` fits expiries in parallel and gives **identical results** (tested), but the speed-up has **not** been measured because the test machine had one core.

---

## First real run: checklist

1. `pytest` and `volkit demo` pass on your machine (Python 3.11 or newer; tested here on 3.12).
2. During market hours: `volkit snapshot --market SPY --rate <your rate> --plots`. Look at: the share of quotes kept and the rejection reasons; forward estimates from `parity` rather than `carry_fallback`; butterfly and calendar verdicts; whether the plotted fits follow the quotes; whether the 30-day at-the-money vol is in the same ballpark as the VIX (it will not be equal).
3. Repeat for NIFTY; if the NSE call fails, use the CSV route and note what the endpoint actually returned so the adapter can be corrected.
4. If too many quotes are rejected, adjust `[cleaning]` in a config file rather than editing code.
5. Start the daily snapshot job so a history accumulates.

---

## What this is not

Not a trading system, not a data vendor, not a risk engine. There is no database, monitoring, alerting, authentication, streaming or multi-machine execution, and no live-data guarantees. "Scale" here means: vectorised numerics, per-expiry parallelism, atomic file outputs and a repeatable CLI, which is enough for daily snapshots of a few underlyings on one machine.

## Design alternatives (why this choice, what else exists)

This project is also a learning exercise, so each main choice lists the alternatives and why they were or were not used.

| Question | Used here | Alternatives | Why |
|---|---|---|---|
| Pricing formula | Black-76 (on the forward) | Plain Black-Scholes; binomial tree or Bjerksund-Stensland for American options | Black-76 takes the forward from put-call parity, so dividends need no assumption. It ignores early exercise, which matters for SPY; a tree or American approximation would fix that at higher cost. |
| Smile shape | SVI per expiry | SSVI / eSSVI (whole surface, no calendar arbitrage by construction); SABR; cubic splines | SVI is simple and has a closed-form arbitrage check. SSVI is the planned upgrade. |
| Volatility model | GJR-GARCH | GARCH(1,1), EGARCH, realised-vol models (HAR-RV), stochastic volatility | GJR captures that falls raise volatility more than rises. The race above shows HAR is statistically tied. |
| Forecast loss | QLIKE | Squared error (MSE) | QLIKE is less distorted by a few huge volatility spikes. |
| Tail check | Kupiec (count of breaches) | Christoffersen (also tests clustering); Expected Shortfall tests | Kupiec is the simplest. It cannot see breaches bunching together, so Christoffersen is the natural next step. |
| Shock distribution | normal (option: Student-t) | skewed-t, filtered historical simulation | Fat tails make normal VaR too optimistic at 1%. |
| Optimiser randomness | random restarts per SVI fit | warm starts, analytic gradients, global optimisers | Restarts avoid bad local minima but are slow; this is where the runtime goes. |

## Known limitations and roadmap

Found in live runs: calendar arbitrage between adjacent short expiries, and unstable fits on short expiries with few quotes. Likely fixes: SSVI, a longer minimum expiry or quote-count rule, and weighting fits by bid-ask width. A Christoffersen test for VaR breach clustering. NIFTY live run.

Longer list: American-option adjustment for SPY (or using European index options instead); SSVI / eSSVI to remove calendar arbitrage by construction; bid-ask-corridor-aware calibration; an interest-rate curve instead of one rate; dividend and borrow handling beyond the parity forward; faster SVI fitting (analytic Jacobian, warm starts); Parquet storage; surface-history analytics once snapshots accumulate; range-based HAR inputs and the implied-vol information test in the daily report.

## Acknowledgements

The architecture follows the open-source MIT-licensed repository `github.com/mvxddd/garch-vol-surface`; this package is an independent implementation (not copied from it). Released under the MIT licence (see `LICENSE`). It uses the `arch` package for GARCH estimation. Methods: Black (1976); Glosten, Jagannathan and Runkle (1993); Diebold and Mariano (1995); Harvey, Leybourne and Newbold (1997); Patton (2011); Corsi (2009); Parkinson (1980), Garman and Klass (1980), Rogers and Satchell (1991); Gatheral and Jacquier (2014).
