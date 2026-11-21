"""Monthly short-straddle backtest, deliberately simple and deliberately honest.

Each month: sell one at-the-money straddle priced at 0.7979 * spot * implied_vol * sqrt(horizon/dpy) (the at-the-money approximation), pay out the
absolute move over the next `horizon` days.  P&L is in % of spot.  NOT modelled: costs, margin, spreads, hedging, interest drift.  `haircut` scales
the implied vol used to PRICE the straddle (a volatility index is not at-the-money implied vol: 0.90 means it overstates by 10%)."""
from __future__ import annotations
import numpy as np, pandas as pd
from ..calendar import Calendar
from ..vol.scoring import block_indices


def straddle_legs(ret, iv, cal: Calendar, first: int = 500):
    """Returns (trade_days, premium at haircut 1, payoff), all in units of spot."""
    ret, iv = np.asarray(ret, float), np.asarray(iv, float); n = len(ret); S = np.exp(np.cumsum(ret)); ts = np.arange(first, n - cal.horizon, cal.horizon)
    return ts, 0.7979 * iv[ts] * np.sqrt(cal.horizon / cal.dpy), np.abs(S[ts + cal.horizon] / S[ts] - 1)


def monthly_pnl(prem, payoff, haircut: float = 1.0, mask=None):
    p = 100 * (haircut * np.asarray(prem) - np.asarray(payoff)); return p if mask is None else np.where(mask, p, 0.0)


def rolling_z(x, win: int = 252, min_periods: int = 60):
    s = pd.Series(np.asarray(x, float)); m = s.rolling(win, min_periods=min_periods).mean(); sd = s.rolling(win, min_periods=min_periods).std(); return ((s - m) / sd).values


def sell_mask(z_at_trades, threshold: float = 0.5, sell_when: str = "high"):
    """Sell when the premium looks rich (z >= threshold).  sell_when='low' is the INVERTED rule found in the reference repository; kept for testing."""
    z = np.asarray(z_at_trades, float); return np.where(np.isnan(z), False, (z >= threshold) if sell_when == "high" else (z <= -threshold))


def sharpe(x) -> float:
    x = np.asarray(x, float); sd = x.std(); return float("nan") if sd == 0 else float(x.mean() / sd * np.sqrt(12))


def breakeven_haircut(prem, payoff) -> float:
    """Exact: monthly profit is linear in the haircut, so break-even = average payout / average premium (always-sell, before costs)."""
    return float(np.mean(payoff) / np.mean(prem))


def bootstrap_sharpe(pnl, block: int = 6, reps: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Point estimate and (alpha, 1-alpha) block-bootstrap range of the annualised Sharpe ratio of monthly P&L."""
    pnl = np.asarray(pnl, float); bi = block_indices(len(pnl), block, reps, np.random.default_rng(seed)); S = pnl[bi]; sd = S.std(1)
    sh = S.mean(1) / np.where(sd == 0, np.nan, sd) * np.sqrt(12); return sharpe(pnl), float(np.nanpercentile(sh, 100 * alpha)), float(np.nanpercentile(sh, 100 * (1 - alpha)))


def truncation_test(signal_fn, data, days, atol: float = 1e-9) -> pd.DataFrame:
    """THE LEAK DETECTOR.  `signal_fn(data_up_to_t)` returns the signal array.  For each day t compare signal_fn(all data)[t] with
    signal_fn(data[:t+1])[t]: an honest signal gives the same number; one that peeks into the future cannot.  `data` must support .iloc slicing
    (a DataFrame).  Works on any pipeline without reading its code.  (Catches look-ahead through missing future data, the common kind.)"""
    full = np.asarray(signal_fn(data), float); rows = []
    for t in days:
        cut = float(np.asarray(signal_fn(data.iloc[: t + 1].reset_index(drop=True)), float)[t]); f = float(full[t])
        rows.append({"day": int(t), "full_data": f, "data_up_to_day": cut, "identical": bool(np.isclose(f, cut, atol=atol, equal_nan=True))})
    return pd.DataFrame(rows)
