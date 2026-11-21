"""Scoring and significance tests for volatility forecasts."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy import stats
from scipy.special import xlogy
from ..calendar import Calendar


def qlike(real_var, forecast_var):
    """QLIKE loss (lower is better); penalises under-prediction more than over-prediction."""
    r = np.asarray(real_var, float) / np.asarray(forecast_var, float); return r - np.log(r) - 1


def dm_test(loss_a, loss_b, horizon: int, mode: str = "hln"):
    """Diebold-Mariano test that two forecasts have equal average loss.  mode='naive' ignores that overlapping `horizon`-day windows share information
    (it raised false alarms about 52% of the time at a nominal 5% in this project's simulations); 'hac' corrects for the overlap; 'hln' (default) adds
    the Harvey-Leybourne-Newbold small-sample adjustment.  Returns (statistic, two-sided p-value); negative statistic = A has the LOWER loss."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float); T = len(d); dbar = d.mean(); dc = d - dbar
    lag = 0 if mode == "naive" else horizon - 1; lrv = (dc @ dc) / T
    for k in range(1, lag + 1): lrv += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / T
    stat = dbar / np.sqrt(lrv / T)
    if mode == "hln":
        stat *= np.sqrt((T + 1 - 2 * horizon + horizon * (horizon - 1) / T) / T); return float(stat), float(2 * stats.t.sf(abs(stat), T - 1))
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


def block_indices(n: int, block: int, reps: int, rng: np.random.Generator):
    """Circular block-bootstrap index matrix (reps x n): resamples chunks of time, preserving short-range dependence."""
    nb = int(np.ceil(n / block)); st = rng.integers(0, n, (reps, nb)); return ((st[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]


def exam_losses(rv_fwd, forecasts: dict, cal: Calendar, first: int = 500):
    """QLIKE per day for each forecaster against realised forward volatility.  Only days where EVERY forecaster has a value and the outcome is known
    are scored.  Returns (day_index, {name: loss_array})."""
    rv_fwd = np.asarray(rv_fwd, float); n = len(rv_fwd); idx = np.arange(first, n - cal.horizon); ok = np.isfinite(rv_fwd[idx])
    for f in forecasts.values(): ok &= np.isfinite(np.asarray(f, float)[idx])
    idx = idx[ok]; rv2 = rv_fwd[idx] ** 2
    return idx, {k: qlike(rv2, np.asarray(f, float)[idx] ** 2) for k, f in forecasts.items()}


# ---- Value-at-Risk coverage: the Kupiec proportion-of-failures test ----
def kupiec_pof(n_exceed: int, n_obs: int, p: float) -> dict:
    """Kupiec (1995) proportion-of-failures test.  H0: the true exceedance probability equals `p` (the VaR tail level, e.g. 0.05).
    LR = -2 ln[(1-p)^(N-x) p^x] + 2 ln[(1-x/N)^(N-x) (x/N)^x], chi-square with 1 degree of freedom under H0.  Handles x = 0 and x = N.
    It checks only HOW OFTEN the limit is breached, not whether breaches cluster (it assumes they are independent)."""
    x, N = int(n_exceed), int(n_obs)
    if N <= 0 or not 0 <= x <= N: raise ValueError("need 0 <= exceedances <= observations and at least one observation")
    if not 0.0 < p < 1.0: raise ValueError("tail probability p must be strictly between 0 and 1")
    ph = x / N; ll0 = xlogy(N - x, 1 - p) + xlogy(x, p); ll1 = xlogy(N - x, 1 - ph) + xlogy(x, ph)      # xlogy(0, 0) = 0, so x = 0 and x = N are fine
    lr = max(float(2 * (ll1 - ll0)), 0.0)
    return {"n_obs": N, "exceedances": x, "expected": p * N, "hit_rate": ph, "lr": lr, "p_value": float(stats.chi2.sf(lr, 1))}


def _std_quantile(alpha: float, dist: str, df: float) -> float:
    """Lower-tail quantile of a UNIT-VARIANCE shock distribution."""
    if dist == "normal": return float(stats.norm.ppf(alpha))
    if dist == "t":
        if df <= 2: raise ValueError("Student-t needs df > 2 for a finite variance")
        return float(stats.t.ppf(alpha, df) * np.sqrt((df - 2) / df))
    raise ValueError(f"unknown distribution {dist!r}; use 'normal' or 't'")


def var_backtest(ret, forecasts: dict, idx, cal: Calendar, alphas=(0.05, 0.01), dist: str = "normal", df: float = 6, level: float = 0.05) -> pd.DataFrame:
    """Kupiec test of each volatility forecast used as a one-day VaR.  On day t the forecast gives sigma_t = vol_t / sqrt(dpy); the limit is
    q_alpha * sigma_t (zero mean assumed) and an exceedance is the NEXT day's return r[t+1] falling below it.  `idx` is the set of forecast days
    (use the one from `exam_losses` so the same days are scored as in the QLIKE race).  NOTE the forecasts are averages over the next month, so this
    uses a month-average volatility as a one-day scale: honest for 'is the level right', not a model of day-to-day risk.  Implied vol includes a premium,
    so it is expected to be conservative (too FEW exceedances) and is rejected for that reason, not because it is a bad forecast of volatility."""
    ret = np.asarray(ret, float); idx = np.asarray(idx, int); idx = idx[idx + 1 < len(ret)]; nxt = ret[idx + 1]; rows = []
    for name, f in forecasts.items():
        sig = np.asarray(f, float)[idx] / np.sqrt(cal.dpy); ok = np.isfinite(sig) & np.isfinite(nxt) & (sig > 0)
        for a in alphas:
            k = kupiec_pof(int((nxt[ok] < _std_quantile(a, dist, df) * sig[ok]).sum()), int(ok.sum()), a)
            verdict = "pass" if k["p_value"] >= level else ("reject: too many exceedances" if k["hit_rate"] > a else "reject: too few exceedances")
            rows.append({"forecaster": name, "alpha": a, "n_obs": k["n_obs"], "expected_exceedances": k["expected"], "exceedances": k["exceedances"],
                         "hit_rate": k["hit_rate"], "lr_pof": k["lr"], "p_value": k["p_value"], "verdict": verdict})
    return pd.DataFrame(rows)
