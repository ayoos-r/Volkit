"""Walk-forward volatility forecasters.  Every forecast made on day t uses data up to day t only; parameters are refit every `refit_every`
days on data available at that time.  All outputs are annualised volatilities of the NEXT `cal.horizon` trading days (about one month)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np, pandas as pd
from arch import arch_model
from ..calendar import Calendar


@dataclass
class ForecastResult:
    values: np.ndarray
    n_fits: int = 0
    n_integrated: int = 0       # fits whose persistence reached ~1 and fell back to a flat forecast (reported, never hidden)


def rv_forward(ret, cal: Calendar):
    """Realised volatility over the NEXT horizon days (days t+1 .. t+H), annualised.  NaN for the last H days.  Uses the FUTURE: for scoring only."""
    ret = np.asarray(ret, float); fwd = pd.Series(ret**2)[::-1].rolling(cal.horizon).sum()[::-1].shift(-1)
    return np.sqrt(fwd / cal.horizon * cal.dpy).values


def gjr_forecast(ret, cal: Calendar, o: int = 1, first_fit: int = 500, refit_every: int = 63) -> ForecastResult:
    """Walk-forward GJR-GARCH (o=1) or GARCH(1,1) (o=0) with Student-t shocks; multi-step forecast from the fitted persistence."""
    H, dpy = cal.horizon, cal.dpy; ret = np.asarray(ret, float); n = len(ret); x = ret * 100; f = np.full(n, np.nan); n_fits = n_int = 0
    for t0 in range(first_fit, n, refit_every):
        res = arch_model(x[:t0], mean="Constant", vol="GARCH", p=1, o=o, q=1, dist="t").fit(disp="off", show_warning=False)
        pr = res.params; mu, om, a, b = pr["mu"], pr["omega"], pr["alpha[1]"], pr["beta[1]"]; g = pr["gamma[1]"] if o else 0.0
        pers = a + g / 2 + b; integrated = pers >= 0.9999; n_fits += 1; n_int += int(integrated); lr = np.nan if integrated else om / (1 - pers)
        end = min(t0 + refit_every, n); h = np.empty(n); h[0] = np.var(x[:t0])
        for t in range(1, end):
            e = x[t - 1] - mu; h[t] = om + (a + g * (e < 0)) * e**2 + b * h[t - 1]
        for t in range(t0, end):
            e = x[t] - mu; hn = om + (a + g * (e < 0)) * e**2 + b * h[t]
            tot = hn * H if integrated else lr * H + (hn - lr) * (pers ** np.arange(H)).sum()
            f[t] = np.sqrt(tot / H * dpy) / 100
    return ForecastResult(f, n_fits, n_int)


def ewma_forecast(ret, cal: Calendar, lam: float = 0.94):
    ret = np.asarray(ret, float); h = np.empty(len(ret)); h[0] = ret[:50].var()
    for t in range(1, len(ret)): h[t] = lam * h[t - 1] + (1 - lam) * ret[t - 1] ** 2
    return np.sqrt((lam * h + (1 - lam) * ret**2) * cal.dpy)


def constant_forecast(ret, cal: Calendar):
    ret = np.asarray(ret, float); return np.sqrt(pd.Series(ret**2).expanding().mean().values * cal.dpy)


def debiased_iv(iv, rv_fwd, cal: Calendar):
    """Implied vol rescaled by the realised/implied variance ratio observed so far, using only 21-day windows already COMPLETE on day t."""
    iv, rv_fwd = np.asarray(iv, float), np.asarray(rv_fwd, float); H = cal.horizon; n = len(iv); out = np.full(n, np.nan)
    cs_r = np.cumsum(np.nan_to_num(rv_fwd**2)); cs_i = np.cumsum(iv**2)
    for t in range(H + 100, n):
        s = t - H; out[t] = np.sqrt(iv[t] ** 2 * cs_r[s] / cs_i[s])
    return out


def har_forecast(ret, cal: Calendar, iv=None, first_fit: int = 500, refit_every: int = 63, kind: str = "log", windows=None, proxy=None):
    """HAR-RV (Corsi 2009) on daily data: regress the next-H-day average variance on past average variances over several windows (default 1, 5, 22
    days), optionally plus implied variance (`iv`).  `proxy` replaces squared returns as the daily input (e.g. a range-based estimator); the TARGET
    is always close-to-close.  Fitted by least squares on rows whose outcome was already complete on the fit day.  kind='log' (default) is the
    stable choice; kind='level' can predict near-zero variance and is floored at the calmest outcome seen so far.  Returns (forecast, coefficients)."""
    H, dpy = cal.horizon, cal.dpy; ret = np.asarray(ret, float); n = len(ret); r2 = ret**2; f2 = r2 if proxy is None else np.asarray(proxy, float); s = pd.Series(f2)
    windows = windows or (1, 5, 22)
    X = np.column_stack([f2 if w == 1 else s.rolling(w).mean().values for w in windows]); ivx = None if iv is None else np.asarray(iv, float) ** 2 / dpy
    if kind == "log": X = np.log(np.maximum(X, 1e-9)); ivx = None if ivx is None else np.log(ivx)
    if ivx is not None: X = np.column_stack([X, ivx])
    cs = np.concatenate([[0], np.cumsum(r2)]); y = np.full(n, np.nan)
    for t in range(n - H): y[t] = (cs[t + H + 1] - cs[t + 1]) / H
    f = np.full(n, np.nan); coefs = []; w0 = max(windows)
    for t0 in range(first_fit, n, refit_every):
        rows = np.arange(w0, t0 - H + 1); rows = rows[np.isfinite(X[rows]).all(1)]; A = np.column_stack([np.ones(len(rows)), X[rows]]); end = min(t0 + refit_every, n)
        if kind == "level":
            b = np.linalg.lstsq(A, y[rows], rcond=None)[0]; floor = y[rows].min(); pred = np.maximum(b[0] + X[t0:end] @ b[1:], floor)
        else:
            ly = np.log(y[rows]); b = np.linalg.lstsq(A, ly, rcond=None)[0]; smear = np.mean(np.exp(ly - A @ b)); pred = np.exp(b[0] + X[t0:end] @ b[1:]) * smear
        coefs.append(b); f[t0:end] = np.sqrt(pred * dpy)
    return f, coefs
