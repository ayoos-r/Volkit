"""Synthetic index history with a KNOWN truth (GJR-GARCH with fat tails, a planted variance premium in the implied vol, optional intraday OHLC).
Used by the tests and the offline demo.  The same generator produced the synthetic results quoted in the project's notebooks."""
from __future__ import annotations
import numpy as np, pandas as pd
from ..calendar import Calendar
from ..vol.forecast import rv_forward

TRUE = dict(omega=4.0e-6, alpha=0.04, gamma=0.08, beta=0.88, mu=0.0003, df=6)


def simulate_history(cal: Calendar, n: int = 1500, seed: int = 0, burn: int = 500, premium: float = 1.20, iv_noise_sd: float = 0.06, iv_noise_phi: float = 0.9,
                     ohlc: bool = False, steps: int = 390, on_share: float = 0.15, start: str = "2010-01-04") -> pd.DataFrame:
    H, dpy, P = cal.horizon, cal.dpy, TRUE; rng = np.random.default_rng(seed); N = n + burn
    z = rng.standard_t(P["df"], N) * np.sqrt((P["df"] - 2) / P["df"]); pers = P["alpha"] + P["gamma"] / 2 + P["beta"]
    h = np.empty(N); x = np.empty(N); h[0] = P["omega"] / (1 - pers)
    for t in range(N):
        if t > 0:
            e = x[t - 1] - P["mu"]; h[t] = P["omega"] + (P["alpha"] + P["gamma"] * (e < 0)) * e**2 + P["beta"] * h[t - 1]
        x[t] = P["mu"] + np.sqrt(h[t]) * z[t]
    e = x - P["mu"]; h_next = P["omega"] + (P["alpha"] + P["gamma"] * (e < 0)) * e**2 + P["beta"] * h
    lr = P["omega"] / (1 - pers); ev = lr * H + (h_next - lr) * (pers ** np.arange(H)).sum(); true_vol = np.sqrt(ev / H * dpy)
    eps = np.empty(N); eps[0] = 0; sd_in = iv_noise_sd * np.sqrt(1 - iv_noise_phi**2)
    for t in range(1, N): eps[t] = iv_noise_phi * eps[t - 1] + rng.normal(0, sd_in)
    iv = true_vol * np.sqrt(premium) * np.exp(eps); sl = slice(burn, None)
    df = pd.DataFrame(dict(ret=x[sl], true_vol=true_vol[sl], iv=iv[sl])); df["rv_fwd"] = rv_forward(df["ret"].values, cal); df["h_daily"] = h[sl]
    if ohlc:
        ro = np.random.default_rng(seed + 777); xs, hs = x[sl], h[sl]; eps_t = xs - P["mu"]; n_ = len(xs); w = on_share
        a = w * eps_t + np.sqrt(w * (1 - w) * hs) * ro.standard_normal(n_); b = eps_t - a; sig_i = np.sqrt((1 - w) * hs)
        W = np.cumsum(ro.standard_normal((n_, steps)), axis=1) / np.sqrt(steps); k = np.arange(1, steps + 1) / steps
        path = k[None, :] * (P["mu"] + b)[:, None] + sig_i[:, None] * (W - k[None, :] * W[:, -1:]); path = np.concatenate([np.zeros((n_, 1)), path], axis=1)
        cprev = 100 * np.exp(np.concatenate([[0.0], np.cumsum(xs)[:-1]])); op = cprev * np.exp(a)
        df["open"], df["high"], df["low"], df["close"] = op, op * np.exp(path.max(1)), op * np.exp(path.min(1)), cprev * np.exp(xs)
    df.index = pd.bdate_range(start, periods=len(df)); return df


def as_price_history(h: pd.DataFrame) -> pd.DataFrame:
    """Turn a simulated history into the (close, iv) frame a real data source would give: the price is 100 * exp(cumulative return)."""
    return pd.DataFrame({"close": 100 * np.exp(h["ret"].cumsum()), "iv": h["iv"]}, index=h.index)
