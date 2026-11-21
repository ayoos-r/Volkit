"""Vectorised, safeguarded implied-volatility solver (Black-76).

Newton's method is fast but can leap out of range where vega is tiny (far out-of-the-money); bisection is slow but cannot fail.  This
solver keeps a bracket [lo, hi] for every quote, takes a Newton step when it stays inside the bracket and a bisection step when not.
Quotes outside the no-arbitrage price bounds return NaN instead of a made-up number."""
from __future__ import annotations
import numpy as np
from .black import black76_price, black76_vega


def implied_vol_black76(price, F, K, T, r, cp, tol: float = 1e-10, max_iter: int = 100, lo: float = 1e-6, hi: float = 5.0):
    price, F, K, T, cp = np.broadcast_arrays(*(np.asarray(a, float) for a in (price, F, K, T, cp)))
    shape = price.shape; price, F, K, T, cp = (a.ravel().copy() for a in (price, F, K, T, cp))
    disc = np.exp(-r * T)
    lower = disc * np.maximum(cp * (F - K), 0.0); upper = disc * np.where(cp > 0, F, K)
    valid = np.isfinite(price) & np.isfinite(F) & np.isfinite(K) & (T > 0) & (K > 0) & (F > 0) & (price > lower + 1e-12) & (price < upper - 1e-12)
    out = np.full(price.shape, np.nan)
    if not valid.any(): return out.reshape(shape)
    p, f, k, t, c = price[valid], F[valid], K[valid], T[valid], cp[valid]
    a = np.full(p.shape, lo); b = np.full(p.shape, hi)
    reachable = (black76_price(f, k, t, r, a, c) <= p) & (black76_price(f, k, t, r, b, c) >= p)        # price must be reachable inside [lo, hi]
    sig = np.clip(np.sqrt(2 * np.pi / t) * p / (np.exp(-r * t) * f), 0.05, 2.0)                           # Brenner-Subrahmanyam-style start
    for _ in range(max_iter):
        err = black76_price(f, k, t, r, sig, c) - p
        if np.nanmax(np.abs(err)) < tol: break
        b = np.where(err > 0, sig, b); a = np.where(err <= 0, sig, a)                                      # tighten the bracket
        v = black76_vega(f, k, t, r, sig); step = sig - err / np.where(v > 1e-14, v, np.nan)
        ok = np.isfinite(step) & (step > a) & (step < b)
        sig = np.where(ok, step, 0.5 * (a + b))                                                            # Newton when safe, else bisect
    res = np.where(reachable & (np.abs(black76_price(f, k, t, r, sig, c) - p) < max(tol * 1e3, 1e-8)), sig, np.nan)
    out[valid] = res
    return out.reshape(shape)
