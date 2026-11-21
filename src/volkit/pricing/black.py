"""Black-Scholes and Black-76 prices and Greeks (vectorised).  `cp` is +1 for a call and -1 for a put."""
from __future__ import annotations
import numpy as np
from scipy.special import ndtr  # standard normal CDF, fast and vectorised

_SQRT2PI = np.sqrt(2.0 * np.pi)
def _pdf(x): return np.exp(-0.5 * x * x) / _SQRT2PI


def d1_d2(S, K, T, r, sigma, q=0.0):
    S, K, T, sigma = (np.asarray(a, float) for a in (S, K, T, sigma))
    sd = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sd
    return d1, d1 - sd


def bs_price(S, K, T, r, sigma, cp=1, q=0.0):
    """Black-Scholes price with continuous dividend yield q."""
    d1, d2 = d1_d2(S, K, T, r, sigma, q); cp = np.asarray(cp, float)
    return cp * (S * np.exp(-q * T) * ndtr(cp * d1) - K * np.exp(-r * T) * ndtr(cp * d2))


def black76_price(F, K, T, r, sigma, cp=1):
    """Black-76 price on a forward F (no dividend or carry assumption needed)."""
    F, K, T, sigma, cp = (np.asarray(a, float) for a in (F, K, T, sigma, cp)); sd = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd; d2 = d1 - sd
    return np.exp(-r * T) * cp * (F * ndtr(cp * d1) - K * ndtr(cp * d2))


def black76_vega(F, K, T, r, sigma):
    """Price change per 1.00 (100 vol points) of volatility."""
    F, K, T, sigma = (np.asarray(a, float) for a in (F, K, T, sigma)); sd = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    return np.exp(-r * T) * F * _pdf(d1) * np.sqrt(T)


def bs_greeks(S, K, T, r, sigma, cp=1, q=0.0):
    """Delta, gamma, vega (per vol point), theta (per calendar day), rho (per percentage point) for calls and puts."""
    d1, d2 = d1_d2(S, K, T, r, sigma, q); cp = np.asarray(cp, float); S, K, T, sigma = (np.asarray(a, float) for a in (S, K, T, sigma))
    pdf = _pdf(d1); eq, er = np.exp(-q * T), np.exp(-r * T)
    delta = cp * eq * ndtr(cp * d1)
    gamma = eq * pdf / (S * sigma * np.sqrt(T))
    vega = S * eq * pdf * np.sqrt(T) / 100.0
    theta = (-S * eq * pdf * sigma / (2 * np.sqrt(T)) - cp * r * K * er * ndtr(cp * d2) + cp * q * S * eq * ndtr(cp * d1)) / 365.0
    rho = cp * K * T * er * ndtr(cp * d2) / 100.0
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}
