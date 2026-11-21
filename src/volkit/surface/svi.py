"""Raw SVI smile in total-variance units: w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + s^2)), k = ln(K / F).

fit_svi runs several random restarts (a single fit can get stuck: this is the lesson of notebook 5), weights points by vega-like trust, and can
add a soft penalty for butterfly arbitrage using Gatheral's g(k) >= 0 condition (experimental)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

BOUNDS_LO = [-1.0, 1e-4, -0.999, -1.0, 1e-3]; BOUNDS_HI = [1.0, 5.0, 0.999, 1.0, 2.0]


def svi_w(k, p):
    a, b, rho, m, s = p; k = np.asarray(k, float)
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s**2))

def svi_dw(k, p):
    a, b, rho, m, s = p; k = np.asarray(k, float)
    return b * (rho + (k - m) / np.sqrt((k - m) ** 2 + s**2))

def svi_d2w(k, p):
    a, b, rho, m, s = p; k = np.asarray(k, float)
    return b * s**2 / ((k - m) ** 2 + s**2) ** 1.5

def durrleman_g(k, p):
    """Gatheral-Jacquier butterfly function: g(k) >= 0 for all k means no butterfly arbitrage in this slice."""
    k = np.asarray(k, float); w = np.maximum(svi_w(k, p), 1e-12); w1, w2 = svi_dw(k, p), svi_d2w(k, p)
    return (1 - k * w1 / (2 * w)) ** 2 - (w1**2 / 4) * (1 / w + 0.25) + w2 / 2

def min_variance(p) -> float:
    a, b, rho, m, s = p; return a + b * s * np.sqrt(1 - rho**2)


@dataclass(frozen=True)
class SVIFit:
    params: tuple
    rmse_w: float                # root-mean-square error in total variance
    rmse_vol_pts: float          # same error expressed in implied-vol points, using each point's own maturity-scaled variance
    n_points: int
    n_starts_good: int           # restarts whose cost was within 2x of the best
    n_starts: int
    g_min: float                 # smallest Durrleman g on the grid (negative = butterfly violation)


def fit_svi(k, w, T: float, weights=None, n_starts: int = 12, seed: int = 0, butterfly_penalty: float = 0.0, k_grid=None) -> SVIFit:
    k, w = np.asarray(k, float), np.asarray(w, float); wt = np.ones_like(k) if weights is None else np.asarray(weights, float)
    if len(k) < 5: raise ValueError("need at least 5 points to fit 5 SVI parameters")
    rng = np.random.default_rng(seed); kg = np.linspace(k.min() - 0.15, k.max() + 0.15, 80) if k_grid is None else np.asarray(k_grid, float)
    def resid(p):
        r = [wt * (svi_w(k, p) - w), [min(min_variance(p), 0.0) * 100.0]]                      # total variance can never be negative
        if butterfly_penalty > 0: r.append(np.sqrt(butterfly_penalty) * np.minimum(durrleman_g(kg, p), 0.0))
        return np.concatenate(r)
    fits = []
    for i in range(n_starts):
        x0 = ([w.min() * 0.9, 0.1, -0.5, 0.0, 0.1] if i == 0 else
              [rng.uniform(0, w.max()), rng.uniform(0.01, 1), rng.uniform(-0.9, 0.9), rng.uniform(-0.3, 0.3), rng.uniform(0.02, 0.5)])
        x0 = np.clip(x0, np.array(BOUNDS_LO) + 1e-6, np.array(BOUNDS_HI) - 1e-6)
        try: res = least_squares(resid, x0, bounds=(BOUNDS_LO, BOUNDS_HI))
        except Exception: continue
        fits.append((res.cost, res.x))
    if not fits: raise ValueError("all SVI restarts failed")
    fits.sort(key=lambda t: t[0]); best = fits[0][1]; err = svi_w(k, best) - w
    vol_err = (np.sqrt(np.maximum(svi_w(k, best), 1e-12) / T) - np.sqrt(np.maximum(w, 1e-12) / T)) * 100.0
    return SVIFit(tuple(float(x) for x in best), float(np.sqrt(np.mean(err**2))), float(np.sqrt(np.mean(vol_err**2))), len(k),
                  int(sum(c <= 2 * fits[0][0] + 1e-18 for c, _ in fits)), n_starts, float(np.min(durrleman_g(kg, best))))
