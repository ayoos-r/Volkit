"""No-arbitrage checks on fitted slices.

Butterfly (a slice): the implied probability density must never be negative.  Two independent views are reported: the density from
second differences of Black-76 call prices (the notebook-6 check) and Gatheral's closed-form g(k).
Calendar (across slices): total variance at the same log-moneyness must not decrease with expiry."""
from __future__ import annotations
import numpy as np
from ..pricing import black76_price
from .svi import svi_w, durrleman_g


def butterfly_check(params, F: float, T: float, rate: float, k_range=(-0.5, 0.5), n_grid: int = 801) -> dict:
    """Two views of the same rule.  (1) Density from second differences of call prices on a grid UNIFORM IN STRIKE (the second-difference
    formula needs even spacing).  (2) Gatheral's g(k) in closed form; g_min < 0 means a butterfly violation.  They should agree."""
    Kg = np.linspace(F * np.exp(k_range[0]), F * np.exp(k_range[1]), n_grid); h = Kg[1] - Kg[0]; kg = np.log(Kg / F)
    iv = np.sqrt(np.maximum(svi_w(kg, params), 1e-9) / T); C = black76_price(F, Kg, T, rate, iv, 1)
    dens = np.exp(rate * T) * (C[2:] - 2 * C[1:-1] + C[:-2]) / h**2
    dip = float(dens.min() / dens.max()); g_min = float(np.min(durrleman_g(np.log(Kg[1:-1] / F), params)))
    neg_mass = float(np.sum(np.maximum(-dens, 0.0)) * h)                                       # probability that the smile assigns to "negative" outcomes
    verdict = "PASS" if dip >= -1e-7 else ("MINOR" if dip > -0.001 else "FAIL")             # MINOR: dips below zero by less than 0.1% of the peak
    return {"verdict": verdict, "density_dip_pct_of_peak": dip * 100.0, "negative_probability_mass": neg_mass, "g_min": g_min}


def calendar_check(slices: list, k_range=(-0.4, 0.4), n_grid: int = 200, tol: float = 1e-6) -> list:
    """`slices` must be sorted by expiry; each needs .label, .T and .params."""
    kg = np.linspace(*k_range, n_grid); out = []
    for a, b in zip(slices[:-1], slices[1:]):
        gap = float(np.min(svi_w(kg, b.params) - svi_w(kg, a.params)))
        out.append({"pair": f"{a.label} -> {b.label}", "smallest_gap": gap, "verdict": "PASS" if gap > -tol else "FAIL"})
    return out
