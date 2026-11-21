"""Forward prices from put-call parity, one per expiry.  This needs no dividend or borrow assumption: the market's own call-put differences
near the money pin the forward down.  (For American options such as SPY the parity is only approximate: early exercise is ignored.)"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np, pandas as pd


@dataclass(frozen=True)
class ForwardEstimate:
    forward: float
    n_pairs: int
    dispersion: float          # median absolute deviation of the per-strike estimates, as a fraction of the forward
    method: str                # "parity" or "carry_fallback"


def estimate_forwards(d: pd.DataFrame, spot: float, rate: float, n_pairs: int = 5, min_pairs: int = 3, fallback_div_yield: float | None = None) -> dict:
    """`d` must have expiry, strike, cp, mid, T and a boolean `keep`.  Returns {expiry: ForwardEstimate}; expiries with too few usable call/put
    pairs use cost-of-carry if `fallback_div_yield` is given, and are otherwise omitted (never guessed silently)."""
    out = {}
    for exp, g in d[d["keep"]].groupby("expiry"):
        T = float(g["T"].iloc[0]); F0 = spot * np.exp(rate * T)
        c = g[g["cp"] == 1].set_index("strike")["mid"]; p = g[g["cp"] == -1].set_index("strike")["mid"]; both = c.index.intersection(p.index)
        if len(both) >= min_pairs:
            near = both[np.argsort(np.abs(np.log(both.values / F0)))[:n_pairs]]
            est = near.values + np.exp(rate * T) * (c[near].values - p[near].values); F = float(np.median(est))
            out[exp] = ForwardEstimate(F, len(near), float(np.median(np.abs(est - np.median(est))) / F), "parity")
        elif fallback_div_yield is not None:
            out[exp] = ForwardEstimate(float(spot * np.exp((rate - fallback_div_yield) * T)), 0, float("nan"), "carry_fallback")
    return out
