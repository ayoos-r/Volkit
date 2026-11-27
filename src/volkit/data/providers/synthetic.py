"""A synthetic option chain with a KNOWN smile, for tests and the offline demo.  It reproduces the junk found in real chains (missing bids on
cheap wings, noisy mids, wide spreads) so the cleaning and fitting code is exercised on something realistic."""
from __future__ import annotations
import numpy as np, pandas as pd
from ...pricing import black76_price
from ..schema import ChainSnapshot


def true_smile_iv(K, F, T):
    """The ground-truth smile: ATM level + downward skew + curvature, flattening with maturity (the notebook-4 design)."""
    k = np.log(np.asarray(K, float) / F)
    atm = 0.17 + 0.03 * (1 - np.exp(-3 * T)); slope = -0.12 - 0.07 / np.sqrt(T); curve = 0.25
    return np.maximum(atm + slope * k + curve * k * k, 0.05)


class SyntheticChainProvider:
    def __init__(self, spot: float = 100.0, rate: float = 0.04, div_yield: float = 0.015, days: tuple = (30, 91, 182, 365), seed: int = 3,
                 strike_step_frac: float = 0.025, strike_range: tuple = (0.7, 1.3), snapshot_time: str = "2026-01-15 16:00:00+00:00"):
        self.spot, self.rate, self.q, self.days, self.seed = spot, rate, div_yield, days, seed
        self.step, self.range, self.snapshot_time = strike_step_frac, strike_range, pd.Timestamp(snapshot_time)

    def fetch(self, symbol: str = "SYN", **_) -> ChainSnapshot:
        rng = np.random.default_rng(self.seed); S, r, q = self.spot, self.rate, self.q; scale = S / 100.0; rows = []
        strikes = np.arange(self.range[0] * S, self.range[1] * S + 1e-9, self.step * S)
        for d in self.days:
            T = d / 365.0; F = S * np.exp((r - q) * T); expiry = (self.snapshot_time + pd.Timedelta(days=d)).tz_localize(None).normalize()
            for K in strikes:
                for cp in (+1, -1):
                    sig = float(true_smile_iv(K, F, T)); px = float(black76_price(F, K, T, r, sig, cp))
                    mid = max(px + rng.normal(0, 0.004 * scale), 0.001 * scale); spread = (0.02 + 0.02 * mid / scale) * scale
                    bid, ask = max(mid - spread / 2, 0.0), mid + spread / 2
                    if px < 0.08 * scale and rng.random() < 0.6: bid = 0.0                      # dealers often show no bid on lottery tickets
                    rows.append(dict(expiry=expiry, strike=K, cp=cp, bid=bid, ask=ask, last=mid, volume=0, open_interest=0, true_iv=sig, true_forward=F, true_T=T))
        return ChainSnapshot(pd.DataFrame(rows), S, self.snapshot_time, symbol, "synthetic", {"rate": r, "div_yield": q, "truth_columns": ["true_iv", "true_forward", "true_T"]})
