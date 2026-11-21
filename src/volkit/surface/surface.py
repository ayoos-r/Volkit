"""Assemble a volatility surface from a cleaned chain: forwards -> out-of-the-money implied vols -> one SVI fit per expiry -> checks -> an
object that returns implied vol at ANY strike and expiry (linear in total variance across expiries at fixed log-moneyness)."""
from __future__ import annotations
from dataclasses import dataclass, field
import logging
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from ..config import MarketSpec
from ..exceptions import InsufficientDataError
from ..pricing import implied_vol_black76, black76_vega
from .cleaning import clean_chain, rejection_summary
from .forward import estimate_forwards
from .svi import fit_svi, svi_w, SVIFit
from .arbitrage import butterfly_check, calendar_check

log = logging.getLogger(__name__)


@dataclass
class SVISlice:
    expiry: pd.Timestamp; label: str; T: float; F: float; fit: SVIFit; forward_method: str; n_clean: int
    @property
    def params(self): return self.fit.params
    def w(self, k): return svi_w(k, self.params)
    def iv_at_strike(self, K): return np.sqrt(np.maximum(self.w(np.log(np.asarray(K, float) / self.F)), 1e-12) / self.T)


@dataclass
class VolSurface:
    slices: list; spot: float; rate: float
    checks: dict = field(default_factory=dict); rejections: dict = field(default_factory=dict)

    def _carry(self, T): return np.interp(T, [s.T for s in self.slices], [np.log(s.F / self.spot) / s.T for s in self.slices])

    def forward(self, T: float) -> float: return float(self.spot * np.exp(self._carry(T) * T))

    def iv(self, K, T: float):
        """Implied vol at strike(s) K and expiry T (years).  Outside the fitted expiry range the nearest slice is scaled flat in vol (extrapolation)."""
        Ts = np.array([s.T for s in self.slices]); F = self.forward(T); k = np.log(np.asarray(K, float) / F)
        if T <= Ts[0] or T >= Ts[-1]:
            s = self.slices[0] if T <= Ts[0] else self.slices[-1]; w = s.w(k) * T / s.T
        else:
            ws = np.array([s.w(k) for s in self.slices]); w = np.array([np.interp(T, Ts, ws[:, j]) for j in range(ws.shape[1])]) if ws.ndim == 2 else float(np.interp(T, Ts, ws))
        return np.sqrt(np.maximum(w, 1e-12) / T)

    def atm_vol(self, T: float) -> float:
        """At-the-money-forward implied vol at expiry T (years)."""
        return float(self.iv(self.forward(T), T))


def _fit_one(args):
    k, w, T, wt, n_starts, seed, pen = args; return fit_svi(k, w, T, wt, n_starts, seed, pen)


def build_surface(snap, spec: MarketSpec, rate: float | None = None, fallback_div_yield: float | None = None) -> tuple[VolSurface, pd.DataFrame]:
    """Returns (surface, annotated quote table).  Raises InsufficientDataError if no expiry could be fitted."""
    from ..data.schema import validate_chain, add_time_to_expiry
    r = spec.require_rate() if rate is None else rate
    q = add_time_to_expiry(validate_chain(snap.quotes), snap.snapshot_time, spec.tz, spec.close_time)
    d = clean_chain(q, snap.spot, spec.cleaning)                                                    # pass 1: quote quality
    fwd = estimate_forwards(d, snap.spot, r, fallback_div_yield=fallback_div_yield)
    d = clean_chain(q, snap.spot, spec.cleaning, {e: f.forward for e, f in fwd.items()})            # pass 2: moneyness band, now that forwards exist
    fwd = estimate_forwards(d, snap.spot, r, fallback_div_yield=fallback_div_yield)
    d["F"] = d["expiry"].map({e: f.forward for e, f in fwd.items()})
    otm = d["keep"] & d["F"].notna() & (((d["strike"] < d["F"]) & (d["cp"] == -1)) | ((d["strike"] >= d["F"]) & (d["cp"] == 1)))      # out-of-the-money side only
    d["iv"] = np.nan; d.loc[otm, "iv"] = implied_vol_black76(d.loc[otm, "mid"], d.loc[otm, "F"], d.loc[otm, "strike"], d.loc[otm, "T"], r, d.loc[otm, "cp"])
    d["k"] = np.log(d["strike"] / d["F"]); d["w"] = d["iv"] ** 2 * d["T"]; d["vega"] = np.nan
    ok = d["iv"].notna(); d.loc[ok, "vega"] = black76_vega(d.loc[ok, "F"], d.loc[ok, "strike"], d.loc[ok, "T"], r, d.loc[ok, "iv"])
    tasks = []
    for exp, g in d[ok].groupby("expiry"):
        if len(g) < spec.svi.min_points: log.warning("expiry %s skipped: only %d clean implied-vol points", exp.date(), len(g)); continue
        tasks.append((exp, g, (g["k"].values, g["w"].values, float(g["T"].iloc[0]), np.sqrt(g["vega"] / g["vega"].max()).values, spec.svi.n_starts, spec.svi.seed, spec.svi.butterfly_penalty)))
    if spec.svi.n_jobs > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=spec.svi.n_jobs) as ex: fits = list(ex.map(_fit_one, [t[2] for t in tasks]))        # expiries are independent: order is preserved
    else: fits = [_fit_one(t[2]) for t in tasks]
    slices = [SVISlice(exp, f"{exp.date()}", float(g["T"].iloc[0]), float(g["F"].iloc[0]), fit, fwd[exp].method, len(g)) for (exp, g, _), fit in zip(tasks, fits)]
    if not slices: raise InsufficientDataError("no expiry had enough clean quotes to fit a smile; see the rejection summary")
    slices.sort(key=lambda s: s.T)
    surf = VolSurface(slices, snap.spot, r, rejections=rejection_summary(d).to_dict())
    surf.checks = {"butterfly": {s.label: butterfly_check(s.params, s.F, s.T, r) for s in slices}, "calendar": calendar_check(slices),
                   "forwards": {str(e.date()): vars(f) for e, f in fwd.items()}}
    return surf, d
