"""Daily index history (price, optional OHLC, implied-vol index) for forecasting and backtests, with data checks and a data-derived calendar."""
from __future__ import annotations
import logging
import numpy as np, pandas as pd
from ..calendar import Calendar
from ..config import MarketSpec
from ..exceptions import DataError, ProviderError
from ..vol.forecast import rv_forward
log = logging.getLogger(__name__)


def load_csv_history(price_csv: str, iv_csv: str | None = None) -> pd.DataFrame:
    """CSV with columns date, close (+ optional open/high/low, iv) -- or a price file plus a separate iv file (date, iv)."""
    try: p = pd.read_csv(price_csv)
    except OSError as e: raise DataError(f"cannot read {price_csv}: {e}") from e
    p.columns = [c.strip().lower() for c in p.columns]
    if "date" not in p.columns or "close" not in p.columns: raise DataError("price CSV needs columns: date, close")
    p["date"] = pd.to_datetime(p["date"]); p = p.set_index("date").sort_index()
    if iv_csv:
        v = pd.read_csv(iv_csv); v.columns = [c.strip().lower() for c in v.columns]
        if "date" not in v.columns or "iv" not in v.columns: raise DataError("iv CSV needs columns: date, iv")
        v["date"] = pd.to_datetime(v["date"]); p = p.join(v.set_index("date").sort_index()[["iv"]], how="inner")
    if "iv" not in p.columns: raise DataError("no implied-vol column: supply an iv column or an iv CSV")
    return p


def load_yahoo_history(spec: MarketSpec, start: str = "2009-01-01", yf_module=None) -> pd.DataFrame:
    if yf_module is None:
        try: import yfinance as yf_module
        except ImportError as e: raise ProviderError("yfinance is not installed: pip install 'volkit[yahoo]'  (or use the CSV route)") from e
    def grab(tk):
        h = yf_module.Ticker(tk).history(start=start, auto_adjust=False)
        if h is None or len(h) == 0: raise ProviderError(f"no data returned for {tk}")
        h = h.copy(); h.index = pd.to_datetime(h.index).tz_localize(None).normalize(); return h[~h.index.duplicated()]
    px, vi = grab(spec.history_ticker), grab(spec.vol_index_ticker)
    out = px[[c for c in ("Open", "High", "Low", "Close") if c in px.columns]].copy(); out.columns = [c.lower() for c in out.columns]; out["iv"] = vi["Close"]; return out.sort_index()


def prepare_history(raw: pd.DataFrame, calendar: Calendar | None = None) -> tuple[pd.DataFrame, Calendar, dict]:
    """Clean, validate and annotate.  Returns (frame with ret, iv (decimal), rv_fwd), the Calendar used, and a dict of data checks."""
    d = raw.copy(); n0 = len(d)
    for c in ("close", "iv"):
        if c not in d.columns: raise DataError(f"history needs a {c!r} column")
    d = d.dropna(subset=["close", "iv"]); d = d[(d["close"] > 0) & (d["iv"] > 0)]
    ohlc = all(c in d.columns for c in ("open", "high", "low")); n_bad = 0
    if ohlc:
        bad = ~((d["high"] >= d[["open", "close", "low"]].max(axis=1) - 1e-9) & (d["low"] <= d[["open", "close", "high"]].min(axis=1) + 1e-9)); n_bad = int(bad.sum()); d = d[~bad]
    iv = d["iv"].astype(float)
    if iv.median() > 2: log.info("implied vol looks like percent (median %.1f): dividing by 100", iv.median()); d["iv"] = iv / 100
    d["ret"] = np.log(d["close"]).diff(); d = d.dropna(subset=["ret"]).copy()
    cal = calendar or Calendar.from_index(d.index); d["rv_fwd"] = rv_forward(d["ret"].values, cal)
    gaps = pd.Series(d.index).diff().dt.days.dropna(); ivchg = np.log(d["iv"]).diff().dropna()
    checks = {"rows_kept": len(d), "rows_dropped": n0 - len(d), "first_date": str(d.index[0].date()), "last_date": str(d.index[-1].date()), "years": round((d.index[-1] - d.index[0]).days / 365.25, 1),
              "trading_days_per_year": cal.dpy, "horizon_days": cal.horizon, "biggest_1day_move_pct": round(float(d["ret"].abs().max()) * 100, 1),
              "iv_min_pct": round(float(d["iv"].min()) * 100, 1), "iv_max_pct": round(float(d["iv"].max()) * 100, 1), "iv_median_pct": round(float(d["iv"].median()) * 100, 1),
              "iv_unchanged_share_pct": round(100 * float((ivchg == 0).mean()), 1), "iv_jumps_over_25pct": int((ivchg.abs() > 0.25).sum()), "gaps_over_5_days": int((gaps > 5).sum()),
              "ohlc_rows_invalid_dropped": n_bad if ohlc else None}
    if ohlc:
        cp = d["close"].shift(1); checks["zero_range_days_pct"] = round(100 * float((d["high"] == d["low"]).mean()), 2); checks["open_equals_prev_close_pct"] = round(100 * float((np.abs(d["open"] / cp - 1) < 1e-9).mean()), 2)
    warnings = []
    if len(d) < 1200: warnings.append("fewer than ~1200 days: walk-forward results will be short and noisy")
    if checks["iv_unchanged_share_pct"] > 3: warnings.append("many days with an unchanged IV value: possible stale data")
    if ohlc and checks["open_equals_prev_close_pct"] > 20: warnings.append("the open often equals the previous close: overnight gaps would be understated")
    checks["warnings"] = warnings
    for w in warnings: log.warning(w)
    return d, cal, checks
