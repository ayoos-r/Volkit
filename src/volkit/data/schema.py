"""The standard option-chain schema every provider must produce, and the validation that enforces it.

Required columns: expiry (date), strike, cp (+1 call / -1 put), bid, ask.  Optional: last, volume, open_interest."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np, pandas as pd
from zoneinfo import ZoneInfo
from ..exceptions import DataError

REQUIRED = ["expiry", "strike", "cp", "bid", "ask"]
OPTIONAL = ["last", "volume", "open_interest"]


@dataclass
class ChainSnapshot:
    quotes: pd.DataFrame
    spot: float
    snapshot_time: pd.Timestamp            # timezone-aware, UTC
    symbol: str
    source: str
    meta: dict = field(default_factory=dict)


def validate_chain(df: pd.DataFrame) -> pd.DataFrame:
    """Return a normalised copy of `df` or raise DataError listing everything that is wrong."""
    if df is None or len(df) == 0: raise DataError("empty option chain")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing: raise DataError(f"option chain is missing required columns: {missing}")
    d = df.copy(); problems = []
    d["expiry"] = pd.to_datetime(d["expiry"], errors="coerce").dt.tz_localize(None).dt.normalize()
    for c in ("strike", "bid", "ask", *[c for c in OPTIONAL if c in d.columns]): d[c] = pd.to_numeric(d[c], errors="coerce")
    d["cp"] = pd.to_numeric(d["cp"], errors="coerce")
    if d["expiry"].isna().any(): problems.append(f"{int(d['expiry'].isna().sum())} unparseable expiry dates")
    if not d["cp"].isin([-1, 1]).all(): problems.append("cp must be +1 (call) or -1 (put)")
    if (d["strike"] <= 0).any() or d["strike"].isna().any(): problems.append("non-positive or missing strikes")
    if problems: raise DataError("invalid option chain: " + "; ".join(problems))
    d["cp"] = d["cp"].astype(int)
    d = d.drop_duplicates(subset=["expiry", "strike", "cp"], keep="last").sort_values(["expiry", "strike", "cp"]).reset_index(drop=True)
    return d


def add_time_to_expiry(quotes: pd.DataFrame, snapshot_time: pd.Timestamp, tz: str, close_time: str) -> pd.DataFrame:
    """Add `T` (years, ACT/365) and `days` to expiry, measured from the snapshot to the exchange close on the expiry date."""
    zone = ZoneInfo(tz); hh, mm = (int(x) for x in close_time.split(":")); snap = pd.Timestamp(snapshot_time)
    if snap.tzinfo is None: raise DataError("snapshot_time must be timezone-aware")
    exp_dt = [pd.Timestamp(year=e.year, month=e.month, day=e.day, hour=hh, minute=mm, tz=zone).tz_convert("UTC") for e in quotes["expiry"]]
    secs = np.array([(e - snap.tz_convert("UTC")).total_seconds() for e in exp_dt])
    out = quotes.copy(); out["days"] = secs / 86400.0; out["T"] = secs / (365.0 * 86400.0)
    return out
