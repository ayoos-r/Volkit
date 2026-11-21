"""Trading-calendar settings that are DERIVED from the data, not hard-coded.

`dpy` is trading days per year; `horizon` is the option horizon in trading days, i.e. about 30 calendar days, which is what the
VIX and India VIX measure.  An explicit object replaces the global mutable state used in the research notebooks."""
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
from .exceptions import DataError


@dataclass(frozen=True)
class Calendar:
    dpy: int = 252
    horizon: int = 21

    def __post_init__(self):
        if not (150 <= self.dpy <= 366): raise DataError(f"trading days per year looks wrong: {self.dpy}")
        if not (5 <= self.horizon <= 63): raise DataError(f"horizon in trading days looks wrong: {self.horizon}")

    @classmethod
    def from_trading_days(cls, dpy: int, horizon: int | None = None) -> "Calendar":
        return cls(int(dpy), int(horizon) if horizon else int(round(30 * dpy / 365.25)))

    @classmethod
    def from_index(cls, index: pd.DatetimeIndex) -> "Calendar":
        """Infer the calendar from observed dates (needs at least about a year of data)."""
        if len(index) < 250: raise DataError("need at least ~250 dated rows to infer a trading calendar")
        years = (index[-1] - index[0]).days / 365.25
        return cls.from_trading_days(int(round(len(index) / years)))
