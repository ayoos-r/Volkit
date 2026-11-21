"""Daily variance estimators from open/high/low/close.  The pure range estimators only see open-to-close, so the squared overnight gap is
added to make full-day estimates comparable with close-to-close."""
from __future__ import annotations
import numpy as np, pandas as pd
LN2 = np.log(2.0)


def daily_variance_proxies(d: pd.DataFrame) -> pd.DataFrame:
    """`d` needs open, high, low, close.  Returns per-day variances (NOT annualised)."""
    o, h, l, c = (d[k].values.astype(float) for k in ("open", "high", "low", "close")); cp = np.concatenate([[np.nan], c[:-1]])
    on2 = np.log(o / cp) ** 2; hl = np.log(h / l); co = np.log(c / o)
    P = pd.DataFrame({"close-to-close": np.log(c / cp) ** 2, "Parkinson": hl**2 / (4 * LN2), "Garman-Klass": 0.5 * hl**2 - (2 * LN2 - 1) * co**2,
                      "Rogers-Satchell": np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o), "overnight gap": on2}, index=d.index)
    for k in ("Parkinson", "Garman-Klass", "Rogers-Satchell"): P[k + " + overnight"] = P[k] + on2
    return P
