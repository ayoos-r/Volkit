"""Quote cleaning with an audit trail: every dropped quote carries a reason code."""
from __future__ import annotations
import numpy as np, pandas as pd
from ..config import CleaningConfig


def clean_chain(q: pd.DataFrame, spot: float, cfg: CleaningConfig, forward_by_expiry: dict | None = None) -> pd.DataFrame:
    """Adds columns `mid`, `reject_reason` ('' = kept) and `keep`.  Needs columns bid, ask, strike, days.  The moneyness rule is applied only when
    forwards are supplied (it is applied in a second pass once forwards are known)."""
    d = q.copy(); d["mid"] = (d["bid"] + d["ask"]) / 2.0; reason = pd.Series("", index=d.index, dtype=object)
    def flag(mask, code):
        nonlocal reason; m = mask & (reason == ""); reason = reason.where(~m, code)
    flag(~(np.isfinite(d["bid"]) & np.isfinite(d["ask"])), "missing_quote")
    flag(d["ask"] < d["bid"], "crossed_market")
    if cfg.require_two_sided: flag(~(d["bid"] > 0), "no_bid")
    flag(d["mid"] < cfg.min_mid_frac_of_spot * spot, "mid_too_small")
    flag((d["ask"] - d["bid"]) / d["mid"].where(d["mid"] > 0) > cfg.max_rel_spread, "spread_too_wide")
    if cfg.min_open_interest > 0 and "open_interest" in d.columns and d["open_interest"].fillna(0).gt(0).any():          # skipped when the feed carries no open-interest data at all
        oi = d["open_interest"].fillna(0); vol = d["volume"].fillna(0) if "volume" in d.columns else 0 * oi; flag((oi < cfg.min_open_interest) & (vol <= 0), "illiquid")
    flag(d["days"] < cfg.min_days_to_expiry, "expiry_too_near"); flag(d["days"] > cfg.max_days_to_expiry, "expiry_too_far")
    if forward_by_expiry:
        F = d["expiry"].map(forward_by_expiry); flag(F.notna() & (np.abs(np.log(d["strike"] / F)) > cfg.max_abs_log_moneyness), "outside_moneyness_band")
    d["reject_reason"] = reason; d["keep"] = reason == ""
    return d


def rejection_summary(d: pd.DataFrame) -> pd.Series:
    return d.loc[~d["keep"], "reject_reason"].value_counts()
