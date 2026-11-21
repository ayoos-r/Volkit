"""The multi-year research run: forecast race with honest uncertainty, does implied vol add information, straddle selling with a haircut grid and exact
break-even, and the leak test.  Everything an interviewer might ask 'how do you know?' about is checked here."""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np, pandas as pd
from ..calendar import Calendar
from .. import vol, backtest
from ._io import write_json
log = logging.getLogger(__name__)


def run_research(df: pd.DataFrame, cal: Calendar, out_dir: str | Path | None = None, label: str = "", haircuts=(1.0, 0.95, 0.90, 0.85), seed: int = 0, leak_test: bool = True,
                 var_alphas=(0.05, 0.01), var_dist: str = "normal", var_df: float = 6) -> dict:
    """`df` is the output of prepare_history (columns ret, iv, rv_fwd).  Returns a dict report; writes JSON/CSV if `out_dir` is given."""
    r, iv, rv = df["ret"].values, df["iv"].values, df["rv_fwd"].values; rng = np.random.default_rng(seed)
    g = vol.gjr_forecast(r, cal); har, har_coef = vol.har_forecast(r, cal); harx, harx_coef = vol.har_forecast(r, cal, iv=iv)
    F = {"GJR-GARCH": g.values, "HAR-RV": har, "HAR-RV + IV": harx, "EWMA 0.94": vol.ewma_forecast(r, cal), "long-run constant": vol.constant_forecast(r, cal),
         "implied vol (raw)": iv, "implied vol (debiased)": vol.debiased_iv(iv, rv, cal)}
    idx, L = vol.exam_losses(rv, F, cal); rows = []
    for k in F:
        if k == "GJR-GARCH": continue
        dd = L[k] - L["GJR-GARCH"]; bm = dd[vol.block_indices(len(dd), 63, 2000, rng)].mean(1)
        rows.append({"rival": k, "mean_qlike": float(L[k].mean()), "gap_vs_gjr": float(dd.mean()), "range_low": float(np.percentile(bm, 5)), "range_high": float(np.percentile(bm, 95)),
                     "dm_p": vol.dm_test(L["GJR-GARCH"], L[k], cal.horizon)[1]})
    race = pd.DataFrame(rows).set_index("rival")
    kup = vol.var_backtest(r, F, idx, cal, var_alphas, var_dist, var_df)                                  # Kupiec coverage of each forecast used as a one-day VaR
    dd = L["HAR-RV"] - L["HAR-RV + IV"]; bm = dd[vol.block_indices(len(dd), 63, 2000, rng)].mean(1)
    iv_info = {"har_minus_har_plus_iv": float(dd.mean()), "range_low": float(np.percentile(bm, 5)), "range_high": float(np.percentile(bm, 95)), "dm_p": vol.dm_test(L["HAR-RV"], L["HAR-RV + IV"], cal.horizon)[1],
               "last_refit_weights": dict(zip(["const", "yesterday", "5 days", "22 days", "implied variance"], [float(x) for x in harx_coef[-1]])), "positive_means": "implied vol helps"}
    ts, prem, pay = backtest.straddle_legs(r, iv, cal); zg = backtest.rolling_z(iv - g.values); zh = backtest.rolling_z(iv - har)
    masks = {"always sell": np.ones(len(ts), bool), "honest timing (GJR signal)": backtest.sell_mask(zg[ts]), "honest timing (HAR signal)": backtest.sell_mask(zh[ts])}
    bi = vol.block_indices(len(ts), 6, 2000, rng); shp = lambda x: x[bi].mean(1) / np.where(x[bi].std(1) == 0, np.nan, x[bi].std(1)) * np.sqrt(12); grid = []
    for h in haircuts:
        base = backtest.monthly_pnl(prem, pay, h, masks["always sell"])
        for name, mk in masks.items():
            p = backtest.monthly_pnl(prem, pay, h, mk); S = shp(p); diff = None if name == "always sell" else (S - shp(base))
            grid.append({"haircut": h, "strategy": name, "trades": int(mk.sum()), "avg_pnl_pct_per_month": float(p.mean()), "sharpe": backtest.sharpe(p), "sharpe_low": float(np.nanpercentile(S, 5)), "sharpe_high": float(np.nanpercentile(S, 95)),
                         "minus_always": None if diff is None else backtest.sharpe(p) - backtest.sharpe(base), "minus_always_low": None if diff is None else float(np.nanpercentile(diff, 5)), "minus_always_high": None if diff is None else float(np.nanpercentile(diff, 95))})
    grid = pd.DataFrame(grid); leak = None
    if leak_test:
        data = df[["ret", "iv"]].reset_index(drop=True); days = [int(x) for x in np.linspace(700, len(data) - 60, 3)]
        honest = lambda d: backtest.rolling_z(d["iv"].values - vol.gjr_forecast(d["ret"].values, cal).values); leaky = lambda d: backtest.rolling_z(d["iv"].values - vol.rv_forward(d["ret"].values, cal))
        t_h, t_l = backtest.truncation_test(honest, data, days), backtest.truncation_test(leaky, data, days)
        leak = {"honest_signal_identical": bool(t_h["identical"].all()), "leaky_signal_identical": bool(t_l["identical"].all()), "days_tested": days}
    report = {"label": label, "calendar": {"trading_days_per_year": cal.dpy, "horizon_days": cal.horizon}, "exam_days": int(len(idx)), "gjr_mean_qlike": float(L["GJR-GARCH"].mean()),
              "gjr_fits": g.n_fits, "gjr_integrated_fallbacks": g.n_integrated, "forecast_race": race.reset_index().to_dict(orient="records"), "kupiec": {"distribution": var_dist, "df": var_df if var_dist == "t" else None, "alphas": list(var_alphas), "results": kup.to_dict(orient="records"),
                        "note": "Month-average vol used as a one-day VaR scale, zero mean. Tests the exceedance COUNT only (not clustering). Implied vol is expected to be conservative."},
              "implied_vol_information": iv_info,
              "ex_post_premium_vol_pts": float((iv[idx] - rv[idx]).mean() * 100), "straddle": {"monthly_trades": int(len(ts)), "premium_pct_of_spot_at_haircut_1": float(prem.mean() * 100), "avg_payout_pct_of_spot": float(pay.mean() * 100),
              "breakeven_haircut": backtest.breakeven_haircut(prem, pay), "grid": grid.to_dict(orient="records"), "not_modelled": "costs, margin, spreads, hedging, interest-rate drift"}, "leak_test": leak,
              "reading_rules": "gap_vs_gjr > 0 means GJR is better. A rival is only 'different' if its range excludes 0 AND dm_p < 0.05; the corrected DM test still falsely rejects ~9% of the time at a nominal 5%. Kupiec: p < 0.05 means the exceedance rate differs from the tail level."}
    if out_dir is not None:
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); stem = (label or "research").replace(" ", "_"); write_json(report, out / f"{stem}_research.json")
        race.to_csv(out / f"{stem}_forecast_race.csv"); kup.to_csv(out / f"{stem}_kupiec.csv", index=False); grid.to_csv(out / f"{stem}_haircut_grid.csv", index=False)
    return report
