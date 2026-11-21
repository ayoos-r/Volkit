"""One option-chain snapshot -> cleaned quotes -> forwards -> implied vols -> SVI surface -> arbitrage checks -> report (+ optional forecast comparison)."""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np, pandas as pd
from ..config import MarketSpec
from ..surface import build_surface
from ..data.store import snapshot_stem
from ._io import write_json
log = logging.getLogger(__name__)
GRID_K = np.linspace(-0.2, 0.2, 9)


def run_snapshot(snap, spec: MarketSpec, out_dir: str | Path | None = None, history=None, rate: float | None = None, fallback_div_yield: float | None = None,
                 plots: bool = False) -> dict:
    """`history` (optional) is the (frame, Calendar) pair from prepare_history: it adds a one-snapshot comparison of the surface's 30-day at-the-money
    vol with model forecasts of the next month's realised vol.  That comparison is ONE data point, not evidence about the variance premium."""
    surf, d = build_surface(snap, spec, rate, fallback_div_yield); warnings = []
    if spec.exercise == "american": warnings.append("American-style options: priced here as European (Black-76). Early exercise is ignored, which biases forwards from put-call parity and the "
                                                    "prices of in-the-money options. Only out-of-the-money quotes are used for the smile, which limits but does not remove the effect.")
    if any(s.forward_method != "parity" for s in surf.slices): warnings.append("some expiries use a cost-of-carry forward (too few call/put pairs for parity)")
    if (d["bid"] <= 0).mean() > 0.5: warnings.append("more than half of all bids are zero: the market may be closed or the quotes stale; run during trading hours")
    T30 = 30 / 365.0; Ts = [s.T for s in surf.slices]
    if T30 < Ts[0] - 2 / 365.0 or T30 > Ts[-1] + 2 / 365.0: warnings.append(f"30-day point lies outside the fitted expiries ({Ts[0]*365:.0f} to {Ts[-1]*365:.0f} days): extrapolated")
    report = {"market": spec.name, "symbol": snap.symbol, "source": snap.source, "snapshot_time": snap.snapshot_time, "spot": snap.spot, "rate": surf.rate, "exercise_style": spec.exercise,
              "quotes_total": len(d), "quotes_kept": int(d["keep"].sum()), "rejections": surf.rejections, "atm_vol_30d": surf.atm_vol(T30), "forward_30d": surf.forward(T30),
              "slices": [{"expiry": s.label, "days": s.T * 365, "forward": s.F, "forward_method": s.forward_method, "n_points": s.n_clean, "svi_params_DO_NOT_COMPARE_ACROSS_SNAPSHOTS": s.params,
                          "rmse_vol_pts": s.fit.rmse_vol_pts, "g_min": s.fit.g_min, "restarts_good": f"{s.fit.n_starts_good}/{s.fit.n_starts}",
                          "implied_vol_grid": {"log_moneyness": GRID_K, "iv": np.sqrt(np.maximum(s.w(GRID_K), 1e-12) / s.T)}} for s in surf.slices],
              "butterfly": surf.checks["butterfly"], "calendar": surf.checks["calendar"], "warnings": warnings}
    if history is not None:
        from ..vol import gjr_forecast, har_forecast
        h, cal = history; f_g = float(gjr_forecast(h["ret"].values, cal).values[-1]); f_h = float(har_forecast(h["ret"].values, cal)[0][-1]); iv30 = report["atm_vol_30d"]
        report["forecast_comparison"] = {"history_last_date": str(h.index[-1].date()), "gjr_garch_forecast": f_g, "har_rv_forecast": f_h, "gap_vs_gjr_vol_pts": (iv30 - f_g) * 100, "gap_vs_har_vol_pts": (iv30 - f_h) * 100,
                                         "note": "A single snapshot. It says nothing by itself about whether a variance premium exists or is tradeable."}
    if out_dir is not None:
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); stem = f"{spec.name}_{snapshot_stem(snap)}"
        write_json(report, out / f"{stem}_report.json"); d.drop(columns=[c for c in d.columns if c.startswith("true_")]).to_csv(out / f"{stem}_quotes.csv", index=False)
        pd.DataFrame([{"expiry": s["expiry"], "log_moneyness": k, "iv": v} for s in report["slices"] for k, v in zip(s["implied_vol_grid"]["log_moneyness"], s["implied_vol_grid"]["iv"])]).to_csv(out / f"{stem}_surface_grid.csv", index=False)
        if plots:
            from .plots import plot_smiles; plot_smiles(surf, d, out / f"{stem}_smiles.png")
        report["files_prefix"] = str(out / stem)
    report["_surface"] = surf; report["_quotes"] = d                                       # underscore keys are for in-process use (charts) and never written to JSON
    return report
