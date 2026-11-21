"""Streamlit front end for volkit.   Start it with  `volkit app`  (or  `streamlit run src/volkit/app.py`).

Three research views on index history (forecast race, Kupiec coverage, straddle selling) and one option-surface view for a single chain.
Everything here calls the same library code as the command line; nothing is re-implemented.  Demo data are SYNTHETIC and labelled as such.
Not investment advice: the straddle numbers exclude costs, margin, spreads and hedging."""
from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from volkit import viz
from volkit.calendar import Calendar
from volkit.config import get_market
from volkit.data.history import load_csv_history, load_yahoo_history, prepare_history
from volkit.data.providers import CsvChainProvider, SyntheticChainProvider
from volkit.data.synthetic_history import as_price_history, simulate_history
from volkit.exceptions import VolkitError
from volkit.pipeline import run_research, run_snapshot
from volkit.pipeline._io import to_jsonable

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "examples" / "config.toml"          # project-root example config; edit it or point the app at your own
HAIRCUTS = (1.0, 0.95, 0.90, 0.85)
ALPHA_CHOICES = (0.10, 0.05, 0.025, 0.01)
SOURCES = ("Synthetic demo", "Yahoo Finance", "CSV files")


# --------------------------------------------------------------------------------------------------------------------------------------------
# Pure helpers (no Streamlit calls): these build the tables the views show, so they can be tested on their own.
# --------------------------------------------------------------------------------------------------------------------------------------------
def race_frame(report: dict) -> pd.DataFrame:
    """Forecast race against GJR-GARCH with the project's strict rule: the bootstrap range excludes zero AND the DM p-value is below 0.05."""
    rows = []
    for r in report["forecast_race"]:
        distinct = (r["range_low"] > 0 or r["range_high"] < 0) and r["dm_p"] < 0.05
        verdict = "not distinguishable" if not distinct else ("GJR better" if r["gap_vs_gjr"] > 0 else "rival better")
        rows.append({"rival": r["rival"], "mean QLIKE": r["mean_qlike"], "gap vs GJR": r["gap_vs_gjr"], "range low": r["range_low"], "range high": r["range_high"],
                     "DM p": r["dm_p"], "verdict": verdict})
    return pd.DataFrame(rows)


def kupiec_frame(report: dict, alpha: float) -> pd.DataFrame:
    rows = [r for r in report["kupiec"]["results"] if abs(r["alpha"] - alpha) < 1e-12]
    out = pd.DataFrame(rows)
    if out.empty: return out
    return pd.DataFrame({"forecaster": out["forecaster"], "days": out["n_obs"], "exceedances": out["exceedances"], "expected": out["expected_exceedances"].round(1),
                         "hit rate (%)": out["hit_rate"] * 100, "expected rate (%)": alpha * 100, "LR": out["lr_pof"], "p-value": out["p_value"], "verdict": out["verdict"]})


def straddle_frame(report: dict, haircut: float) -> pd.DataFrame:
    g = pd.DataFrame(report["straddle"]["grid"]); g = g[np.isclose(g["haircut"], haircut)]
    return g[["strategy", "trades", "avg_pnl_pct_per_month", "sharpe", "sharpe_low", "sharpe_high"]].rename(
        columns={"avg_pnl_pct_per_month": "avg P&L (% of spot / month)", "sharpe_low": "Sharpe 5%", "sharpe_high": "Sharpe 95%"}).reset_index(drop=True)


def sharpe_by_haircut(report: dict) -> pd.DataFrame:
    g = pd.DataFrame(report["straddle"]["grid"]); return g.pivot(index="haircut", columns="strategy", values="sharpe").sort_index()


def smile_frame(report: dict) -> pd.DataFrame:
    """One column per expiry, indexed by log-moneyness, in implied-vol percent."""
    cols = {s["expiry"] + f" ({s['days']:.0f}d)": pd.Series(np.asarray(s["implied_vol_grid"]["iv"]) * 100, index=np.round(s["implied_vol_grid"]["log_moneyness"], 3)) for s in report["slices"]}
    return pd.DataFrame(cols)


def config_rate(path: str, market: str) -> tuple[float | None, str | None]:
    """(rate, error) for `market` from a TOML config; exactly one of the two is None.  No Streamlit calls, so it can be tested."""
    try: r = get_market(market, path or None).rate
    except VolkitError as e: return None, str(e)
    return (r, None) if r is not None else (None, f"no rate set for {market} in {path or 'the config'} (add `rate = 0.04` under [markets.{market}])")


def snapshot_files(snap) -> tuple[str, str]:
    """(chain CSV text, sidecar JSON text) in exactly the format the 'Upload CSV + meta JSON' option and CsvChainProvider read, so a chain captured
    during market hours can be replayed at any time.  Same fields as data.store.save_snapshot."""
    meta = {"spot": snap.spot, "snapshot_time": pd.Timestamp(snap.snapshot_time).isoformat(), "symbol": snap.symbol, "source": snap.source,
            **{k: v for k, v in snap.meta.items() if isinstance(v, (str, int, float, bool)) and k not in ("spot", "snapshot_time", "symbol", "source")}}
    return snap.quotes.to_csv(index=False), json.dumps(meta, indent=2)


def show_plotly(fig) -> None:
    """st.plotly_chart across Streamlit versions (newer ones prefer width="stretch", older ones only know use_container_width)."""
    try: st.plotly_chart(fig, width="stretch")
    except TypeError: st.plotly_chart(fig, use_container_width=True)


def style_verdicts(df: pd.DataFrame, column: str = "verdict"):
    """Soft red for rejections, soft green for passes; text stays readable on the light theme."""
    def tint(v):
        v = str(v)
        if v.startswith("reject") or v in ("GJR better", "rival better"): return "background-color: #F6DEDA; color: #5A1F18"
        if v in ("pass", "not distinguishable"): return "background-color: #DCEBE3; color: #17402B"
        return ""
    sty = df.style; mapper = getattr(sty, "map", None) or sty.applymap
    return mapper(tint, subset=[column])


def report_json(report: dict) -> str:
    return json.dumps(to_jsonable({k: v for k, v in report.items() if not k.startswith("_")}), indent=2)


# --------------------------------------------------------------------------------------------------------------------------------------------
# Cached heavy steps
# --------------------------------------------------------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=3600)
def load_history(source: str, market: str, seed: int, start: str, price_bytes: bytes | None, iv_bytes: bytes | None, cal_override: tuple | None):
    cal = Calendar.from_trading_days(*cal_override) if cal_override else None
    if source == "Synthetic demo":
        cal = cal or Calendar(252, 21); raw = as_price_history(simulate_history(cal, seed=seed))
    elif source == "Yahoo Finance":
        raw = load_yahoo_history(get_market(market), start)
    else:
        raw = load_csv_history(io.BytesIO(price_bytes), io.BytesIO(iv_bytes) if iv_bytes else None)
    d, cal, checks = prepare_history(raw, cal)
    return d, (cal.dpy, cal.horizon), checks


@st.cache_data(show_spinner=False)
def run_research_cached(d: pd.DataFrame, dpy: int, horizon: int, label: str, leak: bool, alphas: tuple, dist: str, df_t: float):
    return run_research(d, Calendar(dpy, horizon), None, label, leak_test=leak, var_alphas=alphas, var_dist=dist, var_df=df_t)


def fetch_snapshot(source: str, market: str, csv_file, meta_file):
    if source == "Synthetic demo": return SyntheticChainProvider(seed=3, days=(14, 30, 45, 60, 91, 120, 182, 270, 365), strike_step_frac=0.0125).fetch()      # denser than the test chain, closer to a real one
    if source.startswith("Upload"):
        if csv_file is None or meta_file is None: raise VolkitError("upload both the chain CSV and its .meta.json sidecar (spot, snapshot_time, symbol)")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "chain"; base.with_suffix(".csv").write_bytes(csv_file.getvalue()); (Path(tmp) / "chain.meta.json").write_bytes(meta_file.getvalue())
            return CsvChainProvider(base).fetch(market)
    if market == "SPY":
        from volkit.data.providers.yahoo_options import YahooChainProvider; return YahooChainProvider().fetch("SPY")
    from volkit.data.providers.nse_options import NseChainProvider; return NseChainProvider().fetch("NIFTY")


# --------------------------------------------------------------------------------------------------------------------------------------------
# Views
# --------------------------------------------------------------------------------------------------------------------------------------------
def sidebar_controls() -> dict:
    with st.sidebar:
        st.header("Research run")
        source = st.radio("History", SOURCES)
        market = st.selectbox("Market", ["SPY", "NIFTY"], help="Picks the Yahoo tickers (^GSPC + ^VIX or ^NSEI + ^INDIAVIX). Ignored for the demo and for CSV files apart from the label.")
        seed, start, price_file, iv_file = 7, "2009-01-01", None, None
        if source == "Synthetic demo": seed = int(st.number_input("Random seed", 0, 10_000, 7))
        elif source == "Yahoo Finance": start = st.text_input("Start date", "2009-01-01")
        else:
            price_file = st.file_uploader("Price CSV (date, close; optional open/high/low, iv)", type="csv")
            iv_file = st.file_uploader("Implied-vol CSV (date, iv), if not in the price file", type="csv")
        st.subheader("Kupiec test")
        alphas = tuple(st.multiselect("VaR tail levels", ALPHA_CHOICES, default=[0.05, 0.01], format_func=lambda a: f"{a:.1%}"))
        dist = st.radio("Shock distribution", ["normal", "t"], horizontal=True)
        df_t = float(st.number_input("Student-t degrees of freedom", 3.0, 30.0, 6.0)) if dist == "t" else 6.0
        with st.expander("Advanced"):
            leak = st.checkbox("Run the leak test (slow)", value=False)
            override = st.checkbox("Set the calendar by hand", value=False, help="Only if the inferred trading days per year or horizon look wrong.")
            cal_override = (int(st.number_input("Trading days per year", 150, 366, 252)), int(st.number_input("Horizon in trading days", 5, 63, 21))) if override else None
        run = st.button("Run research", type="primary")
    return dict(source=source, market=market, seed=seed, start=start, price_file=price_file, iv_file=iv_file, alphas=alphas, dist=dist, df_t=df_t, leak=leak,
                cal_override=cal_override, run=run)


def execute_research(c: dict) -> None:
    if not c["alphas"]: st.sidebar.error("choose at least one VaR tail level"); return
    if c["source"] == "CSV files" and c["price_file"] is None: st.sidebar.error("upload a price CSV first"); return
    label = {"Synthetic demo": "demo_synthetic", "Yahoo Finance": c["market"], "CSV files": "csv"}[c["source"]]
    try:
        with st.spinner("Loading and checking the history..."):
            d, (dpy, hz), checks = load_history(c["source"], c["market"], c["seed"], c["start"], c["price_file"].getvalue() if c["price_file"] else None,
                                                c["iv_file"].getvalue() if c["iv_file"] else None, c["cal_override"])
        with st.spinner("Fitting the forecasters and scoring them (this takes a minute or two on real data)..."):
            rep = run_research_cached(d, dpy, hz, label, c["leak"], c["alphas"], c["dist"], c["df_t"])
        st.session_state["research"] = {"report": rep, "checks": checks, "demo": c["source"] == "Synthetic demo", "label": label}
    except VolkitError as e: st.sidebar.error(str(e))
    except Exception as e: st.sidebar.error(f"unexpected {type(e).__name__}: {e}")


def view_forecasts(res: dict) -> None:
    rep, chk = res["report"], res["checks"]
    a, b, c, d = st.columns(4)
    a.metric("Exam days", f"{rep['exam_days']:,}"); b.metric("GJR mean QLIKE", f"{rep['gjr_mean_qlike']:.4f}")
    c.metric("Calendar", f"{rep['calendar']['trading_days_per_year']} d / {rep['calendar']['horizon_days']} d"); d.metric("Ex-post premium (vol pts)", f"{rep['ex_post_premium_vol_pts']:+.2f}")
    st.subheader("Who forecasts next month's volatility best?")
    st.caption("QLIKE loss, lower is better. A positive gap means GJR-GARCH is better. A rival only counts as different if its 90% block-bootstrap range excludes zero and the corrected DM p-value is below 0.05.")
    st.dataframe(style_verdicts(race_frame(rep)), hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ("mean QLIKE", "gap vs GJR", "range low", "range high")} | {"DM p": st.column_config.NumberColumn(format="%.3f")})
    iv = rep["implied_vol_information"]
    st.subheader("Does implied vol add information to HAR-RV?")
    st.write(f"HAR minus HAR+IV loss: **{iv['har_minus_har_plus_iv']:+.4f}** (90% range {iv['range_low']:+.4f} to {iv['range_high']:+.4f}, DM p = {iv['dm_p']:.3f}). Positive means implied vol helps.")
    if rep["leak_test"]:
        lt = rep["leak_test"]; ok = lt["honest_signal_identical"] and not lt["leaky_signal_identical"]
        (st.success if ok else st.error)(f"Leak test: honest signal identical = {lt['honest_signal_identical']}, leaky signal identical = {lt['leaky_signal_identical']} (must be True / False).")
    with st.expander("Data checks"):
        for w in chk.get("warnings", []): st.warning(w)
        st.json({k: v for k, v in chk.items() if k != "warnings"})
    st.download_button("Download full report (JSON)", report_json(rep), file_name=f"{res['label']}_research.json", mime="application/json")


def view_kupiec(res: dict) -> None:
    rep = res["report"]; kp = rep["kupiec"]
    st.subheader("Do the forecasts give the right number of VaR breaches?")
    st.write("Each forecast becomes a one-day Value-at-Risk limit: the tail quantile times the forecast volatility, scaled to a day. A breach is the next day's return falling below it. "
             "The Kupiec test asks whether the breach rate matches the chosen tail level.")
    alpha = st.select_slider("Tail level", options=kp["alphas"], value=kp["alphas"][0], format_func=lambda a: f"{a:.1%}")
    t = kupiec_frame(rep, alpha)
    st.dataframe(style_verdicts(t), hide_index=True, column_config={"hit rate (%)": st.column_config.NumberColumn(format="%.2f"), "expected rate (%)": st.column_config.NumberColumn(format="%.2f"),
                                                                  "LR": st.column_config.NumberColumn(format="%.2f"), "p-value": st.column_config.NumberColumn(format="%.3f")})
    st.bar_chart(t.set_index("forecaster")["hit rate (%)"]); st.caption(f"Bars are observed breach rates; a well-calibrated forecast sits at {alpha * 100:.2f}%.")
    st.info("Read this carefully. The forecasts are month-average volatilities used as a one-day scale, with a zero mean. Implied vol contains a premium, so it is expected to be too "
            "conservative (too few breaches); a rejection there is not the same as a bad volatility forecast. The test counts breaches only, not whether they cluster in crises. "
            f"Shocks: {kp['distribution']}" + (f" (df = {kp['df']:.0f})" if kp.get("df") else "") + ".")
    st.download_button("Download Kupiec table (CSV)", pd.DataFrame(kp["results"]).to_csv(index=False), file_name=f"{res['label']}_kupiec.csv", mime="text/csv")


def view_straddle(res: dict) -> None:
    rep = res["report"]; s = rep["straddle"]
    st.subheader("Selling a monthly at-the-money straddle")
    a, b, c = st.columns(3)
    a.metric("Break-even haircut", f"{s['breakeven_haircut']:.3f}", help="The volatility index can overstate at-the-money implied vol by up to 1 minus this before always-selling loses money (before costs).")
    b.metric("Premium (% of spot)", f"{s['premium_pct_of_spot_at_haircut_1']:.2f}"); c.metric("Average payout (% of spot)", f"{s['avg_payout_pct_of_spot']:.2f}")
    hc = st.select_slider("Haircut applied to the implied vol used for pricing", options=sorted({g["haircut"] for g in s["grid"]}, reverse=True), format_func=lambda h: f"{h:.2f}")
    st.dataframe(straddle_frame(rep, hc), hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("avg P&L (% of spot / month)", "sharpe", "Sharpe 5%", "Sharpe 95%")})
    st.line_chart(sharpe_by_haircut(rep)); st.caption("Sharpe ratio by haircut. Where the Sharpe range includes zero, the result cannot be told from no edge.")
    st.warning("Not modelled: " + s["not_modelled"] + ". This is a research exercise, not a tradeable strategy.")


def surface_charts(rep: dict) -> None:
    """Interactive surface views (needs plotly); falls back to the plain smile chart if plotly is missing."""
    surf, quotes = rep["_surface"], rep.get("_quotes")
    try: viz._go()
    except ImportError as e: st.warning(str(e)); st.line_chart(smile_frame(rep)); return
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1]); x_axis = c1.radio("X axis", viz.X_AXES, horizontal=True); palette = c4.selectbox("Colours", list(viz.PALETTES))
    show_pts = c2.checkbox("Market quotes", value=True); show_veil = c3.checkbox("Show extrapolated region", value=False, help="Faint grey ghost where no quotes exist at that expiry.")
    grid = viz.surface_grid(surf, quotes); pts = viz.market_points(quotes)
    for w in viz.sanity_flags(grid): st.warning(w)
    t3d, tmap, tsm, tden, tterm = st.tabs(["3D surface", "Heatmap", "Smiles", "Implied density", "Term structure"])
    with t3d: show_plotly(viz.surface_figure(grid, pts, x_axis, show_veil, show_pts, palette)); st.caption("Drag to rotate, scroll to zoom, hover for values. Points are cleaned OTM market vols; the surface is the SVI fit, linear in total variance across expiries.")
    with tmap: show_plotly(viz.heatmap_figure(grid, pts if show_pts else None, x_axis, palette)); st.caption("Same surface, readable numbers. Blank areas are outside the quoted strike range at that expiry.")
    with tsm: st.markdown("**Fitted smiles** (implied vol, %, by log-moneyness ln(K/F))"); st.line_chart(smile_frame(rep))
    with tden: show_plotly(viz.density_figure(viz.density_frame(surf, quotes))); st.caption("A well-behaved smile has a density that stays above zero. A dip below the line is butterfly arbitrage.")
    with tterm: show_plotly(viz.term_figure(viz.term_structure(surf)))


def view_surface() -> None:
    st.subheader("Implied-volatility surface from one option chain")
    left, right = st.columns([1, 3])
    with left:
        src = st.radio("Option chain", ["Synthetic demo", "Upload CSV + meta JSON", "Live (Yahoo SPY / NSE NIFTY)"])
        mkt = st.selectbox("Market preset", ["SPY", "NIFTY"], key="surface_market")
        csv_file = meta_file = None
        if src.startswith("Upload"):
            csv_file = st.file_uploader("Chain CSV (expiry, strike, cp, bid, ask)", type="csv", key="chain_csv"); meta_file = st.file_uploader("Sidecar JSON (spot, snapshot_time, symbol)", type="json", key="chain_meta")
        cfg_file = None
        if src == "Synthetic demo": rate = 0.04; st.caption("Demo uses a fixed 4% rate on a synthetic chain.")
        else:
            mode = st.radio("Risk-free rate", ["From config file", "Enter my own"], horizontal=True, help="Continuously compounded. There is no built-in default: it comes from your config or from you.")
            if mode == "From config file":
                rate = None; cfg_file = st.text_input("Config file (TOML)", str(DEFAULT_CONFIG)); r, err = config_rate(cfg_file, mkt)
                if err: st.error(err)
                else: st.caption(f"Rate from config: {r:.4f}. Cleaning and SVI settings in the same file also apply.")
            else: rate = st.number_input("Risk-free rate, continuously compounded", value=None, format="%.4f", placeholder="for example 0.04")
        if src.startswith("Live"): st.warning("The Yahoo and NSE adapters have not been tested against the live services. Run during market hours; if one fails, use the CSV route.")
        go = st.button("Build surface", type="primary")
    if go:
        try:
            with st.spinner("Cleaning quotes, estimating forwards, fitting SVI..."):
                spec = get_market(mkt, cfg_file or None, rate=rate); snap = fetch_snapshot(src, mkt, csv_file, meta_file); rep = run_snapshot(snap, spec)
            st.session_state["surface"] = {"report": rep, "demo": src == "Synthetic demo", "snap": snap}
        except VolkitError as e: right.error(str(e))
        except Exception as e: right.error(f"unexpected {type(e).__name__}: {e}")
    res = st.session_state.get("surface")
    with right:
        if res is None: st.info("Choose a chain on the left and build the surface."); return
        rep = res["report"]
        if res["demo"]: st.info("Synthetic chain with a known smile: for demonstration only.")
        a, b, c = st.columns(3)
        a.metric("30-day at-the-money vol", f"{rep['atm_vol_30d'] * 100:.2f}%"); b.metric("Quotes kept", f"{rep['quotes_kept']} / {rep['quotes_total']}"); c.metric("Spot", f"{rep['spot']:,.2f}")
        for w in rep["warnings"]: st.warning(w)
        if rep.get("_surface") is not None: surface_charts(rep)
        else: st.markdown("**Fitted smiles** (implied vol, % , by log-moneyness ln(K/F))"); st.line_chart(smile_frame(rep))
        slices = pd.DataFrame([{"expiry": s["expiry"], "days": round(s["days"]), "points": s["n_points"], "fit error (vol pts)": s["rmse_vol_pts"], "forward method": s["forward_method"],
                                "butterfly": rep["butterfly"][s["expiry"]]["verdict"]} for s in rep["slices"]])
        st.dataframe(slices, hide_index=True, column_config={"fit error (vol pts)": st.column_config.NumberColumn(format="%.2f")})
        cal = pd.DataFrame(rep["calendar"])
        if len(cal): st.markdown("**Calendar arbitrage**"); st.dataframe(cal, hide_index=True)
        if rep["rejections"]: st.markdown("**Why quotes were rejected**"); st.bar_chart(pd.Series(rep["rejections"], name="quotes"))
        if res.get("snap") is not None:
            with st.expander("Save this chain to reuse any time (even when the market is closed)"):
                st.caption("Fetch a live chain during market hours, download both files, then later choose 'Upload CSV + meta JSON' and upload them. Same data, no network, no stale quotes.")
                csv_txt, meta_txt = snapshot_files(res["snap"]); stem = f"{rep['market']}_{pd.Timestamp(res['snap'].snapshot_time).strftime('%Y%m%d_%H%M')}"
                d1, d2 = st.columns(2); d1.download_button("Chain CSV", csv_txt, file_name=f"{stem}.csv", mime="text/csv"); d2.download_button("Meta JSON", meta_txt, file_name=f"{stem}.meta.json", mime="application/json")
        st.download_button("Download surface report (JSON)", report_json(rep), file_name=f"{rep['market']}_surface_report.json", mime="application/json")


def main() -> None:
    st.set_page_config(page_title="volkit", layout="wide")
    st.title("volkit")
    st.caption("Volatility forecasts, honest backtests and implied-vol surfaces. Alpha software, not investment advice.")
    controls = sidebar_controls()
    if controls["run"]: execute_research(controls)
    res = st.session_state.get("research")
    tab_f, tab_k, tab_s, tab_o = st.tabs(["Forecast race", "Kupiec coverage", "Straddle selling", "Option surface"])
    for tab, view in ((tab_f, view_forecasts), (tab_k, view_kupiec), (tab_s, view_straddle)):
        with tab:
            if res is None: st.info("Set the data source in the sidebar and press Run research. The demo needs no internet.")
            else:
                if res["demo"]: st.info("Synthetic data with a known truth: for demonstration only.")
                view(res)
    with tab_o: view_surface()


if __name__ == "__main__":
    main()
