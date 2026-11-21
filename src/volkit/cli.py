"""Command-line interface:  volkit demo | snapshot | research | app.   Exit code 0 = success, 2 = a problem with inputs/config/data (message printed), 1 = unexpected."""
from __future__ import annotations
import argparse, logging, sys
from pathlib import Path
from .config import get_market
from .exceptions import VolkitError, ConfigError
log = logging.getLogger("volkit")


def _history(spec, args):
    from .data.history import load_csv_history, load_yahoo_history, prepare_history
    from .calendar import Calendar
    raw = load_csv_history(args.price_csv, args.iv_csv) if args.history == "csv" else load_yahoo_history(spec, args.start)
    cal = Calendar.from_trading_days(*args.calendar) if args.calendar else None
    d, cal, checks = prepare_history(raw, cal); log.info("history: %s", {k: v for k, v in checks.items() if k != "warnings"}); return d, cal, checks


def _summary_snapshot(rep):
    print(f"\n{rep['market']} {rep['symbol']}  ({rep['source']})  spot {rep['spot']:.2f}  rate {rep['rate']:.4f}  quotes kept {rep['quotes_kept']}/{rep['quotes_total']}")
    print(f"30-day at-the-money implied vol: {rep['atm_vol_30d']*100:.2f}%")
    print(f"{'expiry':<12}{'days':>6}{'points':>8}{'fit rmse (vol pts)':>20}{'butterfly':>11}")
    for s in rep["slices"]: print(f"{s['expiry']:<12}{s['days']:>6.0f}{s['n_points']:>8}{s['rmse_vol_pts']:>20.2f}{rep['butterfly'][s['expiry']]['verdict']:>11}")
    print("calendar arbitrage:", ", ".join(f"{c['verdict']}" for c in rep["calendar"]) or "n/a")
    if "forecast_comparison" in rep: fc = rep["forecast_comparison"]; print(f"vs GJR-GARCH forecast {fc['gjr_garch_forecast']*100:.2f}%: gap {fc['gap_vs_gjr_vol_pts']:+.2f} vol pts (one snapshot only)")
    for w in rep["warnings"]: print("WARNING:", w)
    if rep.get("files_prefix"): print("files:", rep["files_prefix"] + "_*")


def _summary_research(rep):
    print(f"\nresearch [{rep['label']}]  calendar {rep['calendar']}  exam days {rep['exam_days']}  GJR QLIKE {rep['gjr_mean_qlike']:.4f}  (GARCH fallbacks {rep['gjr_integrated_fallbacks']}/{rep['gjr_fits']})")
    print(f"{'rival':<24}{'gap vs GJR':>12}{'90% range':>22}{'DM p':>8}")
    for r in rep["forecast_race"]: print(f"{r['rival']:<24}{r['gap_vs_gjr']:>+12.4f}{'(%+.3f, %+.3f)' % (r['range_low'], r['range_high']):>22}{r['dm_p']:>8.3f}")
    kp = rep.get("kupiec")
    if kp:
        print(f"\nKupiec coverage ({kp['distribution']} shocks; month-average vol used as a one-day VaR scale; p < 0.05 = exceedance rate is off)")
        print(f"{'forecaster':<24}{'alpha':>7}{'hits':>7}{'expected':>10}{'p':>8}  verdict")
        for r in kp["results"]: print(f"{r['forecaster']:<24}{r['alpha']:>7.2%}{r['exceedances']:>7}{r['expected_exceedances']:>10.1f}{r['p_value']:>8.3f}  {r['verdict']}")
        print()
    st = rep["straddle"]; print(f"ex-post premium {rep['ex_post_premium_vol_pts']:+.2f} vol pts | break-even haircut {st['breakeven_haircut']:.3f} (before costs)")
    a = [g for g in st["grid"] if g["strategy"] == "always sell"]; print("always-sell Sharpe by haircut:", ", ".join(f"{g['haircut']:.2f}: {g['sharpe']:+.2f}" for g in a))
    if rep["leak_test"]: lt = rep["leak_test"]; print(f"leak test: honest signal identical={lt['honest_signal_identical']}, leaky signal identical={lt['leaky_signal_identical']} (must be True / False)")


def cmd_demo(args):
    from .data.providers import SyntheticChainProvider
    from .data.synthetic_history import simulate_history, as_price_history
    from .data.history import prepare_history
    from .calendar import Calendar
    from .pipeline import run_snapshot, run_research
    out = Path(args.out); spec = get_market("SPY", rate=0.04); cal = Calendar(252, 21)
    d, cal, _ = prepare_history(as_price_history(simulate_history(cal, seed=7)), cal)
    rep = run_snapshot(SyntheticChainProvider(seed=3).fetch(), spec, out, history=(d, cal), plots=args.plots); _summary_snapshot(rep)
    rr = run_research(d, cal, out, "demo_synthetic", leak_test=not args.fast); _summary_research(rr)
    print("\nDEMO: everything above is SYNTHETIC. Run `volkit snapshot` / `volkit research` for real data."); return 0


def cmd_snapshot(args):
    from .data.providers import CsvChainProvider
    from .data.providers.yahoo_options import YahooChainProvider
    from .data.providers.nse_options import NseChainProvider
    from .data.store import save_snapshot
    from .pipeline import run_snapshot
    spec = get_market(args.market, args.config, rate=args.rate); spec.require_rate()
    source = args.source or ("nse" if spec.name == "NIFTY" else "yahoo")
    if source == "csv":
        if not args.csv: raise ConfigError("--source csv needs --csv PATH")
        snap = CsvChainProvider(args.csv).fetch(spec.chain_symbol)
    else: snap = (NseChainProvider() if source == "nse" else YahooChainProvider()).fetch(spec.chain_symbol)
    if source != "csv" and not args.no_save: log.info("saved raw snapshot: %s", save_snapshot(snap, Path(args.out) / "snapshots", spec.name))
    hist = None
    if args.history != "none": d, cal, _ = _history(spec, args); hist = (d.iloc[-args.history_days:], cal) if args.history_days else (d, cal)
    rep = run_snapshot(snap, spec, Path(args.out) / "reports", history=hist, plots=args.plots); _summary_snapshot(rep); return 0


def cmd_research(args):
    from .pipeline import run_research
    from .data.synthetic_history import simulate_history, as_price_history
    from .data.history import prepare_history
    from .calendar import Calendar
    spec = get_market(args.market, args.config)
    if args.history == "demo":
        cal = Calendar(252, 21); d, cal, _ = prepare_history(as_price_history(simulate_history(cal, seed=7)), cal)
    else: d, cal, _ = _history(spec, args)
    rep = run_research(d, cal, Path(args.out) / "research", f"{spec.name}", leak_test=not args.fast); _summary_research(rep); return 0


THEME_FLAGS = ["--theme.base", "light", "--theme.primaryColor", "#1B5E78", "--theme.backgroundColor", "#FAFBFB", "--theme.secondaryBackgroundColor", "#E8EEF0",
               "--theme.textColor", "#15222B", "--theme.font", "sans serif"]


def cmd_app(args):
    import importlib.util, subprocess
    if importlib.util.find_spec("streamlit") is None: raise ConfigError("streamlit is not installed: pip install 'volkit[app]'")
    script = Path(__file__).with_name("app.py"); cmd = [sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(args.port), *THEME_FLAGS]
    if args.no_browser: cmd += ["--server.headless", "true"]
    return subprocess.call(cmd)


def build_parser():
    p = argparse.ArgumentParser(prog="volkit", description="Option surfaces, volatility forecasting and honest backtesting for SPY and NIFTY.")
    p.add_argument("-v", "--verbose", action="store_true"); sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="offline end-to-end run on SYNTHETIC data (no network)"); d.add_argument("--out", default="volkit_out/demo"); d.add_argument("--plots", action="store_true"); d.add_argument("--fast", action="store_true", help="skip the slow leak test"); d.set_defaults(fn=cmd_demo)
    s = sub.add_parser("snapshot", help="fetch (or load) ONE option chain, build the surface, write a report"); s.add_argument("--market", required=True, choices=["SPY", "NIFTY", "spy", "nifty"])
    s.add_argument("--source", choices=["yahoo", "nse", "csv"]); s.add_argument("--csv"); s.add_argument("--rate", type=float, help="continuously compounded risk-free rate, e.g. 0.04 (required)")
    s.add_argument("--config"); s.add_argument("--out", default="volkit_out"); s.add_argument("--no-save", action="store_true", help="do not store the raw snapshot"); s.add_argument("--plots", action="store_true")
    s.add_argument("--history", choices=["none", "yahoo", "csv"], default="none", help="also compare the 30-day vol with a model forecast"); s.add_argument("--history-days", type=int, default=2500)
    s.add_argument("--price-csv"); s.add_argument("--iv-csv"); s.add_argument("--start", default="2009-01-01"); s.add_argument("--calendar", nargs=2, type=int, metavar=("DPY", "HORIZON")); s.set_defaults(fn=cmd_snapshot)
    r = sub.add_parser("research", help="multi-year forecasting and straddle research on index history"); r.add_argument("--market", required=True, choices=["SPY", "NIFTY", "spy", "nifty"])
    r.add_argument("--history", choices=["yahoo", "csv", "demo"], default="yahoo"); r.add_argument("--price-csv"); r.add_argument("--iv-csv"); r.add_argument("--start", default="2009-01-01"); r.add_argument("--config")
    r.add_argument("--calendar", nargs=2, type=int, metavar=("DPY", "HORIZON")); r.add_argument("--out", default="volkit_out"); r.add_argument("--fast", action="store_true"); r.set_defaults(fn=cmd_research)
    a = sub.add_parser("app", help="open the Streamlit app (needs: pip install 'volkit[app]')"); a.add_argument("--port", type=int, default=8501); a.add_argument("--no-browser", action="store_true"); a.set_defaults(fn=cmd_app)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv); logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try: return args.fn(args)
    except VolkitError as e: print(f"error: {e}", file=sys.stderr); return 2
    except KeyboardInterrupt: return 130


if __name__ == "__main__": sys.exit(main())
