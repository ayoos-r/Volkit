import json
import pandas as pd, pytest
from volkit.cli import main
from volkit.config import get_market
from volkit.data.providers import SyntheticChainProvider
from volkit.data.store import save_snapshot
from volkit.data.history import prepare_history
from volkit.data.synthetic_history import simulate_history, as_price_history
from volkit.calendar import Calendar
from volkit.pipeline import run_snapshot, run_research
from volkit.exceptions import ConfigError

def _strict_json(path):
    def boom(c): raise ValueError(f"non-standard JSON token {c}")
    return json.loads(path.read_text(), parse_constant=boom)

def test_demo_command_end_to_end(tmp_path, capsys):
    assert main(["demo", "--out", str(tmp_path), "--fast"]) == 0
    out = capsys.readouterr().out; assert "SYNTHETIC" in out and "butterfly" in out
    rep = _strict_json(next(tmp_path.glob("SPY_*_report.json")))
    assert rep["quotes_kept"] < rep["quotes_total"] and rep["butterfly"] and rep["calendar"] and "forecast_comparison" in rep
    assert all(len(s["implied_vol_grid"]["iv"]) == 9 for s in rep["slices"])
    q = pd.read_csv(next(tmp_path.glob("SPY_*_quotes.csv"))); assert {"reject_reason", "keep", "iv", "mid"} <= set(q.columns) and "true_iv" not in q.columns
    res = _strict_json(tmp_path / "demo_synthetic_research.json"); assert res["leak_test"] is None and res["straddle"]["breakeven_haircut"] > 0
    assert (tmp_path / "demo_synthetic_forecast_race.csv").exists() and (tmp_path / "demo_synthetic_haircut_grid.csv").exists()

def test_snapshot_command_replays_a_saved_snapshot(tmp_path, capsys):
    path = save_snapshot(SyntheticChainProvider(seed=3).fetch(), tmp_path / "raw", "SPY")
    assert main(["snapshot", "--market", "SPY", "--source", "csv", "--csv", str(path), "--rate", "0.04", "--out", str(tmp_path / "out")]) == 0
    assert list((tmp_path / "out" / "reports").glob("SPY_*_report.json")) and "30-day at-the-money implied vol" in capsys.readouterr().out

def test_user_errors_exit_with_code_2_and_a_clear_message(tmp_path, capsys):
    assert main(["snapshot", "--market", "SPY", "--source", "csv", "--csv", "x.csv"]) == 2
    assert "risk-free rate" in capsys.readouterr().err
    assert main(["snapshot", "--market", "SPY", "--source", "csv", "--rate", "0.04"]) == 2 and "--csv" in capsys.readouterr().err
    assert main(["snapshot", "--market", "SPY", "--source", "csv", "--csv", str(tmp_path / "nope.csv"), "--rate", "0.04"]) == 2

def test_config_file_overrides_and_rejects_unknown_keys(tmp_path):
    cfg = tmp_path / "c.toml"; cfg.write_text('[markets.SPY]\nrate = 0.031\n[cleaning]\nmax_rel_spread = 0.25\n[svi]\nn_starts = 5\n')
    spec = get_market("SPY", cfg); assert spec.rate == 0.031 and spec.cleaning.max_rel_spread == 0.25 and spec.svi.n_starts == 5 and spec.cleaning.min_days_to_expiry == 3.0
    assert get_market("SPY", cfg, rate=0.05).rate == 0.05                      # explicit overrides win over the file
    bad = tmp_path / "b.toml"; bad.write_text('[cleaning]\nmax_rel_spreadd = 0.25\n')
    with pytest.raises(ConfigError, match="unknown setting"): get_market("SPY", bad)
    with pytest.raises(ConfigError): get_market("XYZ")

def test_american_warning_only_for_spy_style_markets():
    snap = SyntheticChainProvider(seed=3).fetch()
    assert any("American" in w for w in run_snapshot(snap, get_market("SPY", rate=0.04))["warnings"])
    assert not any("American" in w for w in run_snapshot(snap, get_market("NIFTY", rate=0.065))["warnings"])

def test_no_false_extrapolation_warning_when_the_30_day_point_is_inside_the_range():
    rep = run_snapshot(SyntheticChainProvider(seed=3).fetch(), get_market("SPY", rate=0.04))
    assert not any("extrapolated" in w for w in rep["warnings"])
    far = run_snapshot(SyntheticChainProvider(seed=3, days=(91, 182, 365)).fetch(), get_market("SPY", rate=0.04))
    assert any("extrapolated" in w for w in far["warnings"])

def test_closed_market_is_flagged():
    snap = SyntheticChainProvider(seed=3).fetch(); snap.quotes["bid"] = 0.0
    from volkit.exceptions import InsufficientDataError
    with pytest.raises(InsufficientDataError): run_snapshot(snap, get_market("SPY", rate=0.04))       # nothing usable: a clear error, not a made-up surface

def test_research_report_contents_and_reading_rules(tmp_path):
    cal = Calendar(252, 21); d, cal, _ = prepare_history(as_price_history(simulate_history(cal, seed=7)), cal)
    rep = run_research(d, cal, tmp_path, "unit", leak_test=True)
    assert rep["leak_test"]["honest_signal_identical"] is True and rep["leak_test"]["leaky_signal_identical"] is False
    assert {r["rival"] for r in rep["forecast_race"]} == {"HAR-RV", "HAR-RV + IV", "EWMA 0.94", "long-run constant", "implied vol (raw)", "implied vol (debiased)"}
    g = pd.DataFrame(rep["straddle"]["grid"]); a = g[g.strategy == "always sell"].set_index("haircut")["avg_pnl_pct_per_month"]
    assert a.loc[1.0] > a.loc[0.95] > a.loc[0.9] > a.loc[0.85]                                  # profit falls as the haircut grows
    assert (a.loc[1.0] - a.loc[0.95]) == pytest.approx(a.loc[0.95] - a.loc[0.9], abs=1e-9)     # ... exactly linearly
    assert "DM test" in rep["reading_rules"] or "dm_p" in rep["reading_rules"]
    _strict_json(tmp_path / "unit_research.json")
    kp = rep["kupiec"]["results"]; assert len(kp) == 7 * 2 and all(0.0 <= r["p_value"] <= 1.0 for r in kp) and {r["alpha"] for r in kp} == {0.05, 0.01}
    assert (tmp_path / "unit_kupiec.csv").exists()


def test_app_command_explains_missing_streamlit(monkeypatch, capsys):
    import importlib.util
    from volkit import cli
    monkeypatch.setattr(importlib.util, "find_spec", lambda *a, **k: None)
    assert cli.main(["app"]) == 2 and "streamlit" in capsys.readouterr().err
