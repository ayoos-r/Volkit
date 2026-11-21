"""The table-building helpers of the Streamlit app, tested on a hand-made report (no network, no model fitting)."""
import pytest
pytest.importorskip("streamlit")
from volkit import app


def _report():
    return {"forecast_race": [
                {"rival": "A", "mean_qlike": 0.3, "gap_vs_gjr": 0.05, "range_low": 0.01, "range_high": 0.09, "dm_p": 0.01},      # GJR clearly better
                {"rival": "B", "mean_qlike": 0.3, "gap_vs_gjr": -0.05, "range_low": -0.09, "range_high": -0.01, "dm_p": 0.01},   # rival clearly better
                {"rival": "C", "mean_qlike": 0.3, "gap_vs_gjr": 0.05, "range_low": -0.02, "range_high": 0.12, "dm_p": 0.01},     # range includes 0
                {"rival": "D", "mean_qlike": 0.3, "gap_vs_gjr": 0.05, "range_low": 0.01, "range_high": 0.09, "dm_p": 0.20}],     # p too large
            "kupiec": {"distribution": "normal", "df": None, "alphas": [0.05, 0.01], "results": [
                {"forecaster": "X", "alpha": 0.05, "n_obs": 1000, "expected_exceedances": 50.0, "exceedances": 80, "hit_rate": 0.08, "lr_pof": 15.0, "p_value": 0.0001, "verdict": "reject: too many exceedances"},
                {"forecaster": "X", "alpha": 0.01, "n_obs": 1000, "expected_exceedances": 10.0, "exceedances": 10, "hit_rate": 0.01, "lr_pof": 0.0, "p_value": 1.0, "verdict": "pass"}]},
            "straddle": {"grid": [{"haircut": h, "strategy": s, "trades": 10, "avg_pnl_pct_per_month": 0.1, "sharpe": 0.5, "sharpe_low": -0.2, "sharpe_high": 1.2}
                                  for h in (1.0, 0.9) for s in ("always sell", "honest timing (GJR signal)")]}}


def test_strict_rule_in_race_table():
    assert list(app.race_frame(_report())["verdict"]) == ["GJR better", "rival better", "not distinguishable", "not distinguishable"]


def test_kupiec_table_filters_by_alpha_and_converts_to_percent():
    t = app.kupiec_frame(_report(), 0.05)
    assert len(t) == 1 and t["hit rate (%)"].iloc[0] == pytest.approx(8.0) and t["expected rate (%)"].iloc[0] == pytest.approx(5.0)
    assert app.kupiec_frame(_report(), 0.025).empty


def test_straddle_tables():
    r = _report(); assert len(app.straddle_frame(r, 0.9)) == 2 and set(app.sharpe_by_haircut(r).index) == {0.9, 1.0}


def test_verdict_styling_renders():
    html = app.style_verdicts(app.kupiec_frame(_report(), 0.05)).to_html(); assert "background-color" in html


def test_config_rate(tmp_path):
    f = tmp_path / "c.toml"; f.write_text("[markets.SPY]\nrate = 0.031\n")
    assert app.config_rate(str(f), "SPY") == (pytest.approx(0.031), None)
    r, err = app.config_rate(str(f), "NIFTY"); assert r is None and "no rate set" in err               # market missing from the file
    r, err = app.config_rate(str(tmp_path / "missing.toml"), "SPY"); assert r is None and err           # unreadable file -> message, not a crash


def test_snapshot_files_round_trip(tmp_path):
    from volkit.data.providers import SyntheticChainProvider, CsvChainProvider
    snap = SyntheticChainProvider(seed=3, days=(30, 91)).fetch(); csv_txt, meta_txt = app.snapshot_files(snap)
    (tmp_path / "c.csv").write_text(csv_txt); (tmp_path / "c.meta.json").write_text(meta_txt)
    back = CsvChainProvider(tmp_path / "c").fetch()
    assert back.spot == snap.spot and len(back.quotes) == len(snap.quotes) and back.symbol == snap.symbol
