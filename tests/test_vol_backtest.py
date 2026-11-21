import numpy as np, pandas as pd, pytest
from volkit.calendar import Calendar
from volkit.data.synthetic_history import simulate_history
from volkit import vol, backtest
from volkit.exceptions import DataError

CAL = Calendar(252, 21)

@pytest.fixture(scope="module")
def world(): return simulate_history(CAL, seed=7)

@pytest.fixture(scope="module")
def forecasts(world):
    r, iv = world.ret.values, world.iv.values
    return {"gjr": vol.gjr_forecast(r, CAL), "har": vol.har_forecast(r, CAL)[0], "harx": vol.har_forecast(r, CAL, iv=iv)[0]}

# ---- regression tests: these values were verified IDENTICAL to the research notebooks' code when this package was written ----
def test_golden_forecasts_match_research_code(forecasts):
    days = [600, 800, 1000, 1300]
    assert [forecasts["gjr"].values[t] for t in days] == pytest.approx([0.1344353263, 0.1330148058, 0.1463403742, 0.1485913559], abs=1e-9)
    assert [forecasts["har"][t] for t in days] == pytest.approx([0.1461582508, 0.1384866786, 0.1412503686, 0.1526334364], abs=1e-9)
    assert [forecasts["harx"][t] for t in days] == pytest.approx([0.1460442236, 0.1395534176, 0.1435275705, 0.1506827669], abs=1e-9)
    assert forecasts["gjr"].n_fits == 16 and forecasts["gjr"].n_integrated == 0

def test_golden_backtest_numbers(world):
    ts, prem, pay = backtest.straddle_legs(world.ret.values, world.iv.values, CAL)
    assert len(ts) == 47 and backtest.breakeven_haircut(prem, pay) == pytest.approx(0.9504864743, abs=1e-9)
    assert backtest.monthly_pnl(prem, pay).mean() == pytest.approx(0.2088966535, abs=1e-9)

# ---- scoring ----
def test_qlike_zero_at_truth_and_penalises_underprediction_more():
    assert vol.qlike(0.04, 0.04) == pytest.approx(0.0)
    assert vol.qlike(0.04, 0.02) > vol.qlike(0.04, 0.08)          # forecasting half the truth costs more than forecasting double

def test_dm_sign_convention_and_overlap_correction():
    rng = np.random.default_rng(0); n = 1000; a = rng.exponential(1, n); b = a + 0.3                   # A has the lower loss everywhere
    stat, p = vol.dm_test(a, b, 21); assert stat < 0 and p < 0.05
    e = np.convolve(rng.normal(size=n + 20), np.ones(21) / 21, "valid")[:n]                            # overlapping-window noise, no true difference
    assert vol.dm_test(e, np.zeros(n), 21, mode="naive")[1] < vol.dm_test(e, np.zeros(n), 21, mode="hln")[1]   # the naive test is the overconfident one

def test_naive_dm_is_overconfident_when_forecasts_are_equally_good():
    rng = np.random.default_rng(1); rej = {"naive": 0, "hln": 0}; reps = 150
    for _ in range(reps):
        d = np.convolve(rng.normal(size=1021), np.ones(21) / 21, "valid")                              # loss differential with overlap-induced autocorrelation, mean zero
        for m in rej: rej[m] += vol.dm_test(d, np.zeros(len(d)), 21, mode=m)[1] < 0.05
    assert rej["naive"] / reps > 0.30 and rej["hln"] / reps < 0.20        # the project's finding: naive ~50%, corrected ~9% at a nominal 5%

def test_exam_only_scores_days_every_forecaster_has(world, forecasts):
    idx, L = vol.exam_losses(world.rv_fwd.values, {"gjr": forecasts["gjr"].values, "har": forecasts["har"]}, CAL)
    assert idx.min() >= 500 and idx.max() < len(world) - CAL.horizon and all(len(v) == len(idx) for v in L.values()) and all(np.isfinite(v).all() for v in L.values())

def test_block_bootstrap_shapes_and_range():
    bi = vol.block_indices(100, 7, 50, np.random.default_rng(0)); assert bi.shape == (50, 100) and bi.min() >= 0 and bi.max() < 100

# ---- the leak detector ----
def test_truncation_test_clears_honest_signals_and_catches_the_leaky_one(world):
    data = world[["ret", "iv"]].reset_index(drop=True); days = [700, 900, 1100]
    honest = lambda d: backtest.rolling_z(d["iv"].values - vol.gjr_forecast(d["ret"].values, CAL).values)
    leaky = lambda d: backtest.rolling_z(d["iv"].values - vol.rv_forward(d["ret"].values, CAL))
    assert backtest.truncation_test(honest, data, days)["identical"].all()
    assert not backtest.truncation_test(leaky, data, days)["identical"].any()

def test_har_variants_pass_the_truncation_test(world):
    data = world[["ret", "iv"]].reset_index(drop=True)
    for fn in (lambda d: vol.har_forecast(d["ret"].values, CAL)[0], lambda d: vol.har_forecast(d["ret"].values, CAL, iv=d["iv"].values)[0],
               lambda d: vol.har_forecast(d["ret"].values, CAL, kind="level")[0]):
        assert backtest.truncation_test(fn, data, [700, 1000])["identical"].all()

# ---- backtest mechanics ----
def test_breakeven_is_exact_and_profit_is_linear_in_the_haircut(world):
    ts, prem, pay = backtest.straddle_legs(world.ret.values, world.iv.values, CAL); h = backtest.breakeven_haircut(prem, pay)
    assert backtest.monthly_pnl(prem, pay, h).mean() == pytest.approx(0.0, abs=1e-12)
    m = [backtest.monthly_pnl(prem, pay, x).mean() for x in (1.0, 0.95, 0.90)]; assert (m[0] - m[1]) == pytest.approx(m[1] - m[2], abs=1e-12)

def test_inverted_rule_sells_the_opposite_months():
    z = np.array([-2.0, -0.6, 0.0, 0.6, 2.0, np.nan]); hi = backtest.sell_mask(z); lo = backtest.sell_mask(z, sell_when="low")
    assert list(hi) == [False, False, False, True, True, False] and list(lo) == [True, True, False, False, False, False]

def test_bootstrap_sharpe_brackets_the_point_estimate(world):
    ts, prem, pay = backtest.straddle_legs(world.ret.values, world.iv.values, CAL); pnl = backtest.monthly_pnl(prem, pay)
    s, lo, hi = backtest.bootstrap_sharpe(pnl); assert lo < s < hi

# ---- calendar ----
def test_calendar_inference_handles_a_nifty_like_calendar():
    days = pd.bdate_range("2010-01-04", periods=int(1500 / 0.946) + 60); keep = np.random.default_rng(1).random(len(days)) > 0.054; idx = days[keep][:1500]
    cal = Calendar.from_index(idx); assert 245 <= cal.dpy <= 249 and cal.horizon == 20
    assert Calendar.from_trading_days(252).horizon == 21

def test_calendar_rejects_nonsense():
    with pytest.raises(DataError): Calendar(10, 21)
    with pytest.raises(DataError): Calendar.from_index(pd.bdate_range("2020-01-01", periods=50))
