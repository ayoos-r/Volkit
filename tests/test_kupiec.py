import math
import numpy as np, pytest
from scipy import stats
from volkit.calendar import Calendar
from volkit.vol.scoring import kupiec_pof, var_backtest

CAL = Calendar(252, 21)


def _lr_by_hand(x, N, p):
    ph = x / N
    l0 = (N - x) * math.log(1 - p) + (x * math.log(p) if x else 0.0)
    l1 = ((N - x) * math.log(1 - ph) if x < N else 0.0) + (x * math.log(ph) if x else 0.0)
    return -2 * l0 + 2 * l1


@pytest.mark.parametrize("x,N,p", [(7, 250, 0.01), (20, 250, 0.05), (0, 250, 0.01), (250, 250, 0.05), (1, 500, 0.01)])
def test_kupiec_matches_hand_formula(x, N, p):
    k = kupiec_pof(x, N, p)
    assert k["lr"] == pytest.approx(max(_lr_by_hand(x, N, p), 0.0), abs=1e-9)
    assert k["p_value"] == pytest.approx(stats.chi2.sf(k["lr"], 1))


def test_kupiec_exact_hit_rate_gives_zero_statistic():
    k = kupiec_pof(25, 500, 0.05); assert k["lr"] == pytest.approx(0.0, abs=1e-12) and k["p_value"] == pytest.approx(1.0)


def test_kupiec_input_validation():
    for bad in [(1, 0, 0.05), (-1, 10, 0.05), (11, 10, 0.05), (1, 10, 0.0), (1, 10, 1.0)]:
        with pytest.raises(ValueError): kupiec_pof(*bad)


def test_correct_volatility_is_rarely_rejected_and_wrong_volatility_is():
    rng = np.random.default_rng(1); dpy = CAL.dpy; sig_d = 0.01; n = 1500; rej_true = rej_low = rej_high = 0; R = 300
    for _ in range(R):
        ret = rng.normal(0, sig_d, n); idx = np.arange(0, n - 1); ann = sig_d * np.sqrt(dpy)
        out = var_backtest(ret, {"true": np.full(n, ann), "low": np.full(n, 0.6 * ann), "high": np.full(n, 1.6 * ann)}, idx, CAL, alphas=(0.05,))
        v = out.set_index("forecaster")["p_value"]; rej_true += v["true"] < 0.05; rej_low += v["low"] < 0.05; rej_high += v["high"] < 0.05
    assert rej_true / R < 0.10 and rej_low / R > 0.95 and rej_high / R > 0.95          # size near 5%, power near 100%


def test_exceedance_uses_the_NEXT_day_return():
    n = 50; ret = np.zeros(n); ret[11] = -0.5                                           # one huge loss on day 11
    f = np.full(n, 0.01 * np.sqrt(CAL.dpy))
    on_10 = var_backtest(ret, {"f": f}, np.array([10]), CAL, alphas=(0.05,)).iloc[0]    # forecast made on day 10 sees day 11
    on_11 = var_backtest(ret, {"f": f}, np.array([11]), CAL, alphas=(0.05,)).iloc[0]    # forecast made on day 11 must NOT see day 11
    assert on_10["exceedances"] == 1 and on_11["exceedances"] == 0


def test_verdict_direction_and_student_t_option():
    rng = np.random.default_rng(2); n = 4000; ret = rng.normal(0, 0.01, n); idx = np.arange(n - 1); f = {"over": np.full(n, 0.01 * np.sqrt(252) * 1.8), "under": np.full(n, 0.01 * np.sqrt(252) * 0.5)}
    out = var_backtest(ret, f, idx, CAL, alphas=(0.05,)).set_index("forecaster")
    assert out.loc["over", "verdict"] == "reject: too few exceedances" and out.loc["under", "verdict"] == "reject: too many exceedances"
    t = var_backtest(ret, f, idx, CAL, alphas=(0.05,), dist="t", df=6)
    assert (t["n_obs"] == out["n_obs"].iloc[0]).all()
    with pytest.raises(ValueError): var_backtest(ret, f, idx, CAL, dist="laplace")
    with pytest.raises(ValueError): var_backtest(ret, f, idx, CAL, dist="t", df=2)
