import numpy as np, pytest
from volkit.pricing import bs_price, black76_price, black76_vega, bs_greeks, implied_vol_black76

def test_textbook_values():
    assert bs_price(100, 100, 1, 0.05, 0.20, +1) == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(100, 100, 1, 0.05, 0.20, -1) == pytest.approx(5.5735, abs=1e-4)

def test_put_call_parity_bs_and_b76():
    S, K, T, r, s, q = 100, 95, 0.4, 0.03, 0.25, 0.01
    assert bs_price(S, K, T, r, s, 1, q) - bs_price(S, K, T, r, s, -1, q) == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-10)
    F = S * np.exp((r - q) * T)
    assert black76_price(F, K, T, r, s, 1) == pytest.approx(bs_price(S, K, T, r, s, 1, q), abs=1e-10)

@pytest.mark.parametrize("cp", [1, -1])
def test_greeks_match_finite_differences(cp):
    S, K, T, r, s, q, h = 100.0, 105.0, 0.5, 0.04, 0.22, 0.01, 1e-4
    g = bs_greeks(S, K, T, r, s, cp, q); f = lambda **kw: bs_price(kw.get("S", S), K, kw.get("T", T), kw.get("r", r), kw.get("s", s), cp, q)
    assert g["delta"] == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), abs=1e-6)
    assert g["gamma"] == pytest.approx((f(S=S + h) - 2 * f() + f(S=S - h)) / h**2, abs=1e-5)
    assert g["vega"] == pytest.approx((f(s=s + h) - f(s=s - h)) / (2 * h) / 100, abs=1e-6)
    assert g["theta"] == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h) / 365, abs=1e-6)
    assert g["rho"] == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h) / 100, abs=1e-6)

def test_iv_roundtrip_vectorised_including_far_otm():
    rng = np.random.default_rng(0); n = 2000
    F = rng.uniform(50, 150, n); K = F * np.exp(rng.uniform(-0.5, 0.5, n)); T = rng.uniform(0.01, 2, n); cp = rng.choice([-1, 1], n); sig = rng.uniform(0.05, 1.5, n); r = 0.03
    px = black76_price(F, K, T, r, sig, cp); iv = implied_vol_black76(px, F, K, T, r, cp)
    vega = black76_vega(F, K, T, r, sig); good = vega > 1e-6                    # where the price carries information about vol
    assert np.isfinite(iv[good]).mean() > 0.995
    assert np.nanmax(np.abs(iv[good] - sig[good])) < 1e-5

def test_iv_matches_brentq_scalar():
    from scipy.optimize import brentq
    F, K, T, r, cp = 100.0, 110.0, 0.25, 0.04, 1; px = black76_price(F, K, T, r, 0.31, cp)
    ref = brentq(lambda s: black76_price(F, K, T, r, s, cp) - px, 1e-4, 5.0, xtol=1e-12)
    assert implied_vol_black76(px, F, K, T, r, cp) == pytest.approx(ref, abs=1e-8)

def test_iv_rejects_arbitrage_violating_prices():
    F, K, T, r = 100.0, 100.0, 0.25, 0.04
    below_intrinsic = np.exp(-r * T) * max(F - 90, 0) - 0.5          # call struck at 90 priced below intrinsic
    out = implied_vol_black76(np.array([below_intrinsic, 0.0, 1e6, np.nan]), F, np.array([90, K, K, K]), T, r, 1)
    assert np.isnan(out).all()
