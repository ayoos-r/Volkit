import numpy as np, pandas as pd, pytest
from volkit.config import get_market
from volkit.data.providers import SyntheticChainProvider, true_smile_iv
from volkit.data.schema import add_time_to_expiry, validate_chain
from volkit.surface import clean_chain, fit_svi, svi_w, durrleman_g, build_surface, calendar_check
from volkit.surface.svi import min_variance
from volkit.exceptions import DataError, InsufficientDataError, ConfigError

SPEC = get_market("SPY", rate=0.04)

@pytest.fixture(scope="module")
def built():
    snap = SyntheticChainProvider(seed=3).fetch(); surf, d = build_surface(snap, SPEC); return snap, surf, d

def test_validate_chain_rejects_bad_input():
    with pytest.raises(DataError): validate_chain(pd.DataFrame({"strike": [100]}))
    with pytest.raises(DataError): validate_chain(pd.DataFrame({"expiry": ["2026-03-20"], "strike": [-5], "cp": [1], "bid": [1], "ask": [2]}))
    with pytest.raises(DataError): validate_chain(pd.DataFrame())

def test_time_to_expiry_uses_exchange_close():
    q = pd.DataFrame({"expiry": [pd.Timestamp("2026-02-14")]}); snap = pd.Timestamp("2026-01-15 21:00:00+00:00")     # 16:00 New York
    out = add_time_to_expiry(q, snap, "America/New_York", "16:00"); assert out["days"].iloc[0] == pytest.approx(30.0, abs=1e-9)

def test_cleaning_gives_reasons_and_matches_notebook_rule():
    snap = SyntheticChainProvider(seed=3).fetch(); q = add_time_to_expiry(validate_chain(snap.quotes), snap.snapshot_time, SPEC.tz, SPEC.close_time)
    d = clean_chain(q, snap.spot, SPEC.cleaning)
    assert (d.loc[~d.keep, "reject_reason"] != "").all() and (d.loc[d.keep, "reject_reason"] == "").all()
    assert set(d.reject_reason) <= {"", "no_bid", "mid_too_small", "spread_too_wide", "crossed_market", "missing_quote", "expiry_too_near", "expiry_too_far"}
    assert 0.2 < d.keep.mean() < 0.95

def test_forward_from_parity_close_to_truth(built):
    snap, surf, d = built; truth = d.groupby("expiry").true_forward.first()
    for s in surf.slices: assert abs(s.F / truth[s.expiry] - 1) < 0.002          # within 0.2%

def test_svi_recovers_known_parameters():
    p = (0.003, 0.05, -0.6, 0.01, 0.10); k = np.linspace(-0.3, 0.3, 25); w = svi_w(k, p); fit = fit_svi(k, w, T=0.25, n_starts=15)
    assert fit.rmse_w < 1e-8 and fit.g_min >= -1e-9
    assert np.allclose(svi_w(k, fit.params), w, atol=1e-7)                      # parameters can differ; the CURVE must match

def test_svi_fit_is_valid_and_close_to_truth_on_synthetic_chain(built):
    snap, surf, d = built
    assert len(surf.slices) == 4
    for s in surf.slices:
        assert min_variance(s.params) >= -1e-9
        Ks = s.F * np.exp(np.linspace(-0.12, 0.12, 25)); err = (s.iv_at_strike(Ks) - true_smile_iv(Ks, s.F, s.T)) * 100
        assert np.sqrt(np.mean(err**2)) < 1.5, (s.label, np.sqrt(np.mean(err**2)))         # vol points, near the money

def test_surface_checks_present_and_calendar_passes(built):
    snap, surf, d = built
    assert all(c["verdict"] == "PASS" for c in surf.checks["calendar"]), surf.checks["calendar"]
    assert set(surf.checks["butterfly"]) == {s.label for s in surf.slices}
    assert all(v["verdict"] in ("PASS", "MINOR", "FAIL") for v in surf.checks["butterfly"].values())

def test_surface_interpolation_and_atm(built):
    snap, surf, d = built; T = 1 / 12 + 0.5 * (0.25 - 1 / 12)
    a = surf.atm_vol(T); assert 0.10 < a < 0.30
    lo, hi = surf.atm_vol(surf.slices[0].T), surf.atm_vol(surf.slices[1].T); assert min(lo, hi) - 0.02 < a < max(lo, hi) + 0.02
    assert surf.iv(snap.spot * 0.9, 0.2) > surf.iv(snap.spot * 1.1, 0.2)         # downward skew

def test_calendar_check_detects_a_crossing():
    class S:  # a fake slice pair where the longer expiry sits BELOW the shorter one
        def __init__(self, label, T, params): self.label, self.T, self.params = label, T, params
    a = S("short", 0.1, (0.02, 0.05, -0.5, 0, 0.1)); b = S("long", 0.2, (0.005, 0.05, -0.5, 0, 0.1))
    assert calendar_check([a, b])[0]["verdict"] == "FAIL"

def test_missing_rate_is_an_error_not_a_default():
    with pytest.raises(ConfigError): get_market("SPY").require_rate()

def test_too_little_data_raises():
    snap = SyntheticChainProvider(seed=3, days=(1,)).fetch()                          # a single 1-day expiry: dropped by the min-days rule
    with pytest.raises(InsufficientDataError): build_surface(snap, SPEC)


def test_butterfly_views_agree_on_clean_and_on_a_known_violation():
    from volkit.surface import butterfly_check
    benign = butterfly_check((0.003, 0.05, -0.6, 0.0, 0.10), 100.0, 0.25, 0.04)
    assert benign["verdict"] == "PASS" and benign["g_min"] > 0
    vogt = (-0.0410, 0.1331, 0.3060, 0.3586, 0.4153)               # a smile with a butterfly violation (as I recall it from the literature; g<0 is verified here)
    bad = butterfly_check(vogt, 100.0, 1.0, 0.0, k_range=(-1.5, 1.5))
    assert bad["g_min"] < -0.01 and bad["verdict"] != "PASS" and bad["negative_probability_mass"] > 0

def test_fitted_synthetic_slices_pass_butterfly_under_both_views(built):
    snap, surf, d = built
    for lab, c in surf.checks["butterfly"].items(): assert c["verdict"] == "PASS" and c["g_min"] > 0, (lab, c)

def test_butterfly_penalty_removes_a_forced_violation_at_a_measured_cost():
    from volkit.surface.svi import fit_svi
    vogt = (-0.0410, 0.1331, 0.3060, 0.3586, 0.4153); k = np.linspace(-1.0, 1.4, 40); w = svi_w(k, vogt); kg = np.linspace(-1.5, 1.5, 600)
    plain = fit_svi(k, w, T=1.0, n_starts=15, butterfly_penalty=0.0, k_grid=kg); pen = fit_svi(k, w, T=1.0, n_starts=15, butterfly_penalty=10.0, k_grid=kg)
    g_plain, g_pen = durrleman_g(kg, plain.params).min(), durrleman_g(kg, pen.params).min()
    assert g_plain < -0.03                       # the data forces the violation on an unpenalised fit
    assert g_pen > -1e-3                         # a soft penalty (not a guarantee) removes essentially all of it ...
    assert pen.rmse_vol_pts < 1.5                # ... at a modest, measured cost in fit quality (about 0.7 vol points here)


def test_parallel_fitting_gives_identical_results():
    import dataclasses
    from volkit.config import SVIConfig
    snap = SyntheticChainProvider(seed=3).fetch(); one, _ = build_surface(snap, SPEC); two, _ = build_surface(snap, dataclasses.replace(SPEC, svi=SVIConfig(n_jobs=2)))
    assert [s.params for s in one.slices] == [s.params for s in two.slices]
    with pytest.raises(ConfigError): dataclasses.replace(SPEC, svi=SVIConfig(n_jobs=0))


def test_open_interest_filter_drops_illiquid_quotes_only_when_enabled():
    import pandas as pd
    from volkit.config import CleaningConfig
    from volkit.surface.cleaning import clean_chain
    q = pd.DataFrame({"bid": [1.0, 1.0, 1.0], "ask": [1.1, 1.1, 1.1], "strike": [100.0, 101.0, 102.0], "days": [30.0] * 3, "open_interest": [0, 50, 0], "volume": [0, 0, 7]})
    off = clean_chain(q, 100.0, CleaningConfig()); on = clean_chain(q, 100.0, CleaningConfig(min_open_interest=10))
    assert off["keep"].all() and list(on["reject_reason"]) == ["illiquid", "", ""]          # row 3 has no open interest but traded today -> kept
    assert clean_chain(q.drop(columns=["open_interest", "volume"]), 100.0, CleaningConfig(min_open_interest=10))["keep"].all()      # no columns -> rule skipped
    assert clean_chain(q.assign(open_interest=0, volume=0), 100.0, CleaningConfig(min_open_interest=10))["keep"].all()            # all-zero column = feed has no OI data -> skipped
