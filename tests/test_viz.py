"""Chart data helpers on the synthetic chain (no network).  The plotly figure tests are skipped if plotly is not installed."""
import numpy as np
import pytest
from volkit import viz
from volkit.config import get_market
from volkit.data.providers import SyntheticChainProvider
from volkit.data.providers.synthetic import true_smile_iv
from volkit.surface import build_surface


@pytest.fixture(scope="module")
def built():
    return build_surface(SyntheticChainProvider(seed=3).fetch(), get_market("SPY", rate=0.04))


def test_grid_matches_surface_and_truth(built):
    surf, d = built; g = viz.surface_grid(surf, d); i, j = 20, 30; T = g["days"][i] / 365; F = surf.forward(T); K = F * np.exp(g["k"][j])
    assert g["iv"][i, j] == pytest.approx(float(surf.iv(K, T)) * 100)
    assert g["iv"][i, j] == pytest.approx(float(true_smile_iv(K, F, T)) * 100, abs=0.5)            # recovers the known synthetic smile to half a vol point
    assert g["iv"].shape == g["iv_veil"].shape == g["mask"].shape == (len(g["days"]), len(g["k"]))


def test_veil_hides_only_unquoted_region(built):
    surf, d = built; g = viz.surface_grid(surf, d)
    assert np.isnan(g["iv_veil"][~g["mask"]]).all() and not np.isnan(g["iv_veil"][g["mask"]]).any() and (~g["mask"]).any()
    assert viz.surface_grid(surf, None)["mask"].all()                                              # no quotes given -> nothing veiled


def test_grid_stays_inside_fitted_expiries(built):
    surf, d = built; g = viz.surface_grid(surf, d)
    assert g["days"][0] == pytest.approx(surf.slices[0].T * 365) and g["days"][-1] == pytest.approx(surf.slices[-1].T * 365)


def test_density_is_nonnegative_and_integrates_to_one_on_clean_synthetic(built):
    surf, d = built; dens = viz.density_frame(surf, d)
    assert (dens["density"] > -1e-9).all()
    s = surf.slices[0]; k = np.linspace(-1.2, 1.2, 4001); w = np.maximum(s.w(k), 1e-12); sw = np.sqrt(w); d2 = -k / sw - sw / 2
    from volkit.surface.svi import durrleman_g
    assert np.trapezoid(durrleman_g(k, s.params) / np.sqrt(2 * np.pi * w) * np.exp(-0.5 * d2**2), k) == pytest.approx(1.0, abs=0.02)


def test_term_structure_and_points(built):
    surf, d = built; ts = viz.term_structure(surf)
    assert ts["fitted"].sum() == len(surf.slices) and ts["days"].is_monotonic_increasing
    mp = viz.market_points(d); assert len(mp) == int(d["iv"].notna().sum()) and list(mp.columns) == ["k", "days", "iv"]
    assert viz.market_points(None).empty


def test_figures_build(built):
    pytest.importorskip("plotly"); surf, d = built; g = viz.surface_grid(surf, d); pts = viz.market_points(d)
    for ax in viz.X_AXES:
        f = viz.surface_figure(g, pts, ax); assert any(t.type == "surface" for t in f.data) and any(t.type == "scatter3d" for t in f.data)
        viz.heatmap_figure(g, pts, ax)
    viz.density_figure(viz.density_frame(surf, d)); viz.term_figure(viz.term_structure(surf))


def test_color_range_ignores_extremes_and_flags_spikes(built):
    surf, d = built; g = viz.surface_grid(surf, d); lo, hi = viz.color_range(g)
    assert lo < hi and lo >= np.nanmin(g["iv_veil"]) and hi <= np.nanmax(g["iv_veil"])
    spiky = dict(g); spiky["iv_veil"] = g["iv_veil"].copy(); spiky["iv_veil"][0, 0] = 500.0
    assert any("500" in w or "reach" in w for w in viz.sanity_flags(spiky))
    assert viz.sanity_flags(g) == []                                       # the clean synthetic surface raises no flags


def test_k_window_is_capped(built):
    surf, d = built; g = viz.surface_grid(surf, d); assert g["k"].min() >= viz.K_WINDOW[0] - 1e-12 and g["k"].max() <= viz.K_WINDOW[1] + 1e-12
