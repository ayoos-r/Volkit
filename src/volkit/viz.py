"""Interactive charts for a fitted volatility surface: the 3-D surface, a heatmap, the implied density and the ATM term structure.

Two layers.  The *data* helpers (`surface_grid`, `market_points`, `density_frame`, `term_structure`) use numpy/pandas only and are unit-tested.
The *figure* builders import plotly lazily, so the rest of volkit works without it (`pip install 'volkit[app]'` brings it in).

One rule worth knowing: the surface is VEILED outside the strike range that was actually quoted at each expiry.  A 2-week option is not listed 30%
out of the money, and colouring that corner like fitted data would be the most misleading thing a surface plot can do.  The veil is drawn as a faint
ghost surface so the extrapolation is visible but clearly not data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .surface.svi import svi_w, durrleman_g

X_AXES = ("Log-moneyness ln(K/F)", "Moneyness K/F")
DEFAULT_K_RANGE = (-0.25, 0.25)
K_WINDOW = (-0.30, 0.25)                                    # never plot wider than this: far wings are extrapolation whatever the quotes say
# Single-hue blue ramp (the reference project's dark-mode "sequential" palette), low vol dark -> high vol light.
BLUES = ["#0d366b", "#104281", "#1c5cab", "#256abf", "#2a78d6", "#3987e5", "#6da7ec", "#9ec5f4", "#cde2fb"]
PALETTES = {"Blue (original)": [[i / (len(BLUES) - 1), c] for i, c in enumerate(BLUES)], "Viridis": "Viridis"}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Data helpers (no plotly)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _quoted_ranges(surf, quotes: pd.DataFrame | None) -> np.ndarray | None:
    """(n_slices, 2) array of [k_min, k_max] of the clean implied-vol quotes behind each fitted slice, or None if no quotes were given."""
    if quotes is None or "iv" not in quotes: return None
    out = []
    for s in surf.slices:
        pts = quotes[(quotes["expiry"] == s.expiry) & quotes["iv"].notna()]
        if pts.empty: return None
        out.append((float(pts["k"].min()), float(pts["k"].max())))
    return np.array(out)


def surface_grid(surf, quotes: pd.DataFrame | None = None, n_k: int = 121, n_T: int = 80, k_pad: float = 0.02) -> dict:
    """Implied vol (in %) on a regular (expiry x log-moneyness) grid between the first and last fitted expiry.

    Returns a dict with
      k        (n_k,)       log-moneyness ln(K/F) axis
      days     (n_T,)       days to expiry axis
      iv       (n_T, n_k)   implied vol %, everywhere (the fitted surface, extrapolated in k where no quotes exist)
      iv_veil  (n_T, n_k)   the same with NaN outside the quoted strike range at each expiry (equals `iv` when no quotes are given)
      mask     (n_T, n_k)   True where the point is inside the quoted range
    The expiry axis stays inside the fitted expiries: nothing is extrapolated in time."""
    Ts = np.array([s.T for s in surf.slices], float); T_grid = np.linspace(Ts[0], Ts[-1], n_T) if len(Ts) > 1 else Ts.copy()
    rng = _quoted_ranges(surf, quotes)
    lo, hi = (rng[:, 0].min() - k_pad, rng[:, 1].max() + k_pad) if rng is not None else DEFAULT_K_RANGE
    lo, hi = max(lo, K_WINDOW[0]), min(hi, K_WINDOW[1])
    k = np.linspace(lo, hi, n_k)
    iv = np.empty((len(T_grid), n_k))
    for i, T in enumerate(T_grid):
        F = surf.forward(float(T)); iv[i] = np.asarray(surf.iv(F * np.exp(k), float(T))) * 100.0                     # k = ln(K/F) by construction
    if rng is None: mask = np.ones_like(iv, dtype=bool)
    else:
        lo_T = np.interp(T_grid, Ts, rng[:, 0]); hi_T = np.interp(T_grid, Ts, rng[:, 1])
        mask = (k[None, :] >= lo_T[:, None] - 1e-9) & (k[None, :] <= hi_T[:, None] + 1e-9)
    return {"k": k, "days": T_grid * 365.0, "iv": iv, "iv_veil": np.where(mask, iv, np.nan), "mask": mask}


def color_range(grid: dict) -> tuple[float, float]:
    """Colour limits from the 1st and 99th percentiles of the quoted region, so a few extreme wing values cannot wash out the colours."""
    v = grid["iv_veil"][np.isfinite(grid["iv_veil"])]
    return (float(np.percentile(v, 1)), float(np.percentile(v, 99))) if v.size else (0.0, 1.0)


def sanity_flags(grid: dict, max_ratio: float = 2.0) -> list[str]:
    """Plain-language warnings for a surface that looks wrong: values far above the typical quoted level, or expiries with vols that are implausible."""
    v = grid["iv_veil"][np.isfinite(grid["iv_veil"])]; out = []
    if v.size and v.max() > max_ratio * np.median(v):
        out.append(f"Some fitted vols reach {v.max():.1f}% against a typical {np.median(v):.1f}%: usually a short expiry with few quotes whose smile extrapolates badly. Check the rejection summary and the fit errors.")
    if v.size and v.min() < 1.0: out.append(f"Some fitted vols fall below 1%, which is not a plausible market level.")
    return out


def market_points(quotes: pd.DataFrame | None) -> pd.DataFrame:
    """The clean market implied vols as (k, days, iv %) rows, ready to overlay on the surface."""
    if quotes is None or "iv" not in quotes: return pd.DataFrame(columns=["k", "days", "iv"])
    p = quotes[quotes["iv"].notna()]
    return pd.DataFrame({"k": p["k"].to_numpy(float), "days": p["T"].to_numpy(float) * 365.0, "iv": p["iv"].to_numpy(float) * 100.0})


def density_frame(surf, quotes: pd.DataFrame | None = None, n_k: int = 241) -> pd.DataFrame:
    """Risk-neutral density of log-moneyness for every fitted expiry, in closed form from the SVI slice (Gatheral):
        p(k) = g(k) / sqrt(2 pi w) * exp(-d2^2 / 2),   d2 = -k / sqrt(w) - sqrt(w) / 2,   w = total variance, g = Durrleman's function.
    Long format: columns expiry, days, k, density.  A negative value is a butterfly arbitrage, which is why this is the quickest visual check."""
    rng = _quoted_ranges(surf, quotes); rows = []
    for i, s in enumerate(surf.slices):
        lo, hi = (rng[i, 0] - 0.1, rng[i, 1] + 0.1) if rng is not None else (-0.35, 0.35)
        k = np.linspace(lo, hi, n_k); w = np.maximum(s.w(k), 1e-12); sw = np.sqrt(w); d2 = -k / sw - sw / 2
        p = durrleman_g(k, s.params) / np.sqrt(2 * np.pi * w) * np.exp(-0.5 * d2**2)
        rows.append(pd.DataFrame({"expiry": s.label, "days": s.T * 365.0, "k": k, "density": p}))
    return pd.concat(rows, ignore_index=True)


def term_structure(surf, n: int = 60) -> pd.DataFrame:
    """At-the-money-forward implied vol (%) and forward price on a dense expiry grid, plus a flag for the expiries that were actually fitted."""
    Ts = np.array([s.T for s in surf.slices], float); grid = np.unique(np.concatenate([np.linspace(Ts[0], Ts[-1], n), Ts]))
    return pd.DataFrame({"days": grid * 365.0, "atm_vol": [surf.atm_vol(float(T)) * 100.0 for T in grid], "forward": [surf.forward(float(T)) for T in grid],
                         "fitted": np.isin(grid, Ts)})


# ---------------------------------------------------------------------------------------------------------------------------------------------
# Figures (plotly imported lazily)
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _go():
    try: import plotly.graph_objects as go
    except ImportError as e: raise ImportError("plotly is required for the interactive charts: pip install 'volkit[app]'  (or pip install plotly)") from e
    return go


def _x(k, x_axis: str):
    """Axis values for the chosen x-axis; the grid itself is always in log-moneyness."""
    return np.exp(k) if x_axis == X_AXES[1] else np.asarray(k)


def surface_figure(grid: dict, points: pd.DataFrame | None = None, x_axis: str = X_AXES[0], show_veil: bool = True, show_points: bool = True,
                   colorscale: str = "Blue (original)", title: str | None = None):
    """The headline chart: an interactive 3-D implied-vol surface (drag to rotate, hover for values)."""
    go = _go(); x = _x(grid["k"], x_axis); days = grid["days"]; hover = "%{x:.3f}<br>%{y:.0f} days<br>IV %{z:.2f}%<extra></extra>"
    fig = go.Figure()
    if show_veil and not np.all(grid["mask"]):
        fig.add_trace(go.Surface(x=x, y=days, z=grid["iv"], showscale=False, opacity=0.14, colorscale=[[0, "#94A3B8"], [1, "#94A3B8"]], hoverinfo="skip",
                                 name="extrapolated (no quotes)", showlegend=True))
    lo, hi = color_range(grid)
    fig.add_trace(go.Surface(x=x, y=days, z=grid["iv_veil"], colorscale=PALETTES.get(colorscale, colorscale), cmin=lo, cmax=hi, name="fitted SVI surface", hovertemplate=hover,
                             colorbar=dict(title="IV %", len=0.62, thickness=14, x=1.02),
                             contours={"z": {"show": True, "usecolormap": True, "highlightcolor": "white", "project": {"z": False}}}))
    if show_points and points is not None and len(points):
        fig.add_trace(go.Scatter3d(x=_x(points["k"].to_numpy(), x_axis), y=points["days"], z=points["iv"], mode="markers", name="market quotes (OTM, cleaned)",
                                   marker=dict(size=2.6, color="#FBBF24", opacity=0.85, line=dict(width=0.4, color="#0F172A")), hovertemplate=hover))
    axis_style = dict(showbackground=False, gridcolor="rgba(148, 163, 184, 0.22)", zerolinecolor="rgba(148, 163, 184, 0.35)")
    fig.update_layout(title=title, height=660, margin=dict(l=16, r=40, t=40 if title else 16, b=16), legend=dict(orientation="h", y=0.01, x=0.0),
                      scene=dict(xaxis=dict(title=x_axis, **axis_style), yaxis=dict(title="Days to expiry", **axis_style),
                                 zaxis=dict(title="Implied vol (%)", **axis_style),
                                 aspectmode="manual", aspectratio=dict(x=1.15, y=1.0, z=0.68),
                                 camera=dict(eye=dict(x=1.9, y=-1.75, z=0.82))))
    return fig


def heatmap_figure(grid: dict, points: pd.DataFrame | None = None, x_axis: str = X_AXES[0], colorscale: str = "Blue (original)"):
    """The same surface as a heatmap with contours, so numbers can be read off it."""
    go = _go(); x = _x(grid["k"], x_axis); days = grid["days"]
    fig = go.Figure(go.Heatmap(x=x, y=days, z=grid["iv_veil"], colorscale=PALETTES.get(colorscale, colorscale), zmin=color_range(grid)[0], zmax=color_range(grid)[1], colorbar=dict(title="IV %"), hovertemplate="%{x:.3f}<br>%{y:.0f} days<br>IV %{z:.2f}%<extra></extra>"))
    fig.add_trace(go.Contour(x=x, y=days, z=grid["iv_veil"], showscale=False, contours_coloring="none", line=dict(color="rgba(255,255,255,0.65)", width=1), ncontours=12, hoverinfo="skip"))
    if points is not None and len(points):
        fig.add_trace(go.Scatter(x=_x(points["k"].to_numpy(), x_axis), y=points["days"], mode="markers", name="market quotes",
                                 marker=dict(size=3.5, color="#FBBF24", opacity=0.75, line=dict(width=0.5, color="#0F172A"))))
    fig.update_layout(height=430, margin=dict(l=10, r=20, t=12, b=10), xaxis_title=x_axis, yaxis_title="Days to expiry", showlegend=False)
    return fig


def density_figure(dens: pd.DataFrame):
    """Risk-neutral density per expiry.  Anything dipping below the zero line is a butterfly arbitrage."""
    go = _go(); fig = go.Figure()
    for (label, days), g in dens.groupby(["expiry", "days"], sort=False):
        fig.add_trace(go.Scatter(x=g["k"], y=g["density"], mode="lines", name=f"{label} ({days:.0f}d)"))
    fig.add_hline(y=0, line_color="#94A3B8", line_width=1, line_dash="dash")
    fig.update_layout(height=390, margin=dict(l=10, r=16, t=12, b=10), xaxis_title="Log-moneyness ln(K/F)", yaxis_title="Density of ln(K/F)", legend=dict(orientation="h", y=-0.25))
    return fig


def term_figure(ts: pd.DataFrame):
    """ATM implied vol against expiry; the dots are the expiries that were fitted, the line between them is the surface's own interpolation."""
    go = _go(); fit = ts[ts["fitted"]]
    fig = go.Figure(go.Scatter(x=ts["days"], y=ts["atm_vol"], mode="lines", name="surface (interpolated)", line=dict(width=2.2, color="#60A5FA")))
    fig.add_trace(go.Scatter(x=fit["days"], y=fit["atm_vol"], mode="markers", name="fitted expiries",
                             marker=dict(size=9, color="#FBBF24", line=dict(width=1.2, color="#0F172A"))))
    fig.update_layout(height=390, margin=dict(l=10, r=16, t=12, b=10), xaxis_title="Days to expiry", yaxis_title="ATM-forward implied vol (%)", legend=dict(orientation="h", y=-0.25))
    return fig
