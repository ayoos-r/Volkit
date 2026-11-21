import sys
import numpy as np, pandas as pd, pytest
from volkit.calendar import Calendar
from volkit.config import get_market
from volkit.data.providers import SyntheticChainProvider, true_smile_iv, CsvChainProvider
from volkit.data.providers.yahoo_options import YahooChainProvider
from volkit.data.providers.nse_options import NseChainProvider
from volkit.data.providers._retry import with_retries
from volkit.data.store import save_snapshot, list_snapshots, load_snapshot
from volkit.data.history import load_csv_history, load_yahoo_history, prepare_history
from volkit.data.synthetic_history import simulate_history
from volkit.surface import build_surface
from volkit.exceptions import ProviderError, DataError

# ------------------------------------------------------------------ fakes shaped like the real services ------------------------------------------------------------------
class _Chain:
    def __init__(self, calls, puts): self.calls, self.puts = calls, puts

class FakeTicker:
    def __init__(self, snap, fail=False): self.snap, self.fail = snap, fail; self.fast_info = {"last_price": snap.spot}
    @property
    def options(self):
        if self.fail: raise ConnectionError("network down")
        return tuple(sorted({e.date().isoformat() for e in self.snap.quotes["expiry"]}))
    def option_chain(self, exp):
        q = self.snap.quotes[self.snap.quotes["expiry"] == pd.Timestamp(exp)]
        mk = lambda cp: q[q.cp == cp].rename(columns={"last": "lastPrice", "open_interest": "openInterest"})[["strike", "bid", "ask", "lastPrice", "volume", "openInterest"]].assign(impliedVolatility=0.0)
        return _Chain(mk(1), mk(-1))

class FakeYF:
    def __init__(self, snap, fail=False): self.snap, self.fail = snap, fail
    def Ticker(self, symbol): return FakeTicker(self.snap, self.fail)

class _Resp:
    def __init__(self, payload, status=200): self.payload, self.status = payload, status
    def raise_for_status(self):
        if self.status != 200: raise RuntimeError(f"HTTP {self.status}")
    def json(self): return self.payload

class FakeSession:
    def __init__(self, payload, status=200): self.payload, self.status, self.calls = payload, status, []
    def get(self, url, timeout=None): self.calls.append(url); return _Resp({} if "api" not in url else self.payload, self.status)

def nse_payload(snap):
    data = []
    for (exp, K), g in snap.quotes.groupby(["expiry", "strike"]):
        item = {"strikePrice": float(K), "expiryDate": exp.strftime("%d-%b-%Y")}
        for cp, key in ((1, "CE"), (-1, "PE")):
            r = g[g.cp == cp]
            if len(r): item[key] = {"bidprice": float(r.bid.iloc[0]), "askPrice": float(r.ask.iloc[0]), "lastPrice": float(r["last"].iloc[0]), "totalTradedVolume": 0, "openInterest": 0, "underlyingValue": snap.spot}
        data.append(item)
    ts = pd.Timestamp(snap.snapshot_time).tz_convert("Asia/Kolkata").strftime("%d-%b-%Y %H:%M:%S")
    return {"records": {"data": data, "timestamp": ts, "underlyingValue": snap.spot, "expiryDates": []}}

NOSLEEP = lambda s: None

# ------------------------------------------------------------------ Yahoo adapter ------------------------------------------------------------------
def test_yahoo_adapter_produces_the_standard_schema_and_the_same_surface():
    snap = SyntheticChainProvider(seed=3).fetch(); got = YahooChainProvider(yf_module=FakeYF(snap), sleep=NOSLEEP).fetch("SPY")
    assert got.spot == snap.spot and got.source == "yahoo" and got.meta["exercise_style"] == "american"
    assert {"expiry", "strike", "cp", "bid", "ask"} <= set(got.quotes.columns) and len(got.quotes) == len(snap.quotes)
    spec = get_market("SPY", rate=0.04); got.snapshot_time = snap.snapshot_time            # the adapter stamps 'now'; pin the time for an exact comparison
    a, _ = build_surface(snap, spec); b, _ = build_surface(got, spec)
    assert a.atm_vol(0.2) == pytest.approx(b.atm_vol(0.2), abs=1e-9)

def test_yahoo_adapter_retries_then_raises_a_clear_error():
    snap = SyntheticChainProvider(seed=3).fetch()
    with pytest.raises(ProviderError, match="after 3 attempts"): YahooChainProvider(yf_module=FakeYF(snap, fail=True), sleep=NOSLEEP).fetch("SPY")

def test_missing_yfinance_gives_an_actionable_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "yfinance", None)
    with pytest.raises(ProviderError, match="pip install"): YahooChainProvider().fetch("SPY")

# ------------------------------------------------------------------ NSE adapter (and a NIFTY-scale chain: spot 24,000) ------------------------------------------------------------------
def test_nse_adapter_parses_the_json_and_a_nifty_scale_surface_is_accurate():
    snap = SyntheticChainProvider(spot=24000.0, rate=0.065, div_yield=0.012, seed=5).fetch()
    s = FakeSession(nse_payload(snap)); got = NseChainProvider(session=s, sleep=NOSLEEP).fetch("NIFTY")
    assert got.source == "nse" and got.meta["exercise_style"] == "european" and got.spot == 24000.0 and len(got.quotes) == len(snap.quotes)
    assert any("option-chain-indices" in u for u in s.calls) and s.calls[0].rstrip("/").endswith("nseindia.com")          # home page first (cookies), then the API
    surf, d = build_surface(got, get_market("NIFTY", rate=0.065))
    for sl in surf.slices:
        Ks = sl.F * np.exp(np.linspace(-0.1, 0.1, 21)); err = (sl.iv_at_strike(Ks) - true_smile_iv(Ks, sl.F, sl.T)) * 100
        assert np.sqrt(np.mean(err**2)) < 1.0, (sl.label, np.sqrt(np.mean(err**2)))      # cleaning thresholds are scale-free: same accuracy at 24,000 as at 100

def test_nse_adapter_failure_modes():
    with pytest.raises(ProviderError, match="after 3 attempts"): NseChainProvider(session=FakeSession({}, status=403), sleep=NOSLEEP).fetch("NIFTY")
    with pytest.raises(ProviderError, match="unexpected NSE response"): NseChainProvider(session=FakeSession({"oops": 1}), sleep=NOSLEEP).fetch("NIFTY")
    with pytest.raises(ProviderError, match="no option quotes"): NseChainProvider(session=FakeSession({"records": {"data": []}}), sleep=NOSLEEP).fetch("NIFTY")

def test_retry_helper_sleeps_with_backoff_and_returns_on_success():
    waits, state = [], {"n": 0}
    def flaky():
        state["n"] += 1
        if state["n"] < 3: raise RuntimeError("boom")
        return "ok"
    assert with_retries(flaky, retries=3, backoff=2.0, sleep=waits.append) == "ok" and waits == [1.0, 2.0]

# ------------------------------------------------------------------ store ------------------------------------------------------------------
def test_snapshot_store_round_trip(tmp_path):
    snap = SyntheticChainProvider(seed=3).fetch(); path = save_snapshot(snap, tmp_path, "spy")
    assert path.exists() and path.with_suffix(".meta.json").exists() and not list(tmp_path.rglob("*.tmp")) and list_snapshots(tmp_path, "SPY") == [path]
    back = load_snapshot(path); assert back.spot == snap.spot and back.snapshot_time == snap.snapshot_time
    cols = ["expiry", "strike", "cp", "bid", "ask"]; norm = lambda q: q[cols].sort_values(["expiry", "strike", "cp"]).reset_index(drop=True)      # the loader normalises row order
    pd.testing.assert_frame_equal(norm(back.quotes), norm(snap.quotes), check_dtype=False, rtol=1e-12)
    spec = get_market("SPY", rate=0.04); a, b = build_surface(snap, spec)[0], build_surface(back, spec)[0]
    Ks = snap.spot * np.exp(np.linspace(-0.2, 0.2, 41))
    # The CURVE reproduces to ~1e-6 vol; the SVI PARAMETERS need not (a 1e-15 input change can move them by ~0.03: SVI is poorly identified).
    # This is why reports store implied vols on a fixed grid and never compare raw parameters across snapshots.
    assert np.max(np.abs(a.iv(Ks, 0.25) - b.iv(Ks, 0.25))) < 1e-5

def test_csv_provider_reports_a_missing_sidecar(tmp_path):
    pd.DataFrame({"expiry": ["2026-03-20"], "strike": [100], "cp": [1], "bid": [1.0], "ask": [1.1]}).to_csv(tmp_path / "x.csv", index=False)
    with pytest.raises(ProviderError, match="sidecar"): CsvChainProvider(tmp_path / "x.csv").fetch()

# ------------------------------------------------------------------ history ------------------------------------------------------------------
def test_history_csv_percent_conversion_calendar_and_checks(tmp_path):
    cal = Calendar(252, 21); h = simulate_history(cal, seed=2, ohlc=True)
    px = pd.DataFrame({"Date": h.index, "Open": h.open, "High": h.high, "Low": h.low, "Close": h.close}); px.to_csv(tmp_path / "px.csv", index=False)
    pd.DataFrame({"Date": h.index, "IV": h.iv * 100}).to_csv(tmp_path / "iv.csv", index=False)                    # percent, like a real VIX file
    d, c, checks = prepare_history(load_csv_history(str(tmp_path / "px.csv"), str(tmp_path / "iv.csv")), cal)
    assert d["iv"].median() == pytest.approx(h.iv.iloc[1:].median(), rel=1e-9) and d["rv_fwd"].iloc[-cal.horizon:].isna().all() and d["rv_fwd"].iloc[:-cal.horizon].notna().all()
    assert checks["iv_median_pct"] < 40 and checks["ohlc_rows_invalid_dropped"] == 0 and checks["open_equals_prev_close_pct"] < 1 and checks["horizon_days"] == 21

def test_history_drops_invalid_ohlc_rows_and_flags_short_samples():
    cal = Calendar(252, 21); h = simulate_history(cal, seed=2, ohlc=True).iloc[:1300].copy(); h.iloc[10, h.columns.get_loc("high")] = h.iloc[10]["low"] * 0.5
    d, c, checks = prepare_history(h[["open", "high", "low", "close", "iv"]], cal)
    assert checks["ohlc_rows_invalid_dropped"] == 1 and len(d) == 1300 - 1 - 1        # one invalid row, plus the first row (no return)
    d2, c2, checks2 = prepare_history(h[["close", "iv"]].iloc[:600], cal); assert any("fewer than" in w for w in checks2["warnings"])

def test_history_requires_core_columns():
    with pytest.raises(DataError): prepare_history(pd.DataFrame({"close": [1, 2, 3]}))

def test_yahoo_history_loader_with_a_fake_module():
    cal = Calendar(252, 21); h = simulate_history(cal, seed=2, ohlc=True)
    class T:
        def __init__(self, tk): self.tk = tk
        def history(self, start=None, auto_adjust=False):
            idx = h.index.tz_localize("America/New_York")
            return (pd.DataFrame({"Open": h.open.values, "High": h.high.values, "Low": h.low.values, "Close": h.close.values}, index=idx) if self.tk == "^GSPC"
                    else pd.DataFrame({"Close": (h.iv * 100).values}, index=idx))
    class M:
        Ticker = T
    raw = load_yahoo_history(get_market("SPY"), yf_module=M); d, c, ch = prepare_history(raw, cal)
    assert list(raw.columns) == ["open", "high", "low", "close", "iv"] and len(d) == len(h) - 1
