"""SPY option chain from Yahoo Finance (via `yfinance`).

STATUS: written from my knowledge of the yfinance interface and tested only against a FAKE yfinance module (tests/test_providers.py).  It has NOT been
run against the live service.  Known real-world issues to expect: Yahoo shows zero or stale bid/ask outside market hours (run during the trading
session), Yahoo's own `impliedVolatility` column is not used, SPY options are AMERICAN-style (see README), and Yahoo's terms apply."""
from __future__ import annotations
import logging, time
import pandas as pd
from ..schema import ChainSnapshot, validate_chain
from ...exceptions import ProviderError
from ._retry import with_retries
log = logging.getLogger(__name__)


class YahooChainProvider:
    def __init__(self, yf_module=None, max_expiries: int | None = None, retries: int = 3, backoff: float = 2.0, sleep=time.sleep, pause: float = 0.2):
        self._yf, self.max_expiries, self.retries, self.backoff, self.sleep, self.pause = yf_module, max_expiries, retries, backoff, sleep, pause

    def _module(self):
        if self._yf is not None: return self._yf
        try: import yfinance as yf
        except ImportError as e: raise ProviderError("yfinance is not installed: pip install 'volkit[yahoo]'  (or use the CSV provider)") from e
        return yf

    def _spot(self, ticker) -> float:
        for getter in (lambda: ticker.fast_info["last_price"], lambda: ticker.fast_info.last_price, lambda: float(ticker.history(period="1d")["Close"].iloc[-1])):
            try:
                v = float(getter())
                if v > 0: return v
            except Exception: continue
        raise ProviderError("could not obtain a spot price for the underlying")

    def fetch(self, symbol: str = "SPY", **_) -> ChainSnapshot:
        yf = self._module(); t = yf.Ticker(symbol)
        expiries = with_retries(lambda: tuple(t.options), self.retries, self.backoff, self.sleep, f"listing expiries for {symbol}")
        if not expiries: raise ProviderError(f"no option expiries returned for {symbol}")
        spot = with_retries(lambda: self._spot(t), self.retries, self.backoff, self.sleep, f"spot price for {symbol}"); frames = []
        for exp in (expiries[: self.max_expiries] if self.max_expiries else expiries):
            oc = with_retries(lambda e=exp: t.option_chain(e), self.retries, self.backoff, self.sleep, f"option chain {symbol} {exp}")
            for cp, side in ((1, oc.calls), (-1, oc.puts)):
                if side is None or len(side) == 0: continue
                df = pd.DataFrame({"expiry": exp, "strike": side["strike"], "cp": cp, "bid": side["bid"], "ask": side["ask"], "last": side.get("lastPrice"),
                                   "volume": side.get("volume"), "open_interest": side.get("openInterest")})
                frames.append(df)
            time.sleep(self.pause) if self.pause and self._yf is None else None
        if not frames: raise ProviderError(f"Yahoo returned no option quotes for {symbol}")
        return ChainSnapshot(validate_chain(pd.concat(frames, ignore_index=True)), spot, pd.Timestamp.now(tz="UTC"), symbol, "yahoo",
                             {"expiries_requested": len(expiries), "exercise_style": "american" if symbol.upper() in ("SPY", "QQQ", "IWM") else "unknown"})
