"""NIFTY option chain from the NSE website's JSON endpoint.

STATUS: written from memory of the endpoint's shape and tested only against a FAKE session with a made-up response.  It has NOT been run against the
live site.  The endpoint needs browser-like headers and a cookie obtained from the home page, may rate-limit, change its fields, or block automated
access; check NSE's terms of use before relying on it.  If it fails, download the chain yourself and use the CSV provider.  NIFTY index options are
European-style."""
from __future__ import annotations
import logging, time
import pandas as pd
from ..schema import ChainSnapshot, validate_chain
from ...exceptions import ProviderError
from ._retry import with_retries
log = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36", "Accept": "application/json, text/plain, */*",
           "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/option-chain"}


def _first(d: dict, *keys):
    for k in keys:
        if k in d and d[k] is not None: return d[k]
    return None


class NseChainProvider:
    BASE = "https://www.nseindia.com"; API = "/api/option-chain-indices?symbol={symbol}"

    def __init__(self, session=None, retries: int = 3, backoff: float = 2.0, sleep=time.sleep):
        self._session, self.retries, self.backoff, self.sleep = session, retries, backoff, sleep

    def _get_session(self):
        if self._session is not None: return self._session
        try: import requests
        except ImportError as e: raise ProviderError("requests is not installed: pip install 'volkit[nse]'  (or use the CSV provider)") from e
        s = requests.Session(); s.headers.update(HEADERS); return s

    def fetch(self, symbol: str = "NIFTY", **_) -> ChainSnapshot:
        s = self._get_session()
        def call():
            s.get(self.BASE, timeout=15)                                         # sets the cookies the API insists on
            r = s.get(self.BASE + self.API.format(symbol=symbol), timeout=15); r.raise_for_status(); return r.json()
        js = with_retries(call, self.retries, self.backoff, self.sleep, f"NSE option chain for {symbol}")
        try: rec = js["records"]; data = rec["data"]
        except (KeyError, TypeError) as e: raise ProviderError("unexpected NSE response shape (no records/data): the endpoint may have changed") from e
        rows = []
        for item in data:
            exp = pd.to_datetime(item.get("expiryDate"), format="%d-%b-%Y", errors="coerce"); K = item.get("strikePrice")
            for key, cp in (("CE", 1), ("PE", -1)):
                q = item.get(key)
                if not q: continue
                rows.append({"expiry": exp, "strike": K, "cp": cp, "bid": _first(q, "bidprice", "bidPrice"), "ask": _first(q, "askPrice", "askprice"),
                             "last": q.get("lastPrice"), "volume": q.get("totalTradedVolume"), "open_interest": q.get("openInterest")})
        if not rows: raise ProviderError("NSE response contained no option quotes")
        spot = rec.get("underlyingValue") or next((i[k].get("underlyingValue") for i in data for k in ("CE", "PE") if i.get(k)), None)
        if not spot: raise ProviderError("NSE response has no underlying value")
        ts = pd.to_datetime(rec.get("timestamp"), format="%d-%b-%Y %H:%M:%S", errors="coerce")
        snap_time = ts.tz_localize("Asia/Kolkata").tz_convert("UTC") if pd.notna(ts) else pd.Timestamp.now(tz="UTC")
        return ChainSnapshot(validate_chain(pd.DataFrame(rows)), float(spot), snap_time, symbol, "nse", {"exercise_style": "european", "timestamp_from_nse": bool(pd.notna(ts))})
