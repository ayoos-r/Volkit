"""Snapshot store.  Free sources give only the CURRENT option chain, so the only way to build a history of real surfaces is to save a snapshot every
trading day (cron or Task Scheduler running `volkit snapshot`).  Each snapshot is a CSV plus a sidecar JSON; files are written atomically."""
from __future__ import annotations
import json, os
from pathlib import Path
import pandas as pd
from .schema import ChainSnapshot
from .providers.csv_chain import CsvChainProvider


def snapshot_stem(snap: ChainSnapshot) -> str:
    return pd.Timestamp(snap.snapshot_time).tz_convert("UTC").strftime("%Y%m%dT%H%M%SZ")


def save_snapshot(snap: ChainSnapshot, root: str | Path, market: str) -> Path:
    folder = Path(root) / market.upper(); folder.mkdir(parents=True, exist_ok=True); csv = folder / f"{snapshot_stem(snap)}.csv"; meta = csv.with_suffix(".meta.json")
    tmp_csv, tmp_meta = csv.with_suffix(".csv.tmp"), meta.with_suffix(".json.tmp")
    snap.quotes.to_csv(tmp_csv, index=False)
    tmp_meta.write_text(json.dumps({"spot": snap.spot, "snapshot_time": pd.Timestamp(snap.snapshot_time).isoformat(), "symbol": snap.symbol, "source": snap.source, **{k: v for k, v in snap.meta.items() if isinstance(v, (str, int, float, bool))}}, indent=2))
    os.replace(tmp_csv, csv); os.replace(tmp_meta, meta); return csv                       # atomic: never a half-written snapshot


def list_snapshots(root: str | Path, market: str) -> list[Path]:
    return sorted((Path(root) / market.upper()).glob("*.csv"))


def load_snapshot(path: str | Path) -> ChainSnapshot:
    return CsvChainProvider(path).fetch()
