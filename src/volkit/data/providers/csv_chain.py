"""Load an option chain from CSV files in the standard schema (the fallback when a network provider fails, and the way to replay saved snapshots)."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from ..schema import ChainSnapshot, validate_chain
from ...exceptions import ProviderError


class CsvChainProvider:
    """Reads <path>.csv (columns: expiry, strike, cp, bid, ask, optional last/volume/open_interest) and a sidecar <path>.meta.json with
    spot, snapshot_time (ISO, timezone-aware), symbol.  `volkit snapshot` writes exactly this pair, so snapshots can be replayed."""
    def __init__(self, path: str | Path): self.path = Path(path)

    def fetch(self, symbol: str | None = None, **_) -> ChainSnapshot:
        csv = self.path if self.path.suffix == ".csv" else self.path.with_suffix(".csv"); meta_path = csv.with_suffix(".meta.json")
        try: df = pd.read_csv(csv)
        except OSError as e: raise ProviderError(f"cannot read {csv}: {e}") from e
        try: meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError) as e: raise ProviderError(f"cannot read sidecar {meta_path} (needs spot and snapshot_time): {e}") from e
        for key in ("spot", "snapshot_time"):
            if key not in meta: raise ProviderError(f"{meta_path} is missing {key!r}")
        return ChainSnapshot(validate_chain(df), float(meta["spot"]), pd.Timestamp(meta["snapshot_time"]), meta.get("symbol", symbol or "?"), "csv", meta)
