"""Market presets and configuration.  Nothing market-specific is hidden in the code: rates, cleaning thresholds and conventions live here
and can be overridden from a TOML file.  The risk-free rate has NO default for real data on purpose: set it explicitly."""
from __future__ import annotations
from dataclasses import dataclass, field, replace, asdict
from pathlib import Path
import tomllib
from .exceptions import ConfigError


@dataclass(frozen=True)
class CleaningConfig:
    """Rules for dropping unusable option quotes (each rejected quote gets a reason code, so nothing disappears silently)."""
    require_two_sided: bool = True          # bid must be > 0
    max_rel_spread: float = 0.5             # (ask - bid) / mid
    min_mid_frac_of_spot: float = 0.001     # mid must be at least this fraction of spot (scale-free version of "mid >= 0.10 at spot 100")
    min_days_to_expiry: float = 3.0         # very short expiries are dominated by microstructure
    max_days_to_expiry: float = 400.0
    max_abs_log_moneyness: float = 0.35     # |ln(K / F)|
    min_open_interest: float = 0.0          # 0 = off.  >0 drops quotes with fewer open contracts AND no volume today (only if the chain has those columns)


@dataclass(frozen=True)
class SVIConfig:
    n_starts: int = 12                      # random restarts per expiry
    seed: int = 0
    butterfly_penalty: float = 0.0          # 0 = plain fit; >0 adds a soft penalty for butterfly arbitrage (experimental)
    min_points: int = 5                     # fewer clean points than this: the expiry is skipped, not fitted
    n_jobs: int = 1                         # worker processes for fitting expiries in parallel (results are identical to n_jobs=1)


@dataclass(frozen=True)
class MarketSpec:
    name: str
    chain_symbol: str                       # symbol used by the option-chain provider
    history_ticker: str                     # underlying index for return history (Yahoo ticker)
    vol_index_ticker: str                   # 30-day implied-vol index (Yahoo ticker)
    tz: str                                 # exchange time zone
    close_time: str                         # option expiry time on expiry day, local "HH:MM"
    exercise: str                           # "american" or "european"
    currency: str
    rate: float | None = None               # continuously compounded risk-free rate; required for real data
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    svi: SVIConfig = field(default_factory=SVIConfig)

    def __post_init__(self):
        if self.svi.n_jobs < 1: raise ConfigError("svi.n_jobs must be at least 1")

    def require_rate(self) -> float:
        if self.rate is None:
            raise ConfigError(f"No risk-free rate set for {self.name}. Pass --rate (for example --rate 0.04) or set it in the config file. "
                              "It is deliberately not defaulted for real data.")
        return float(self.rate)


MARKETS: dict[str, MarketSpec] = {
    "SPY": MarketSpec("SPY", "SPY", "^GSPC", "^VIX", "America/New_York", "16:00", "american", "USD"),
    "NIFTY": MarketSpec("NIFTY", "NIFTY", "^NSEI", "^INDIAVIX", "Asia/Kolkata", "15:30", "european", "INR"),
}


def get_market(name: str, config_path: str | Path | None = None, **overrides) -> MarketSpec:
    """Preset for `name`, optionally overridden by a TOML file ([markets.NAME], [cleaning], [svi]) and keyword overrides (e.g. rate=0.04)."""
    key = name.upper()
    if key not in MARKETS: raise ConfigError(f"unknown market {name!r}; choose from {sorted(MARKETS)}")
    spec = MARKETS[key]
    if config_path:
        try: cfg = tomllib.loads(Path(config_path).read_text())
        except (OSError, tomllib.TOMLDecodeError) as e: raise ConfigError(f"cannot read config {config_path}: {e}") from e
        spec = _apply(spec, cfg.get("markets", {}).get(key, {}))
        if "cleaning" in cfg: spec = replace(spec, cleaning=_apply(spec.cleaning, cfg["cleaning"]))
        if "svi" in cfg: spec = replace(spec, svi=_apply(spec.svi, cfg["svi"]))
    return _apply(spec, {k: v for k, v in overrides.items() if v is not None})


def _apply(obj, updates: dict):
    valid = set(asdict(obj)); bad = set(updates) - valid
    if bad: raise ConfigError(f"unknown setting(s) {sorted(bad)} for {type(obj).__name__}; valid: {sorted(valid)}")
    return replace(obj, **updates)
