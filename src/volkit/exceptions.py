class VolkitError(Exception):
    """Base class for all errors raised on purpose by this package."""

class DataError(VolkitError):
    """Input data is missing, malformed or fails validation."""

class ProviderError(VolkitError):
    """A data provider (network source) failed or returned something unusable."""

class InsufficientDataError(VolkitError):
    """There is too little (clean) data to do the requested computation reliably."""

class ConfigError(VolkitError):
    """A configuration value is missing or invalid."""
