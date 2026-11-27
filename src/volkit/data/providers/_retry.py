from __future__ import annotations
import logging, time
from ...exceptions import ProviderError
log = logging.getLogger(__name__)


def with_retries(fn, retries: int = 3, backoff: float = 2.0, sleep=time.sleep, what: str = "request"):
    """Call fn(); on failure wait backoff**attempt seconds and retry.  Raises ProviderError (with the last cause) after the final attempt."""
    last = None
    for attempt in range(retries):
        try: return fn()
        except Exception as e:                                       # network libraries raise many unrelated exception types
            last = e; log.warning("%s failed (attempt %d of %d): %s", what, attempt + 1, retries, e)
            if attempt < retries - 1: sleep(backoff ** attempt)
    raise ProviderError(f"{what} failed after {retries} attempts: {last}") from last
