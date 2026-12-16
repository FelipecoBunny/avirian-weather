"""URL-hash disk cache, deterministic back-off HTTP client, and API budget tracker.

Design guarantees:
  - Cache key is SHA-256 of canonical (URL + sorted query parameters).
  - Back-off jitter uses SplitMix64 keyed on URL hash and attempt index (never `random`).
  - Handles HTTP 429 (including Retry-After), 5xx, and transient transport errors.
  - Records the SHA-256 of every raw JSON payload returned (cached or live) for provenance.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from avw.drivers.base import DriverError
from avw.rng import keyed

_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_INV_2P64 = 1.0 / float(1 << 64)


def canonical_request_key(url: str, params: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 cache key for a GET request."""
    items = sorted((str(k), str(v)) for k, v in params.items() if v is not None)
    canonical = f"{url}?{urlencode(items)}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class BudgetStats:
    """Tracks HTTP usage and estimated Open-Meteo call-unit consumption."""

    http_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    retries: int = 0
    estimated_call_units: float = 0.0

    def to_dict(self) -> dict[str, int | float]:
        return {
            "http_requests": self.http_requests,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "retries": self.retries,
            "estimated_call_units": round(self.estimated_call_units, 2),
        }


class CachedHttpClient:
    """Resilient, disk-cached JSON HTTP client with deterministic SplitMix64 backoff."""

    def __init__(
        self,
        cache_dir: str | Path = ".cache/drivers",
        timeout_seconds: float = 60.0,
        connect_timeout_seconds: float = 15.0,
        max_retries: int = 5,
        base_backoff_seconds: float = 3.0,
        transport: httpx.BaseTransport | None = None,
        sleep_fn=time.sleep,
        clock_fn=time.time,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self._sleep = sleep_fn
        self._clock = clock_fn
        self.stats = BudgetStats()
        self.payload_hashes: set[str] = set()
        self._client = httpx.Client(
            timeout=httpx.Timeout(
                connect=connect_timeout_seconds,
                read=timeout_seconds,
                write=connect_timeout_seconds,
                pool=connect_timeout_seconds,
            ),
            headers={"User-Agent": "avirian-weather/0.1 (+https://github.com/avirian-weather)"},
            transport=transport,
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> CachedHttpClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _cache_paths(self, key: str) -> tuple[Path, Path]:
        sub = self.cache_dir / key[:2]
        return sub / f"{key}.json", sub / f"{key}.meta.json"

    def _backoff_seconds(
        self,
        key: str,
        attempt: int,
        retry_after_header: str | None,
        status_code: int | None = None,
    ) -> float:
        if retry_after_header:
            try:
                ra = float(retry_after_header)
                if ra > 0:
                    return min(ra, 65.0)
            except ValueError:
                pass
        key_int = int(key[:16], 16)
        jitter = keyed(key_int, attempt + 1) * _INV_2P64  # deterministic in [0, 1)
        if status_code == 429:
            # Per-minute rate limit without Retry-After: pace cleanly across the 60 s window
            return min(65.0, 20.0 * (attempt + 1) * (0.85 + 0.3 * jitter))
        delay = self.base_backoff_seconds * (2.0**attempt) * (0.75 + 0.5 * jitter)
        return min(delay, 60.0)

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        ttl_seconds: float | None = 1800.0,
        call_weight: float = 1.0,
    ) -> Any:
        """Fetch JSON with SHA-256 disk caching and deterministic retry backoff.

        Args:
            url: Base endpoint URL.
            params: Query parameters (sorted before hashing).
            ttl_seconds: Cache lifetime in seconds; None means cache indefinitely
                (ideal for immutable historical archive/reanalysis ranges).
            call_weight: Estimated API call weight for budget logging.
        """
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        key = canonical_request_key(url, clean_params)
        data_path, meta_path = self._cache_paths(key)
        now = self._clock()

        # Check disk cache
        if data_path.exists() and meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                fetched_at = float(meta.get("fetched_at", 0.0))
                is_fresh = ttl_seconds is None or (now - fetched_at) <= ttl_seconds
                if is_fresh:
                    raw = data_path.read_bytes()
                    self.stats.cache_hits += 1
                    self.payload_hashes.add(hashlib.sha256(raw).hexdigest())
                    return json.loads(raw.decode("utf-8"))
            except (OSError, ValueError):
                pass  # Corrupt cache entry; refetch cleanly

        self.stats.cache_misses += 1
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                self.stats.http_requests += 1
                self.stats.estimated_call_units += call_weight
                resp = self._client.get(url, params=clean_params)

                if resp.status_code == 200:
                    raw = resp.content
                    parsed = json.loads(raw.decode("utf-8"))
                    # Open-Meteo occasionally encodes errors with {"error": true, ...}
                    if isinstance(parsed, dict) and parsed.get("error"):
                        reason = parsed.get("reason", "unknown API error")
                        raise DriverError(f"API error from {url}: {reason}")
                    data_path.parent.mkdir(parents=True, exist_ok=True)
                    data_path.write_bytes(raw)
                    meta_path.write_text(
                        json.dumps({"fetched_at": now, "url": url, "key": key}, sort_keys=True),
                        encoding="utf-8",
                    )
                    self.payload_hashes.add(hashlib.sha256(raw).hexdigest())
                    return parsed
                if resp.status_code in _RETRYABLE_STATUS and attempt < self.max_retries:
                    self.stats.retries += 1
                    delay = self._backoff_seconds(
                        key, attempt, resp.headers.get("Retry-After"), status_code=resp.status_code
                    )
                    print(
                        f"[avw.cache] HTTP {resp.status_code} from {url} — retrying in {delay:.1f}s "
                        f"(attempt {attempt + 1}/{self.max_retries})",
                        file=sys.stderr,
                        flush=True,
                    )
                    self._sleep(delay)
                    continue

                snippet = resp.text[:300]
                raise DriverError(f"HTTP {resp.status_code} from {url}: {snippet}")

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    self.stats.retries += 1
                    delay = self._backoff_seconds(key, attempt, None)
                    print(
                        f"[avw.cache] Network error from {url} ({exc}) — retrying in {delay:.1f}s "
                        f"(attempt {attempt + 1}/{self.max_retries})",
                        file=sys.stderr,
                        flush=True,
                    )
                    self._sleep(delay)
                    continue
                raise DriverError(f"Network failure fetching {url} after {attempt + 1} attempts: {exc}") from exc

        raise DriverError(f"Exhausted retries for {url}: {last_exc}")
