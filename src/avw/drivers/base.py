"""Swappable DriverProvider interface and canonical SI-unit xarray containers.

All physics modules consume ONLY `DriverBundle` (never provider-specific JSON),
so an alternative provider (e.g. NOAA GFS or ECMWF Open Data) can be plugged in
without touching any physics code.

SI unit conventions across all xarray Datasets in `DriverBundle`:
  - Temperatures & dew point: K
  - Relative humidity & cloud fractions: 1 (dimensionless fraction in [0, 1])
  - Pressures (msl, surface): Pa
  - Wind speeds, gusts, u, v components: m s-1
  - Wind direction: deg (meteorological FROM, [0, 360))
  - Liquid precipitation, rain, showers: kg m-2 (numerically equal to mm/h)
  - Snowfall depth: m (preceding hour)
  - Solar radiation (shortwave, direct, diffuse): W m-2
  - CAPE: J kg-1
  - Heights (freezing_level, boundary_layer, geopotential, visibility): m
  - Time coordinate `time`: UTC datetime64[ns]; auxiliary `time_unix`: int64 epoch s
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime

import xarray as xr

from avw.rng import keyed


class DriverError(RuntimeError):
    """Raised when required atmospheric driver data cannot be retrieved cleanly."""


@dataclass(frozen=True)
class SamplePoint:
    """One geographic coordinate to sample from an atmospheric model."""

    point_id: str
    lat: float
    lon: float
    kind: str  # 'grid', 'city', or 'probe'


@dataclass(frozen=True)
class ModelFreshness:
    """Run-age diagnostic for one upstream NWP model."""

    model_id: str
    init_time_utc: int | None       # Unix epoch seconds, or None if unavailable
    age_hours: float | None
    is_stale: bool
    note: str = ""


@dataclass
class DriverBundle:
    """Normalized SI-unit atmospheric driver datasets for a single pipeline run."""

    provider_name: str
    issued_at_utc: int                     # Top-of-hour Unix epoch seconds
    status: str                            # 'ok' or 'degraded'
    degraded_reason: str | None
    grid_ds: xr.Dataset                    # dims: (time, lat_idx, lon_idx, [level_hpa])
    cities_ds: xr.Dataset                  # dims: (time, city, [level_hpa])
    upwind_probe_ds: xr.Dataset            # dims: (time, [level_hpa]) + probe_lat, probe_lon
    ensemble_cities_ds: xr.Dataset         # dims: (time, city, member)
    ensemble_2d_members: list[str]         # reproducibly chosen subset (>= 10 members)
    spinup_cities_ds: xr.Dataset           # dims: (time_spinup, city) — 21-day history
    freshness: list[ModelFreshness]
    drivers_used: list[str]
    input_hashes: list[str]                # sorted SHA-256 of every raw API payload
    request_stats: dict[str, int | float]
    attribution: list[str] = field(default_factory=list)


def select_ensemble_subset(
    member_ids: list[str],
    target_count: int = 12,
    seed: int = 0x415657454E533031,
) -> list[str]:
    """Deterministically pick a model-balanced ensemble subset using SplitMix64.

    Groups members by their model prefix (`<model>:memberNN`), shuffles each
    group strictly via SplitMix64 keyed on integer index, and round-robins across
    models so every ensemble system is represented evenly.
    """
    if not member_ids:
        return []
    k = min(max(1, target_count), len(member_ids))

    # Group deterministically by model prefix while preserving sorted order
    by_model: dict[str, list[str]] = {}
    for mid in sorted(member_ids):
        prefix = mid.split(":", 1)[0]
        by_model.setdefault(prefix, []).append(mid)

    ranked_groups: list[list[str]] = []
    for m_idx, model_name in enumerate(sorted(by_model.keys())):
        members = by_model[model_name]
        # Key each member by stable integer (model_idx, local_idx) — never Python hash()
        scored = [
            (keyed(seed, (m_idx << 20) | local_idx), mid)
            for local_idx, mid in enumerate(members)
        ]
        scored.sort(key=lambda pair: pair[0])
        ranked_groups.append([mid for _, mid in scored])

    chosen: list[str] = []
    depth = 0
    while len(chosen) < k:
        added_any = False
        for group in ranked_groups:
            if depth < len(group) and len(chosen) < k:
                chosen.append(group[depth])
                added_any = True
        if not added_any:
            break
        depth += 1

    return chosen


class DriverProvider(ABC):
    """Abstract interface for atmospheric data providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for logging and provenance."""

    @abstractmethod
    def fetch_live(
        self,
        issue_time: datetime,
        land_bbox_latlon: dict[str, float],
        center_lat: float,
        center_lon: float,
        cities: list[SamplePoint],
    ) -> DriverBundle:
        """Fetch live deterministic, ensemble, marine SST, and 21-day spin-up data."""

    @abstractmethod
    def fetch_reanalysis(
        self,
        start_date: str,
        end_date: str,
        points: list[SamplePoint],
    ) -> tuple[xr.Dataset, list[str]]:
        """Fetch historical ERA5 reanalysis data (YYYY-MM-DD inclusive) for Phase 5."""
