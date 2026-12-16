"""Open-Meteo atmospheric driver provider (free, no API key, CC BY 4.0).

Fetches:
  1. Multi-model deterministic forecasts (`ecmwf_ifs025`, `gfs_seamless`, `icon_seamless`)
     over the 5x5 synoptic grid, city points, and hourly 400 km upwind probe, blended via
     median with inter-model spread retained as extra uncertainty.
  2. Multi-model ensembles (`ecmwf_ifs025`, `gfs_seamless`, `icon_seamless`) at city points
     for member-wise uncertainty and deterministic subset selection for 2-D runs.
  3. Marine API sea-surface temperature at the grid, cities, and upwind probe.
  4. 21-day spin-up history from archived forecast runs for Phase 3 Module H (soil & snow).
  5. ERA5 historical reanalysis via `/v1/archive` for Phase 5 climatology.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from avw.drivers.base import (
    DriverBundle,
    DriverError,
    DriverProvider,
    ModelFreshness,
    SamplePoint,
    select_ensemble_subset,
)
from avw.drivers.cache import CachedHttpClient
from avw.drivers.sampling import (
    build_synoptic_grid,
    compute_hourly_upwind_probe_coords,
)

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
MARINE_URL = "https://marine-api.open-meteo.com/v1/marine"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

PRESSURE_LEVELS_HPA: tuple[int, ...] = (1000, 925, 850, 700, 500)

# Metadata endpoints for run freshness / staleness monitoring
META_URLS: dict[str, str] = {
    "ecmwf_ifs025": "https://api.open-meteo.com/data/ecmwf_ifs025/static/meta.json",
    "gfs_seamless": "https://api.open-meteo.com/data/ncep_gfs013/static/meta.json",
    "icon_seamless": "https://api.open-meteo.com/data/dwd_icon_global_native/static/meta.json",
    "ecmwf_ifs025_ensemble": "https://api.open-meteo.com/data/ecmwf_ifs025_ensemble/static/meta.json",
}

FORECAST_SURFACE_VARS: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "surface_pressure",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "precipitation",
    "rain",
    "showers",
    "snowfall",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "cape",
    "freezing_level_height",
    "boundary_layer_height",
    "visibility",
)

PRESSURE_LEVEL_BASE_VARS: tuple[str, ...] = (
    "temperature",
    "relative_humidity",
    "wind_speed",
    "wind_direction",
    "geopotential_height",
)

# Core variables supported reliably across ECMWF ENS, GFS ENS, and ICON-EPS
ENSEMBLE_CORE_VARS: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "surface_pressure",
    "cloud_cover",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "cape",
    "freezing_level_height",
)

# Optional ensemble variables requested if supported; gracefully omitted if an ensemble rejects them
ENSEMBLE_OPTIONAL_VARS: tuple[str, ...] = (
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "visibility",
    "boundary_layer_height",
)

SPINUP_VARS: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "cloud_cover",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation",
)

ARCHIVE_ERA5_VARS: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "surface_pressure",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "precipitation",
    "rain",
    "snowfall",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
)

# SI unit metadata attached to normalized xarray DataArrays
SI_UNITS: dict[str, str] = {
    "temp_2m": "K",
    "dew_point_2m": "K",
    "rh_2m": "1",
    "pressure_msl": "Pa",
    "surface_pressure": "Pa",
    "cloud_total": "1",
    "cloud_low": "1",
    "cloud_mid": "1",
    "cloud_high": "1",
    "precip": "kg m-2",
    "rain": "kg m-2",
    "showers": "kg m-2",
    "snowfall_m": "m",
    "wind_speed_10m": "m s-1",
    "wind_dir_10m_deg": "deg",
    "u10": "m s-1",
    "v10": "m s-1",
    "wind_gust_10m": "m s-1",
    "shortwave_rad": "W m-2",
    "direct_rad": "W m-2",
    "diffuse_rad": "W m-2",
    "cape": "J kg-1",
    "freezing_level_m": "m",
    "pbl_height_m": "m",
    "visibility_m": "m",
    "sst": "K",
    "pl_temp": "K",
    "pl_rh": "1",
    "pl_u": "m s-1",
    "pl_v": "m s-1",
    "pl_wind_speed": "m s-1",
    "pl_wind_dir_deg": "deg",
    "pl_geopotential_m": "m",
}


def _pressure_level_api_vars() -> list[str]:
    return [f"{v}_{p}hPa" for p in PRESSURE_LEVELS_HPA for v in PRESSURE_LEVEL_BASE_VARS]


def _speed_dir_to_uv(speed_ms: np.ndarray, dir_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert meteorological wind speed & FROM-direction to eastward u, northward v."""
    rad = np.deg2rad(dir_deg)
    return -speed_ms * np.sin(rad), -speed_ms * np.cos(rad)


def _uv_to_speed_dir(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert eastward u, northward v to speed (m/s) and meteorological FROM-direction (deg)."""
    speed = np.hypot(u, v)
    direction = np.mod(np.rad2deg(np.arctan2(-u, -v)), 360.0)
    return speed, direction


def _nanmedian_safe(stack: np.ndarray, axis: int = 0) -> np.ndarray:
    """Compute nanmedian without RuntimeWarning on all-NaN slices."""
    with np.errstate(all="ignore"):
        all_nan = np.all(np.isnan(stack), axis=axis)
        out = np.nanmedian(stack, axis=axis)
        if np.any(all_nan):
            out = np.where(all_nan, np.nan, out)
    return out


def _nanstd_safe(stack: np.ndarray, axis: int = 0) -> np.ndarray:
    """Compute nanstd without RuntimeWarning on all-NaN slices."""
    with np.errstate(all="ignore"):
        count = np.sum(~np.isnan(stack), axis=axis)
        out = np.nanstd(stack, axis=axis)
        out = np.where(count >= 2, out, 0.0)
    return out


def _align_series(
    api_times: list[int],
    api_values: list[float | None] | None,
    target_unix: np.ndarray,
) -> np.ndarray:
    """Align an Open-Meteo hourly array onto target UTC epoch timestamps."""
    out = np.full(target_unix.shape[0], np.nan, dtype=np.float64)
    if not api_values or not api_times:
        return out
    lookup = {int(ts): (float(val) if val is not None else np.nan) for ts, val in zip(api_times, api_values)}
    for i, ts in enumerate(target_unix.tolist()):
        if ts in lookup:
            out[i] = lookup[ts]
    return out


def _convert_surface_to_si(raw_map: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Convert raw Open-Meteo surface arrays (Celsius, hPa, %, cm snow) to SI."""
    si: dict[str, np.ndarray] = {}

    if "temperature_2m" in raw_map:
        si["temp_2m"] = raw_map["temperature_2m"] + 273.15
    if "dew_point_2m" in raw_map:
        si["dew_point_2m"] = raw_map["dew_point_2m"] + 273.15
    if "relative_humidity_2m" in raw_map:
        si["rh_2m"] = np.clip(raw_map["relative_humidity_2m"] / 100.0, 0.0, 1.0)
    if "pressure_msl" in raw_map:
        si["pressure_msl"] = raw_map["pressure_msl"] * 100.0
    if "surface_pressure" in raw_map:
        si["surface_pressure"] = raw_map["surface_pressure"] * 100.0

    for api_k, si_k in (
        ("cloud_cover", "cloud_total"),
        ("cloud_cover_low", "cloud_low"),
        ("cloud_cover_mid", "cloud_mid"),
        ("cloud_cover_high", "cloud_high"),
    ):
        if api_k in raw_map:
            si[si_k] = np.clip(raw_map[api_k] / 100.0, 0.0, 1.0)

    for api_k, si_k in (
        ("precipitation", "precip"),
        ("rain", "rain"),
        ("showers", "showers"),
    ):
        if api_k in raw_map:
            si[si_k] = np.maximum(0.0, raw_map[api_k])

    if "snowfall" in raw_map:
        # Open-Meteo snowfall is in cm -> SI metres
        si["snowfall_m"] = np.maximum(0.0, raw_map["snowfall"]) * 0.01

    if "wind_speed_10m" in raw_map and "wind_direction_10m" in raw_map:
        spd = np.maximum(0.0, raw_map["wind_speed_10m"])
        wdir = np.mod(raw_map["wind_direction_10m"], 360.0)
        u10, v10 = _speed_dir_to_uv(spd, wdir)
        si["wind_speed_10m"] = spd
        si["wind_dir_10m_deg"] = wdir
        si["u10"] = u10
        si["v10"] = v10

    if "wind_gusts_10m" in raw_map:
        si["wind_gust_10m"] = np.maximum(0.0, raw_map["wind_gusts_10m"])
    if "shortwave_radiation" in raw_map:
        si["shortwave_rad"] = np.maximum(0.0, raw_map["shortwave_radiation"])
    if "direct_radiation" in raw_map:
        si["direct_rad"] = np.maximum(0.0, raw_map["direct_radiation"])
    if "diffuse_radiation" in raw_map:
        si["diffuse_rad"] = np.maximum(0.0, raw_map["diffuse_radiation"])
    if "cape" in raw_map:
        si["cape"] = np.maximum(0.0, raw_map["cape"])
    if "freezing_level_height" in raw_map:
        si["freezing_level_m"] = raw_map["freezing_level_height"]
    if "boundary_layer_height" in raw_map:
        si["pbl_height_m"] = np.maximum(0.0, raw_map["boundary_layer_height"])
    if "visibility" in raw_map:
        si["visibility_m"] = np.maximum(0.0, raw_map["visibility"])

    return si


@dataclass(frozen=True)
class OpenMeteoConfig:
    """Configuration for OpenMeteoProvider (populated from config/site.yml)."""

    cache_dir: str = ".cache/drivers"
    forecast_cache_ttl_seconds: float = 1800.0
    meta_cache_ttl_seconds: float = 900.0
    history_hours: int = 48
    forecast_hours: int = 240
    spinup_days: int = 21
    grid_margin_deg: float = 3.0
    grid_n: int = 5
    upwind_probe_km: float = 400.0
    upwind_probe_quantize_deg: float = 0.5
    deterministic_models: tuple[str, ...] = ("ecmwf_ifs025", "gfs_seamless", "icon_seamless")
    ensemble_models: tuple[str, ...] = ("ecmwf_ifs025", "gfs_seamless", "icon_seamless")
    ensemble_2d_subset_size: int = 12
    ensemble_subset_seed: int = 0x415657454E533031
    stale_after_hours: float = 18.0
    max_coords_per_request: int = 40
    attribution: tuple[str, ...] = field(
        default_factory=lambda: (
            "Weather data by Open-Meteo.com (CC BY 4.0) — ECMWF IFS, NOAA GFS, DWD ICON, Copernicus ERA5.",
        )
    )

    @classmethod
    def from_site_dict(cls, drivers_cfg: dict[str, Any]) -> OpenMeteoConfig:
        seed_raw = drivers_cfg.get("ensemble_subset_seed", "0x415657454E533031")
        seed_int = int(str(seed_raw), 0)
        return cls(
            cache_dir=str(drivers_cfg.get("cache_dir", ".cache/drivers")),
            forecast_cache_ttl_seconds=float(drivers_cfg.get("forecast_cache_ttl_seconds", 1800.0)),
            meta_cache_ttl_seconds=float(drivers_cfg.get("meta_cache_ttl_seconds", 900.0)),
            history_hours=int(drivers_cfg.get("history_hours", 48)),
            forecast_hours=int(drivers_cfg.get("forecast_hours", 240)),
            spinup_days=int(drivers_cfg.get("spinup_days", 21)),
            grid_margin_deg=float(drivers_cfg.get("grid_margin_deg", 3.0)),
            grid_n=int(drivers_cfg.get("grid_n", 5)),
            upwind_probe_km=float(drivers_cfg.get("upwind_probe_km", 400.0)),
            upwind_probe_quantize_deg=float(drivers_cfg.get("upwind_probe_quantize_deg", 0.5)),
            deterministic_models=tuple(drivers_cfg.get("deterministic_models", ("ecmwf_ifs025", "gfs_seamless", "icon_seamless"))),
            ensemble_models=tuple(drivers_cfg.get("ensemble_models", ("ecmwf_ifs025", "gfs_seamless", "icon_seamless"))),
            ensemble_2d_subset_size=int(drivers_cfg.get("ensemble_2d_subset_size", 12)),
            ensemble_subset_seed=seed_int,
            stale_after_hours=float(drivers_cfg.get("stale_after_hours", 18.0)),
            max_coords_per_request=int(drivers_cfg.get("max_coords_per_request", 40)),
            attribution=tuple(drivers_cfg.get("attribution", ())),
        )


class OpenMeteoProvider(DriverProvider):
    """Operational & historical Open-Meteo driver provider."""

    def __init__(
        self,
        config: OpenMeteoConfig | None = None,
        http_client: CachedHttpClient | None = None,
    ) -> None:
        self.cfg = config or OpenMeteoConfig()
        self._owns_client = http_client is None
        self.http = http_client or CachedHttpClient(cache_dir=self.cfg.cache_dir)

    @property
    def name(self) -> str:
        return "open_meteo"

    def close(self) -> None:
        if self._owns_client:
            self.http.close()

    def _batched_get(
        self,
        url: str,
        points: list[SamplePoint],
        base_params: dict[str, Any],
        ttl_seconds: float | None,
        vars_count: int = 10,
    ) -> list[dict[str, Any]]:
        """Batch multi-coordinate Open-Meteo calls and return 1 dict per SamplePoint."""
        results: list[dict[str, Any]] = []
        chunk_size = max(1, self.cfg.max_coords_per_request)
        for i in range(0, len(points), chunk_size):
            chunk = points[i : i + chunk_size]
            params = dict(base_params)
            params["latitude"] = ",".join(f"{p.lat:.4f}" for p in chunk)
            params["longitude"] = ",".join(f"{p.lon:.4f}" for p in chunk)
            # Rough Open-Meteo fractional call weight estimate
            weight = max(1.0, len(chunk) * max(1.0, vars_count / 10.0) * 0.25)
            payload = self.http.get_json(url, params=params, ttl_seconds=ttl_seconds, call_weight=weight)
            items = payload if isinstance(payload, list) else [payload]
            if len(items) != len(chunk):
                raise DriverError(
                    f"Coordinate batch count mismatch from {url}: requested {len(chunk)}, got {len(items)}"
                )
            results.extend(items)
        return results

    def _check_freshness(self, issued_unix: int) -> list[ModelFreshness]:
        """Query Open-Meteo static/meta.json endpoints to detect stale model runs."""
        freshness: list[ModelFreshness] = []
        for model_id, url in META_URLS.items():
            try:
                meta = self.http.get_json(
                    url,
                    params={},
                    ttl_seconds=self.cfg.meta_cache_ttl_seconds,
                    call_weight=0.1,
                )
                init_ts = meta.get("last_run_initialisation_time")
                if init_ts is not None:
                    init_int = int(init_ts)
                    age_h = (issued_unix - init_int) / 3600.0
                    is_stale = age_h > self.cfg.stale_after_hours
                    freshness.append(
                        ModelFreshness(
                            model_id=model_id,
                            init_time_utc=init_int,
                            age_hours=round(age_h, 2),
                            is_stale=is_stale,
                        )
                    )
                else:
                    freshness.append(
                        ModelFreshness(model_id, None, None, False, note="missing last_run_initialisation_time")
                    )
            except DriverError as exc:
                freshness.append(
                    ModelFreshness(model_id, None, None, False, note=f"meta check unavailable: {exc}")
                )
        return freshness

    def _fetch_deterministic_points(
        self,
        points: list[SamplePoint],
        target_unix: np.ndarray,
        past_days: int,
        forecast_days: int,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
        """Fetch and median-blend deterministic models for a list of SamplePoints.

        Returns:
            blended_si: dict of variable name -> array shaped (nt, npts) or (nt, nlev, npts).
            spread_si: dict of inter-model spread arrays for key diagnostics.
            models_succeeded: list of deterministic model IDs that returned data.
        """
        pl_vars = _pressure_level_api_vars()
        all_vars = list(FORECAST_SURFACE_VARS) + pl_vars
        nt = target_unix.shape[0]
        npts = len(points)
        nlev = len(PRESSURE_LEVELS_HPA)

        per_model_surf: list[dict[str, np.ndarray]] = []
        per_model_pl: list[dict[str, np.ndarray]] = []
        models_succeeded: list[str] = []

        for model_id in self.cfg.deterministic_models:
            params = {
                "models": model_id,
                "hourly": ",".join(all_vars),
                "past_days": past_days,
                "forecast_days": forecast_days,
                "temperature_unit": "celsius",
                "wind_speed_unit": "ms",
                "precipitation_unit": "mm",
                "timeformat": "unixtime",
                "timezone": "GMT",
                "cell_selection": "nearest",
            }
            try:
                responses = self._batched_get(
                    FORECAST_URL,
                    points,
                    params,
                    ttl_seconds=self.cfg.forecast_cache_ttl_seconds,
                    vars_count=len(all_vars),
                )
            except DriverError:
                continue

            # Collect surface arrays shaped (nt, npts)
            raw_surf: dict[str, np.ndarray] = {
                v: np.full((nt, npts), np.nan, dtype=np.float64) for v in FORECAST_SURFACE_VARS
            }
            pl_temp = np.full((nt, nlev, npts), np.nan, dtype=np.float64)
            pl_rh = np.full((nt, nlev, npts), np.nan, dtype=np.float64)
            pl_u = np.full((nt, nlev, npts), np.nan, dtype=np.float64)
            pl_v = np.full((nt, nlev, npts), np.nan, dtype=np.float64)
            pl_z = np.full((nt, nlev, npts), np.nan, dtype=np.float64)

            for p_idx, item in enumerate(responses):
                hourly = item.get("hourly", {})
                api_times = hourly.get("time", [])
                for v in FORECAST_SURFACE_VARS:
                    raw_surf[v][:, p_idx] = _align_series(api_times, hourly.get(v), target_unix)
                for l_idx, p_hpa in enumerate(PRESSURE_LEVELS_HPA):
                    t_c = _align_series(api_times, hourly.get(f"temperature_{p_hpa}hPa"), target_unix)
                    rh_pct = _align_series(api_times, hourly.get(f"relative_humidity_{p_hpa}hPa"), target_unix)
                    wspd = _align_series(api_times, hourly.get(f"wind_speed_{p_hpa}hPa"), target_unix)
                    wdir = _align_series(api_times, hourly.get(f"wind_direction_{p_hpa}hPa"), target_unix)
                    gph = _align_series(api_times, hourly.get(f"geopotential_height_{p_hpa}hPa"), target_unix)
                    u_l, v_l = _speed_dir_to_uv(np.maximum(0.0, wspd), np.mod(wdir, 360.0))
                    pl_temp[:, l_idx, p_idx] = t_c + 273.15
                    pl_rh[:, l_idx, p_idx] = np.clip(rh_pct / 100.0, 0.0, 1.0)
                    pl_u[:, l_idx, p_idx] = u_l
                    pl_v[:, l_idx, p_idx] = v_l
                    pl_z[:, l_idx, p_idx] = gph

            per_model_surf.append(_convert_surface_to_si(raw_surf))
            per_model_pl.append(
                {
                    "pl_temp": pl_temp,
                    "pl_rh": pl_rh,
                    "pl_u": pl_u,
                    "pl_v": pl_v,
                    "pl_geopotential_m": pl_z,
                }
            )
            models_succeeded.append(model_id)

        if not models_succeeded:
            raise DriverError("All deterministic models failed to return data.")

        blended: dict[str, np.ndarray] = {}
        spread: dict[str, np.ndarray] = {}

        # Median-blend scalar surface fields; vector-blend 10 m winds via (u10, v10)
        surf_keys = sorted(per_model_surf[0].keys())
        for k in surf_keys:
            if k in ("wind_speed_10m", "wind_dir_10m_deg"):
                continue
            stack = np.stack([m[k] for m in per_model_surf], axis=0)
            blended[k] = _nanmedian_safe(stack, axis=0)
            if k in ("temp_2m", "precip", "pressure_msl", "wind_gust_10m"):
                spread[f"{k}_model_spread"] = _nanstd_safe(stack, axis=0)

        wspd10, wdir10 = _uv_to_speed_dir(blended["u10"], blended["v10"])
        blended["wind_speed_10m"] = wspd10
        blended["wind_dir_10m_deg"] = wdir10
        spd_stack = np.stack([m["wind_speed_10m"] for m in per_model_surf], axis=0)
        spread["wind_speed_10m_model_spread"] = _nanstd_safe(spd_stack, axis=0)

        # Median-blend pressure-level profiles
        for k in ("pl_temp", "pl_rh", "pl_u", "pl_v", "pl_geopotential_m"):
            stack = np.stack([m[k] for m in per_model_pl], axis=0)
            blended[k] = _nanmedian_safe(stack, axis=0)
        pl_spd, pl_dir = _uv_to_speed_dir(blended["pl_u"], blended["pl_v"])
        blended["pl_wind_speed"] = pl_spd
        blended["pl_wind_dir_deg"] = pl_dir

        return blended, spread, models_succeeded

    def _fetch_marine_sst(
        self,
        points: list[SamplePoint],
        target_unix: np.ndarray,
        past_days: int,
    ) -> np.ndarray:
        """Fetch hourly marine SST (K) and forward-fill beyond the 8-day marine horizon."""
        params = {
            "hourly": "sea_surface_temperature",
            "past_days": past_days,
            "forecast_days": 8,  # Open-Meteo Marine API maximum forecast horizon
            "timeformat": "unixtime",
            "timezone": "GMT",
            "cell_selection": "sea",
        }
        responses = self._batched_get(
            MARINE_URL,
            points,
            params,
            ttl_seconds=self.cfg.forecast_cache_ttl_seconds,
            vars_count=1,
        )
        nt = target_unix.shape[0]
        npts = len(points)
        sst_k = np.full((nt, npts), np.nan, dtype=np.float64)
        for p_idx, item in enumerate(responses):
            hourly = item.get("hourly", {})
            vals = _align_series(hourly.get("time", []), hourly.get("sea_surface_temperature"), target_unix)
            # Forward-fill slowly varying Southern Ocean SST beyond day 8, backfill any leading NaN
            series = pd.Series(vals).ffill().bfill().to_numpy(dtype=np.float64)
            sst_k[:, p_idx] = series + 273.15
        return sst_k

    def _fetch_ensemble_cities(
        self,
        cities: list[SamplePoint],
        target_unix: np.ndarray,
        past_days: int,
        forecast_days: int,
    ) -> tuple[xr.Dataset, list[str]]:
        """Fetch all ensemble members for cities across ECMWF ENS, GFS ENS, and ICON-EPS."""
        nt = target_unix.shape[0]
        nc = len(cities)
        all_member_ids: list[str] = []
        # Map member_id -> dict[si_var, array(nt, nc)]
        member_data: dict[str, dict[str, np.ndarray]] = {}
        ens_models_ok: list[str] = []

        for model_id in self.cfg.ensemble_models:
            req_vars = list(ENSEMBLE_CORE_VARS) + list(ENSEMBLE_OPTIONAL_VARS)
            params = {
                "models": model_id,
                "hourly": ",".join(req_vars),
                "past_days": past_days,
                "forecast_days": forecast_days,
                "temperature_unit": "celsius",
                "wind_speed_unit": "ms",
                "precipitation_unit": "mm",
                "timeformat": "unixtime",
                "timezone": "GMT",
                "cell_selection": "nearest",
            }
            try:
                responses = self._batched_get(
                    ENSEMBLE_URL,
                    cities,
                    params,
                    ttl_seconds=self.cfg.forecast_cache_ttl_seconds,
                    vars_count=len(req_vars) * 10,
                )
            except DriverError:
                # Retry with core-only variables if an optional variable was rejected by this model
                params["hourly"] = ",".join(ENSEMBLE_CORE_VARS)
                try:
                    responses = self._batched_get(
                        ENSEMBLE_URL,
                        cities,
                        params,
                        ttl_seconds=self.cfg.forecast_cache_ttl_seconds,
                        vars_count=len(ENSEMBLE_CORE_VARS) * 10,
                    )
                    req_vars = list(ENSEMBLE_CORE_VARS)
                except DriverError as exc:
                    print(
                        f"[avw.open_meteo] Deterministic model {model_id} failed: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue


            # Discover member suffixes dynamically from the first city's temperature_2m keys
            first_hourly = responses[0].get("hourly", {})
            pat = re.compile(r"^temperature_2m(?:_member(\d+))?$")
            suffixes: list[tuple[int, str, str]] = []
            for key in first_hourly.keys():
                m = pat.match(key)
                if m:
                    num = int(m.group(1)) if m.group(1) is not None else 0
                    raw_suffix = f"_member{m.group(1)}" if m.group(1) is not None else ""
                    label = f"{model_id}:member{num:02d}"
                    suffixes.append((num, raw_suffix, label))
            suffixes.sort(key=lambda t: t[0])

            if not suffixes:
                continue
            ens_models_ok.append(f"{model_id}_ens({len(suffixes)})")

            for _, raw_suffix, label in suffixes:
                raw_map: dict[str, np.ndarray] = {}
                for v in req_vars:
                    arr = np.full((nt, nc), np.nan, dtype=np.float64)
                    api_key = f"{v}{raw_suffix}"
                    for c_idx, item in enumerate(responses):
                        hourly = item.get("hourly", {})
                        arr[:, c_idx] = _align_series(hourly.get("time", []), hourly.get(api_key), target_unix)
                    raw_map[v] = arr
                member_data[label] = _convert_surface_to_si(raw_map)
                all_member_ids.append(label)

        if not all_member_ids:
            raise DriverError("All ensemble models failed to return member data.")

        # Assemble canonical xarray Dataset with dims (time, city, member)
        n_mem = len(all_member_ids)
        union_vars = sorted({v for md in member_data.values() for v in md.keys()})
        data_vars: dict[str, Any] = {}
        for var in union_vars:
            cube = np.full((nt, nc, n_mem), np.nan, dtype=np.float32)
            for m_idx, mid in enumerate(all_member_ids):
                if var in member_data[mid]:
                    cube[:, :, m_idx] = member_data[mid][var].astype(np.float32)
            attrs = {"units": SI_UNITS.get(var, "")}
            data_vars[var] = (("time", "city", "member"), cube, attrs)

        time_dt = pd.to_datetime(target_unix, unit="s", utc=True).tz_localize(None)
        ds = xr.Dataset(
            data_vars=data_vars,
            coords={
                "time": ("time", time_dt),
                "time_unix": ("time", target_unix.astype(np.int64)),
                "city": ("city", [c.point_id for c in cities]),
                "member": ("member", all_member_ids),
            },
            attrs={"source": "open-meteo-ensemble", "timezone": "UTC"},
        )
        return ds, ens_models_ok

    def _fetch_spinup_cities(
        self,
        cities: list[SamplePoint],
        issued_unix: int,
    ) -> xr.Dataset:
        """Fetch 21-day spin-up hourly series from archived forecast runs (Phase 3 Module H)."""
        spinup_hours = self.cfg.spinup_days * 24
        start_unix = issued_unix - spinup_hours * 3600
        spinup_unix = np.arange(start_unix, issued_unix + 1, 3600, dtype=np.int64)
        start_date = datetime.fromtimestamp(start_unix, tz=timezone.utc).strftime("%Y-%m-%d")
        end_date = datetime.fromtimestamp(issued_unix, tz=timezone.utc).strftime("%Y-%m-%d")

        # Try Historical Forecast API first (archived initial forecast hours); fallback to /v1/forecast past_days
        params_hist = {
            "models": "ecmwf_ifs025",
            "hourly": ",".join(SPINUP_VARS),
            "start_date": start_date,
            "end_date": end_date,
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
            "timeformat": "unixtime",
            "timezone": "GMT",
            "cell_selection": "nearest",
        }
        try:
            responses = self._batched_get(
                HISTORICAL_FORECAST_URL,
                cities,
                params_hist,
                ttl_seconds=self.cfg.forecast_cache_ttl_seconds,
                vars_count=len(SPINUP_VARS),
            )
        except DriverError:
            params_fallback = {
                "models": "ecmwf_ifs025",
                "hourly": ",".join(SPINUP_VARS),
                "past_days": self.cfg.spinup_days + 1,
                "forecast_days": 1,
                "temperature_unit": "celsius",
                "wind_speed_unit": "ms",
                "precipitation_unit": "mm",
                "timeformat": "unixtime",
                "timezone": "GMT",
                "cell_selection": "nearest",
            }
            responses = self._batched_get(
                FORECAST_URL,
                cities,
                params_fallback,
                ttl_seconds=self.cfg.forecast_cache_ttl_seconds,
                vars_count=len(SPINUP_VARS),
            )

        nt = spinup_unix.shape[0]
        nc = len(cities)
        raw_map: dict[str, np.ndarray] = {v: np.full((nt, nc), np.nan, dtype=np.float64) for v in SPINUP_VARS}
        for c_idx, item in enumerate(responses):
            hourly = item.get("hourly", {})
            for v in SPINUP_VARS:
                raw_map[v][:, c_idx] = _align_series(hourly.get("time", []), hourly.get(v), spinup_unix)

        si_map = _convert_surface_to_si(raw_map)
        data_vars = {
            k: (("time_spinup", "city"), arr.astype(np.float32), {"units": SI_UNITS.get(k, "")})
            for k, arr in si_map.items()
        }
        time_dt = pd.to_datetime(spinup_unix, unit="s", utc=True).tz_localize(None)
        return xr.Dataset(
            data_vars=data_vars,
            coords={
                "time_spinup": ("time_spinup", time_dt),
                "time_unix": ("time_spinup", spinup_unix),
                "city": ("city", [c.point_id for c in cities]),
            },
            attrs={"source": "open-meteo-historical-forecast", "spinup_days": self.cfg.spinup_days, "timezone": "UTC"},
        )

    def fetch_live(
        self,
        issue_time: datetime,
        land_bbox_latlon: dict[str, float],
        center_lat: float,
        center_lon: float,
        cities: list[SamplePoint],
    ) -> DriverBundle:
        """Fetch and normalize all live atmospheric drivers into SI xarray Datasets."""
        if issue_time.tzinfo is None:
            issue_utc = issue_time.replace(tzinfo=timezone.utc)
        else:
            issue_utc = issue_time.astimezone(timezone.utc)
        issue_hour = issue_utc.replace(minute=0, second=0, microsecond=0)
        issued_unix = int(issue_hour.timestamp())

        target_unix = issued_unix + np.arange(
            -self.cfg.history_hours, self.cfg.forecast_hours + 1, dtype=np.int64
        ) * 3600
        time_dt = pd.to_datetime(target_unix, unit="s", utc=True).tz_localize(None)

        past_days = int(math.ceil(self.cfg.history_hours / 24.0)) + 1
        forecast_days = int(math.ceil(self.cfg.forecast_hours / 24.0)) + 2

        # 1. Check upstream model freshness
        freshness = self._check_freshness(issued_unix)

        # 2. Fetch 5x5 synoptic grid + city points in one batched multi-coordinate call per model
        grid_spec = build_synoptic_grid(
            land_bbox_latlon, margin_deg=self.cfg.grid_margin_deg, n=self.cfg.grid_n
        )
        primary_points = grid_spec.points + cities
        n_grid = len(grid_spec.points)
        n_cities = len(cities)

        blended_prim, spread_prim, det_models_ok = self._fetch_deterministic_points(
            primary_points, target_unix, past_days=past_days, forecast_days=forecast_days
        )
        sst_prim = self._fetch_marine_sst(primary_points, target_unix, past_days=past_days)
        blended_prim["sst"] = sst_prim

        # 3. Build 5x5 grid_ds and cities_ds
        ny_g = grid_spec.lats.size
        nx_g = grid_spec.lons.size
        nt = target_unix.size
        nlev = len(PRESSURE_LEVELS_HPA)

        grid_vars: dict[str, Any] = {}
        city_vars: dict[str, Any] = {}
        for k, arr in {**blended_prim, **spread_prim}.items():
            unit = SI_UNITS.get(k, SI_UNITS.get(k.replace("_model_spread", ""), ""))
            if arr.ndim == 2:
                grid_vars[k] = (("time", "lat_idx", "lon_idx"), arr[:, :n_grid].reshape(nt, ny_g, nx_g).astype(np.float32), {"units": unit})
                city_vars[k] = (("time", "city"), arr[:, n_grid : n_grid + n_cities].astype(np.float32), {"units": unit})
            elif arr.ndim == 3:
                grid_vars[k] = (("time", "level_hpa", "lat_idx", "lon_idx"), arr[:, :, :n_grid].reshape(nt, nlev, ny_g, nx_g).astype(np.float32), {"units": unit})
                city_vars[k] = (("time", "level_hpa", "city"), arr[:, :, n_grid : n_grid + n_cities].astype(np.float32), {"units": unit})

        common_coords = {
            "time": ("time", time_dt),
            "time_unix": ("time", target_unix),
            "level_hpa": ("level_hpa", np.array(PRESSURE_LEVELS_HPA, dtype=np.int32)),
        }
        grid_ds = xr.Dataset(
            data_vars=grid_vars,
            coords={
                **common_coords,
                "lat_idx": ("lat_idx", np.arange(ny_g, dtype=np.int32)),
                "lon_idx": ("lon_idx", np.arange(nx_g, dtype=np.int32)),
                "lat": ("lat_idx", grid_spec.lats.astype(np.float64)),
                "lon": ("lon_idx", grid_spec.lons.astype(np.float64)),
            },
            attrs={"source": "open-meteo-deterministic-blend", "timezone": "UTC"},
        )
        cities_ds = xr.Dataset(
            data_vars=city_vars,
            coords={
                **common_coords,
                "city": ("city", [c.point_id for c in cities]),
                "city_lat": ("city", [c.lat for c in cities]),
                "city_lon": ("city", [c.lon for c in cities]),
            },
            attrs={"source": "open-meteo-deterministic-blend", "timezone": "UTC"},
        )

        # 4. Compute hourly 400 km upwind probe from centre 850 hPa wind and fetch it
        idx_850 = PRESSURE_LEVELS_HPA.index(850)
        cy = ny_g // 2
        cx = nx_g // 2
        u850_centre = grid_ds["pl_u"].isel(level_hpa=idx_850, lat_idx=cy, lon_idx=cx).to_numpy().astype(np.float64)
        v850_centre = grid_ds["pl_v"].isel(level_hpa=idx_850, lat_idx=cy, lon_idx=cx).to_numpy().astype(np.float64)

        probe_lats, probe_lons, unique_probes, hour_to_probe = compute_hourly_upwind_probe_coords(
            center_lat=center_lat,
            center_lon=center_lon,
            u850_ms=u850_centre,
            v850_ms=v850_centre,
            distance_km=self.cfg.upwind_probe_km,
            quantize_deg=self.cfg.upwind_probe_quantize_deg,
        )
        blended_probe, _, _ = self._fetch_deterministic_points(
            unique_probes, target_unix, past_days=past_days, forecast_days=forecast_days
        )
        sst_probe = self._fetch_marine_sst(unique_probes, target_unix, past_days=past_days)
        blended_probe["sst"] = sst_probe

        t_indices = np.arange(nt)
        probe_vars: dict[str, Any] = {
            "probe_lat": (("time",), probe_lats.astype(np.float32), {"units": "deg"}),
            "probe_lon": (("time",), probe_lons.astype(np.float32), {"units": "deg"}),
        }
        for k, arr in blended_probe.items():
            unit = SI_UNITS.get(k, "")
            if arr.ndim == 2:
                probe_vars[k] = (("time",), arr[t_indices, hour_to_probe].astype(np.float32), {"units": unit})
            elif arr.ndim == 3:
                probe_vars[k] = (
                    ("time", "level_hpa"),
                    arr[t_indices, :, hour_to_probe].astype(np.float32),
                    {"units": unit},
                )
        upwind_probe_ds = xr.Dataset(
            data_vars=probe_vars,
            coords=common_coords,
            attrs={"source": "open-meteo-upwind-probe", "distance_km": self.cfg.upwind_probe_km, "timezone": "UTC"},
        )

        # 5. Fetch city ensembles and pick deterministic 2-D subset
        ensemble_cities_ds, ens_models_ok = self._fetch_ensemble_cities(
            cities, target_unix, past_days=past_days, forecast_days=forecast_days
        )
        all_members = [str(m) for m in ensemble_cities_ds.coords["member"].values.tolist()]
        ens_2d_subset = select_ensemble_subset(
            all_members,
            target_count=self.cfg.ensemble_2d_subset_size,
            seed=self.cfg.ensemble_subset_seed,
        )

        # 6. Fetch 21-day spin-up history for soil & snow state
        spinup_cities_ds = self._fetch_spinup_cities(cities, issued_unix)

        # 7. Evaluate overall status (ok vs degraded)
        degraded_reasons: list[str] = []
        missing_det = [m for m in self.cfg.deterministic_models if m not in det_models_ok]
        if missing_det:
            degraded_reasons.append(f"missing deterministic models: {', '.join(missing_det)}")

        det_ages = [f.age_hours for f in freshness if f.model_id in self.cfg.deterministic_models and f.age_hours is not None]
        if det_ages and min(det_ages) > self.cfg.stale_after_hours:
            degraded_reasons.append(
                f"newest deterministic model run is {min(det_ages):.1f} h old (threshold {self.cfg.stale_after_hours:.1f} h)"
            )

        status = "degraded" if degraded_reasons else "ok"
        degraded_reason = "; ".join(degraded_reasons) if degraded_reasons else None

        return DriverBundle(
            provider_name=self.name,
            issued_at_utc=issued_unix,
            status=status,
            degraded_reason=degraded_reason,
            grid_ds=grid_ds,
            cities_ds=cities_ds,
            upwind_probe_ds=upwind_probe_ds,
            ensemble_cities_ds=ensemble_cities_ds,
            ensemble_2d_members=ens_2d_subset,
            spinup_cities_ds=spinup_cities_ds,
            freshness=freshness,
            drivers_used=det_models_ok + ens_models_ok,
            input_hashes=sorted(self.http.payload_hashes),
            request_stats=self.http.stats.to_dict(),
            attribution=list(self.cfg.attribution),
        )

    def fetch_reanalysis(
        self,
        start_date: str,
        end_date: str,
        points: list[SamplePoint],
    ) -> tuple[xr.Dataset, list[str]]:
        """Fetch hourly ERA5 surface reanalysis for Phase 5 climatology (YYYY-MM-DD)."""
        params = {
            "models": "era5",
            "hourly": ",".join(ARCHIVE_ERA5_VARS),
            "start_date": start_date,
            "end_date": end_date,
            "temperature_unit": "celsius",
            "wind_speed_unit": "ms",
            "precipitation_unit": "mm",
            "timeformat": "unixtime",
            "timezone": "GMT",
            "cell_selection": "nearest",
        }
        # Immutable historical reanalysis is cached indefinitely (ttl_seconds=None)
        responses = self._batched_get(
            ARCHIVE_URL,
            points,
            params,
            ttl_seconds=None,
            vars_count=len(ARCHIVE_ERA5_VARS),
        )

        t0 = int(datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc).timestamp())
        t1_dt = datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc) + timedelta(hours=23)
        t1 = int(t1_dt.timestamp())
        target_unix = np.arange(t0, t1 + 1, 3600, dtype=np.int64)
        nt = target_unix.size
        npts = len(points)

        raw_map: dict[str, np.ndarray] = {v: np.full((nt, npts), np.nan, dtype=np.float64) for v in ARCHIVE_ERA5_VARS}
        for p_idx, item in enumerate(responses):
            hourly = item.get("hourly", {})
            for v in ARCHIVE_ERA5_VARS:
                raw_map[v][:, p_idx] = _align_series(hourly.get("time", []), hourly.get(v), target_unix)

        si_map = _convert_surface_to_si(raw_map)
        data_vars = {
            k: (("time", "point"), arr.astype(np.float32), {"units": SI_UNITS.get(k, "")})
            for k, arr in si_map.items()
        }
        time_dt = pd.to_datetime(target_unix, unit="s", utc=True).tz_localize(None)
        ds = xr.Dataset(
            data_vars=data_vars,
            coords={
                "time": ("time", time_dt),
                "time_unix": ("time", target_unix),
                "point": ("point", [p.point_id for p in points]),
                "lat": ("point", [p.lat for p in points]),
                "lon": ("point", [p.lon for p in points]),
            },
            attrs={"source": "open-meteo-era5", "timezone": "UTC"},
        )
        return ds, sorted(self.http.payload_hashes)
