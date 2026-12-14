"""Offline unit tests for Phase 2 atmospheric drivers (mocked HTTP transport)."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from avw.drivers.base import DriverError, SamplePoint, select_ensemble_subset
from avw.drivers.cache import CachedHttpClient
from avw.drivers.open_meteo import (
    ARCHIVE_ERA5_VARS,
    ENSEMBLE_CORE_VARS,
    FORECAST_SURFACE_VARS,
    PRESSURE_LEVELS_HPA,
    OpenMeteoConfig,
    OpenMeteoProvider,
)
from avw.drivers.sampling import build_synoptic_grid, compute_hourly_upwind_probe_coords


def test_synoptic_grid_and_upwind_probe_geometry() -> None:
    bbox = {"lat_south": -48.0, "lat_north": -42.0, "lon_west": -130.0, "lon_east": -118.0}
    grid = build_synoptic_grid(bbox, margin_deg=3.0, n=5)
    assert len(grid.points) == 25
    assert math.isclose(float(grid.lats[0]), -51.0)
    assert math.isclose(float(grid.lats[-1]), -39.0)
    assert math.isclose(float(grid.lons[0]), -133.0)
    assert math.isclose(float(grid.lons[-1]), -115.0)

    # Pure westerly wind (u = +15 m/s, v = 0) -> upwind probe must be ~400 km WEST (more negative lon)
    u = np.array([15.0, 0.0, 0.1], dtype=np.float64)
    v = np.array([0.0, 15.0, 0.0], dtype=np.float64)  # t=1 is southerly -> probe to South
    plats, plons, unique_pts, idx = compute_hourly_upwind_probe_coords(
        center_lat=-45.0, center_lon=-123.4, u850_ms=u, v850_ms=v, distance_km=400.0
    )
    assert plons[0] < -128.0 and abs(plats[0] - (-45.0)) < 0.2
    assert plats[1] < -48.2 and abs(plons[1] - (-123.4)) < 0.1
    # Calm wind at t=2 falls back to westerly -> same unique quantized probe as t=0
    assert idx[2] == idx[0]
    assert len(unique_pts) == 2


def test_select_ensemble_subset_is_deterministic_and_balanced() -> None:
    members = (
        [f"ecmwf_ifs025:member{i:02d}" for i in range(51)]
        + [f"gfs_seamless:member{i:02d}" for i in range(31)]
        + [f"icon_seamless:member{i:02d}" for i in range(40)]
    )
    s1 = select_ensemble_subset(members, target_count=12, seed=0x1234)
    s2 = select_ensemble_subset(members, target_count=12, seed=0x1234)
    assert s1 == s2
    assert len(s1) == 12
    assert len(set(s1)) == 12
    # Must contain 4 members from each of the 3 models
    counts = {m: sum(1 for x in s1 if x.startswith(m)) for m in ("ecmwf_ifs025", "gfs_seamless", "icon_seamless")}
    assert counts == {"ecmwf_ifs025": 4, "gfs_seamless": 4, "icon_seamless": 4}


def test_cache_and_retry_backoff_on_429_and_503(tmp_path: Path) -> None:
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "2"}, text="rate limited")
        if calls["n"] == 2:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(200, json={"ok": True, "val": 42})

    transport = httpx.MockTransport(handler)
    client = CachedHttpClient(
        cache_dir=tmp_path / "cache",
        max_retries=4,
        transport=transport,
        sleep_fn=sleeps.append,
    )
    res1 = client.get_json("https://example.test/api", {"b": 2, "a": 1}, ttl_seconds=600)
    assert res1 == {"ok": True, "val": 42}
    assert calls["n"] == 3
    assert len(sleeps) == 2 and sleeps[0] == 2.0
    assert client.stats.retries == 2

    # Second call with differently ordered params must hit disk cache (0 new HTTP requests)
    res2 = client.get_json("https://example.test/api", {"a": 1, "b": 2}, ttl_seconds=600)
    assert res2 == res1
    assert calls["n"] == 3
    assert client.stats.cache_hits == 1
    assert len(client.payload_hashes) == 1
    client.close()


def _make_mock_open_meteo_transport(issued_unix: int, stale_meta: bool = False) -> httpx.MockTransport:
    """Build a synthetic Open-Meteo HTTP responder covering all Phase 2 endpoints."""
    # Covers -22 days to +12 days around issued_unix
    all_times = np.arange(issued_unix - 22 * 86400, issued_unix + 12 * 86400, 3600, dtype=np.int64).tolist()
    n_t = len(all_times)

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        qp = dict(request.url.params)

        if url_str.endswith("static/meta.json"):
            age_s = 24 * 3600 if stale_meta else 3 * 3600
            return httpx.Response(200, json={"last_run_initialisation_time": issued_unix - age_s})

        lats = [float(x) for x in qp.get("latitude", "-45.0").split(",")]
        lons = [float(x) for x in qp.get("longitude", "-123.4").split(",")]
        model = qp.get("models", "ecmwf_ifs025")
        hourly_req = [v for v in qp.get("hourly", "").split(",") if v]

        # Give each model a slight deterministic temperature offset to test median & spread
        model_temp_offset = {"ecmwf_ifs025": 0.0, "gfs_seamless": 1.0, "icon_seamless": -1.0}.get(model, 0.0)

        items: list[dict[str, Any]] = []
        for lat, lon in zip(lats, lons):
            if "marine-api.open-meteo.com" in url_str:
                # Simulate 8-day marine limit by truncating tail
                t_m = [t for t in all_times if t <= issued_unix + 8 * 86400]
                items.append(
                    {
                        "latitude": lat,
                        "longitude": lon,
                        "hourly": {"time": t_m, "sea_surface_temperature": [11.5] * len(t_m)},
                    }
                )
            elif "ensemble-api.open-meteo.com" in url_str:
                hourly: dict[str, Any] = {"time": all_times}
                for m_idx in range(5):  # 5 synthetic members per model -> 15 total
                    suf = "" if m_idx == 0 else f"_member{m_idx:02d}"
                    for v in hourly_req:
                        if v == "temperature_2m":
                            hourly[f"{v}{suf}"] = [10.0 + model_temp_offset + 0.5 * m_idx] * n_t
                        elif v == "wind_direction_10m":
                            hourly[f"{v}{suf}"] = [270.0] * n_t
                        elif v == "pressure_msl" or v == "surface_pressure":
                            hourly[f"{v}{suf}"] = [1012.0] * n_t
                        elif v == "relative_humidity_2m":
                            hourly[f"{v}{suf}"] = [80.0] * n_t
                        elif v == "snowfall":
                            hourly[f"{v}{suf}"] = [0.0] * n_t
                        else:
                            hourly[f"{v}{suf}"] = [1.0] * n_t
                items.append({"latitude": lat, "longitude": lon, "hourly": hourly})
            else:
                hourly = {"time": all_times}
                for v in hourly_req:
                    if v == "temperature_2m" or v.startswith("temperature_"):
                        hourly[v] = [10.0 + model_temp_offset] * n_t
                    elif v == "dew_point_2m":
                        hourly[v] = [7.0] * n_t
                    elif v == "relative_humidity_2m" or v.startswith("relative_humidity_"):
                        hourly[v] = [80.0] * n_t
                    elif v in ("pressure_msl", "surface_pressure"):
                        hourly[v] = [1013.2] * n_t
                    elif v.startswith("cloud_cover"):
                        hourly[v] = [50.0] * n_t
                    elif v == "snowfall":
                        hourly[v] = [1.0] * n_t  # 1 cm -> 0.01 m in SI
                    elif v.startswith("wind_direction_"):
                        # Test 355 / 5 deg wrap-around safety across models
                        hourly[v] = [355.0 if model == "ecmwf_ifs025" else 5.0 if model == "gfs_seamless" else 0.0] * n_t
                    elif v.startswith("wind_speed_"):
                        hourly[v] = [10.0] * n_t
                    elif v.startswith("geopotential_height_"):
                        hourly[v] = [1450.0] * n_t
                    else:
                        hourly[v] = [2.0] * n_t
                items.append({"latitude": lat, "longitude": lon, "hourly": hourly})

        body = items[0] if len(items) == 1 else items
        return httpx.Response(200, text=json.dumps(body))

    return httpx.MockTransport(handler)


def test_open_meteo_provider_live_and_reanalysis_si_normalization(tmp_path: Path) -> None:
    issue_dt = datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc)
    issued_unix = int(issue_dt.timestamp())

    client = CachedHttpClient(
        cache_dir=tmp_path / "cache",
        transport=_make_mock_open_meteo_transport(issued_unix, stale_meta=False),
        sleep_fn=lambda _: None,
    )
    cfg = OpenMeteoConfig(cache_dir=str(tmp_path / "cache"), ensemble_2d_subset_size=12)
    provider = OpenMeteoProvider(cfg, http_client=client)

    bbox = {"lat_south": -48.2, "lat_north": -41.8, "lon_west": -130.0, "lon_east": -117.7}
    valia = [SamplePoint("valia", -45.6914, -123.6137, "city")]

    bundle = provider.fetch_live(issue_dt, bbox, -45.0, -123.4, valia)

    assert bundle.status == "ok"
    assert bundle.degraded_reason is None
    assert bundle.grid_ds.sizes["time"] == 289  # -48 h .. +240 h inclusive
    assert bundle.grid_ds.sizes["lat_idx"] == 5 and bundle.grid_ds.sizes["lon_idx"] == 5
    assert bundle.grid_ds.sizes["level_hpa"] == len(PRESSURE_LEVELS_HPA)
    assert bundle.ensemble_cities_ds.sizes["member"] == 15
    assert len(bundle.ensemble_2d_members) == 12
    assert bundle.spinup_cities_ds.sizes["time_spinup"] == 21 * 24 + 1

    # Verify SI conversions: T2m median of (9, 10, 11 C) = 10 C = 283.15 K
    t2m = float(bundle.cities_ds["temp_2m"].sel(city="valia").isel(time=48))
    assert math.isclose(t2m, 283.15, abs_tol=1e-2)
    # Verify inter-model spread captured (std of 9, 10, 11 = sqrt(2/3) ~ 0.8165 K)
    t_spread = float(bundle.cities_ds["temp_2m_model_spread"].sel(city="valia").isel(time=48))
    assert math.isclose(t_spread, math.sqrt(2.0 / 3.0), abs_tol=1e-2)
    # Verify MSLP hPa -> Pa, snowfall cm -> m, RH % -> [0, 1]
    assert math.isclose(float(bundle.cities_ds["pressure_msl"].sel(city="valia").isel(time=48)), 101320.0, rel_tol=1e-4)
    assert math.isclose(float(bundle.cities_ds["snowfall_m"].sel(city="valia").isel(time=48)), 0.01, abs_tol=1e-5)
    assert math.isclose(float(bundle.cities_ds["rh_2m"].sel(city="valia").isel(time=48)), 0.80, abs_tol=1e-4)
    # Verify wrap-around wind direction blend of (355°, 0°, 5°) stays near 0°/360° (not 120°!)
    wdir = float(bundle.cities_ds["wind_dir_10m_deg"].sel(city="valia").isel(time=48))
    assert wdir < 2.0 or wdir > 358.0
    # Verify marine SST forward-filled past day 8 through +240 h (no NaN at end)
    assert np.all(np.isfinite(bundle.cities_ds["sst"].to_numpy()))

    # Verify ERA5 reanalysis endpoint
    era5_ds, hashes = provider.fetch_reanalysis("2026-12-01", "2026-12-03", valia)
    assert era5_ds.sizes["time"] == 72
    assert "temp_2m" in era5_ds
    assert len(hashes) >= 1
    client.close()


def test_stale_model_runs_flag_degraded(tmp_path: Path) -> None:
    issue_dt = datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc)
    issued_unix = int(issue_dt.timestamp())

    client = CachedHttpClient(
        cache_dir=tmp_path / "cache",
        transport=_make_mock_open_meteo_transport(issued_unix, stale_meta=True),
        sleep_fn=lambda _: None,
    )
    cfg = OpenMeteoConfig(cache_dir=str(tmp_path / "cache"), stale_after_hours=18.0)
    provider = OpenMeteoProvider(cfg, http_client=client)
    bbox = {"lat_south": -48.2, "lat_north": -41.8, "lon_west": -130.0, "lon_east": -117.7}
    valia = [SamplePoint("valia", -45.6914, -123.6137, "city")]

    bundle = provider.fetch_live(issue_dt, bbox, -45.0, -123.4, valia)
    assert bundle.status == "degraded"
    assert bundle.degraded_reason is not None and "24.0 h old" in bundle.degraded_reason
    client.close()
