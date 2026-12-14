"""Offline unit tests for Phase 5 climatology, target validation, and calibration report."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

from avw.climatology.reanalysis import (
    build_daily_climatology_json,
    check_calibration_bounds,
    run_reanalysis_backtest,
    write_and_validate_climatology,
)
from avw.climatology.report import (
    compute_valia_metrics,
    evaluate_targets,
    render_calibration_report,
)
from avw.drivers.base import DriverProvider, SamplePoint
from avw.geo import GeoFrame


class _MockERA5Provider(DriverProvider):
    """Fast synthetic 45°S maritime ERA5 provider covering leap and non-leap years."""

    @property
    def name(self) -> str:
        return "mock_era5"

    def fetch_live(self, issue_time, land_bbox_latlon, center_lat, center_lon, cities):
        raise NotImplementedError

    def fetch_reanalysis(self, start_date: str, end_date: str, points: list[SamplePoint]):
        t0 = int(datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc).timestamp())
        t1 = int(datetime.fromisoformat(end_date).replace(tzinfo=timezone.utc).timestamp()) + 23 * 3600
        ts = np.arange(t0, t1 + 1, 3600, dtype=np.int64)
        nt = ts.size
        npts = len(points)

        # Synthetic Southern Hemisphere 45°S seasonal cycle (warm Jan/Feb, cold Jul/Aug)
        dt_day = ts.astype("datetime64[s]").astype("datetime64[D]")
        yr_start = dt_day.astype("datetime64[Y]").astype("datetime64[D]")
        doy = (dt_day - yr_start).astype(np.float64) + 1.0
        t_season = 283.15 + 5.5 * np.cos(2.0 * np.pi * (doy - 20.0) / 365.25)
        # Westerly marine flow with periodic rain pulses every 4 days
        precip_h = np.where((np.arange(nt) % 96) < 12, 0.35, 0.0)

        def _tile(arr_1d: np.ndarray) -> np.ndarray:
            return np.tile(arr_1d[:, None], (1, npts)).astype(np.float32)

        time_dt = pd.to_datetime(ts, unit="s", utc=True).tz_localize(None)
        ds = xr.Dataset(
            data_vars={
                "temp_2m": (("time", "point"), _tile(t_season)),
                "rh_2m": (("time", "point"), _tile(np.full(nt, 0.80))),
                "pressure_msl": (("time", "point"), _tile(np.full(nt, 101200.0))),
                "u10": (("time", "point"), _tile(np.full(nt, 8.5))),
                "v10": (("time", "point"), _tile(np.full(nt, 0.5))),
                "wind_gust_10m": (("time", "point"), _tile(np.full(nt, 12.0))),
                "cloud_total": (("time", "point"), _tile(np.full(nt, 0.55))),
                "cloud_low": (("time", "point"), _tile(np.full(nt, 0.40))),
                "cloud_mid": (("time", "point"), _tile(np.full(nt, 0.30))),
                "cloud_high": (("time", "point"), _tile(np.full(nt, 0.20))),
                "precip": (("time", "point"), _tile(precip_h)),
                "shortwave_rad": (("time", "point"), _tile(np.full(nt, 180.0))),
            },
            coords={
                "time": ("time", time_dt),
                "time_unix": ("time", ts),
                "point": ("point", [p.point_id for p in points]),
            },
        )
        return ds, ["0" * 64]


def _make_mini_terrain() -> tuple[GeoFrame, dict[str, np.ndarray]]:
    """Small 60x40 synthetic island with a 1,300 m west coastal ridge and Valia lee basin."""
    frame = GeoFrame.from_image_size(60, 40, 60.0, -45.0, -123.4, grid_spacing_km=1.0)
    ny, nx = frame.ny, frame.nx
    lat_2d, lon_2d = frame.grid_latlon_2d()

    land = np.zeros((ny, nx), dtype=bool)
    land[4:36, 6:54] = True
    west_coast = np.zeros((ny, nx), dtype=bool)
    west_coast[4:36, 6] = True

    xx = np.arange(nx, dtype=np.float32)[None, :]
    dem = np.where(land, 220.0 + 1080.0 * np.exp(-0.5 * ((xx - 20.0) / 5.0) ** 2), 0.0).astype(np.float32)

    terrain = {
        "lat": lat_2d.astype(np.float32),
        "lon": lon_2d.astype(np.float32),
        "land_mask": land,
        "west_coast_mask": west_coast,
        "dem_m": dem,
        "z0_m": np.where(land, 0.08, 0.0002).astype(np.float32),
        "albedo": np.where(land, 0.22, 0.07).astype(np.float32),
        "thermal_inertia": np.where(land, 1150.0, 1600.0).astype(np.float32),
        "soil_moisture_init": np.where(land, 0.55, 1.0).astype(np.float32),
        "slope_rad": np.zeros((ny, nx), dtype=np.float32),
        "aspect_rad": np.zeros((ny, nx), dtype=np.float32),
        "tpi_3km": np.zeros((ny, nx), dtype=np.float32),
        "tpi_15km": np.where(land, -120.0, 0.0).astype(np.float32),
        "tpi_45km": np.where(land, -180.0, 0.0).astype(np.float32),
        "dist_to_coast_km": np.where(land, 20.0, 0.0).astype(np.float32),
        "upwind_fetch_km": np.full((16, ny, nx), 25.0, dtype=np.float32),
        "sky_view_factor": np.ones((ny, nx), dtype=np.float32),
    }
    return frame, terrain


def test_calibration_bounds_enforcement() -> None:
    calib = yaml.safe_load(Path("config/calibration.yml").read_text(encoding="utf-8"))["parameters"]
    check_calibration_bounds(calib)

    bad = json.loads(json.dumps(calib))
    bad["foehn_mixing_efficiency"]["value"] = 0.95  # outside [0.30, 0.80]
    with pytest.raises(ValueError, match="foehn_mixing_efficiency"):
        check_calibration_bounds(bad)


def test_reanalysis_backtest_climatology_schema_and_report(tmp_path: Path) -> None:
    """Run 2-year mock ERA5 backtest (including leap year 2024), validate 366-day JSON & report."""
    frame, terrain = _make_mini_terrain()
    calib = yaml.safe_load(Path("config/calibration.yml").read_text(encoding="utf-8"))["parameters"]
    targets = yaml.safe_load(Path("config/targets.yml").read_text(encoding="utf-8"))

    # Place Valia in the lee basin (east of ridge at ix=20 -> ix=38 -> map u ~ 1 - 38/60 = 0.367)
    cities_cfg = [
        {"id": "valia", "utcOffsetSeconds": -28800, "mapUV": [0.367, 0.50]},
    ]

    backtests = run_reanalysis_backtest(
        provider=_MockERA5Provider(),
        terrain=terrain,
        terrain_sha256="test_sha_p5",
        frame=frame,
        cities_cfg=cities_cfg,
        calibration_params=calib,
        start_year=2023,
        end_year=2024,  # 2024 is a leap year -> tests DOY 366!
        cache_dir=tmp_path / "phys_cache",
        pace_seconds_on_miss=0.0,
        include_windward_test=True,
    )

    assert "valia" in backtests and "windward_test" in backtests
    valia_bt = backtests["valia"]
    assert 720 <= len(valia_bt.dates) <= 731

    # Build & validate 366-day Schema 1 climatology JSON
    clim = build_daily_climatology_json(valia_bt)
    out_json = write_and_validate_climatology(clim, tmp_path / "valia.json")
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(loaded["daily"]) == 366
    assert loaded["daily"][0]["doy"] == 1 and loaded["daily"][-1]["doy"] == 366
    assert loaded["years"] == [2023, 2024]

    # Compute metrics, check all Section 8 targets, and render Markdown report
    metrics = compute_valia_metrics(valia_bt, backtests["windward_test"])
    checks = evaluate_targets(metrics, targets)
    assert len(checks) == len(targets["targets"])
    # Rain shadow must hold on synthetic ridge (windward wetter than lee basin)
    assert metrics["rain_shadow_ratio"] > 1.2

    report_md = render_calibration_report(valia_bt, backtests["windward_test"], metrics, checks, calib, precip_cal=None)
    assert "# Avirian Weather — Phase 5 Calibration Report" in report_md
    assert "## Section 8 Climate Target Validation (Valia)" in report_md
    assert "## Monthly Climatology — Valia" in report_md
    assert "## Monthly Climatology — Windward-Coast Test Point" in report_md
