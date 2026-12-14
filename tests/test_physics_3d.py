"""Unit tests for Phase 3D: Modules K (Air Quality), L (Uncertainty), and M (ConditionCode)."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import xarray as xr

from avw.airquality.model import compute_air_quality, compute_eaqi_class
from avw.physics.condition import VALID_CONDITION_CODES, classify_hourly_condition, summarize_daily_condition
from avw.physics.foehn import UpwindBarrierProfile
from avw.physics.orographic import LTOPTransferTable, TRANSFER_NM_BINS, TRANSFER_SECTORS_DEG, TRANSFER_SPEED_BINS_MS
from avw.physics.soil_snow import make_initial_state
from avw.physics.uncertainty import (
    brier_score,
    compute_daily_uncertainty_for_indices,
    reliability_diagram,
    run_city_ensemble_physics,
)
from avw.physics.upstream import reconstruct_upstream_from_surface


# ---------------------------------------------------------------------------
# Module K — Air Quality & Official EEA EAQI Breakpoints
# ---------------------------------------------------------------------------


def test_eaqi_breakpoints_all_six_bands_and_dominant_pollutant() -> None:
    """Verify revised EEA hourly EAQI classes 1..6 and dominant pollutant selection."""
    # 6 test hours hitting bands 1..6 via distinct pollutants
    pm25 = np.array([2.0, 8.0, 2.0, 2.0, 2.0, 150.0])   # band 1, 2, 1, 1, 1, 6
    pm10 = np.array([6.0, 10.0, 60.0, 10.0, 10.0, 20.0])  # band 1, 1, 3, 1, 1, 2
    o3 = np.array([30.0, 30.0, 30.0, 140.0, 30.0, 30.0])  # band 1, 1, 1, 4, 1, 1
    no2 = np.array([1.0, 1.0, 1.0, 1.0, 120.0, 1.0])      # band 1, 1, 1, 1, 5, 1
    so2 = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.3])        # band 1 everywhere

    eaqi, dom = compute_eaqi_class(pm25, pm10, o3, no2, so2)
    assert eaqi.tolist() == [1, 2, 3, 4, 5, 6]
    # Hour 0: O3=30/60=0.50 > PM2.5=2/5=0.40 = PM10=6/15=0.40 -> o3 dominant
    assert dom.tolist() == ["o3", "pm25", "pm10", "o3", "no2", "pm25"]


def test_air_quality_marine_bounds_sea_salt_and_splitmix_determinism() -> None:
    t0 = int(datetime(2026, 8, 20, 0, 0, tzinfo=timezone.utc).timestamp())  # Austral winter (high O3)
    ts = t0 + np.arange(48, dtype=np.int64) * 3600
    u_calm = np.full(48, 2.0)
    u_gale = np.full(48, 18.0)
    zero = np.zeros(48)

    aq_calm = compute_air_quality("valia", ts, u_calm, zero, zero, dist_to_coast_km=58.0)
    aq_calm_2 = compute_air_quality("valia", ts, u_calm, zero, zero, dist_to_coast_km=58.0)
    aq_gale = compute_air_quality("valia", ts, u_gale, zero, zero, dist_to_coast_km=58.0)
    aq_other = compute_air_quality("port_west", ts, u_calm, zero, zero, dist_to_coast_km=58.0)

    # Exact determinism & distinct city keying
    assert np.array_equal(aq_calm.pm10, aq_calm_2.pm10)
    assert not np.array_equal(aq_calm.pm10, aq_other.pm10)

    # Strict prompt background bounds
    for aq in (aq_calm, aq_gale):
        assert float(aq.pm25.min()) >= 1.0 and float(aq.pm25.max()) <= 6.0
        assert float(aq.pm10.min()) >= 3.0 and float(aq.pm10.max()) <= 25.0
        assert float(aq.o3.min()) >= 20.0 and float(aq.o3.max()) <= 45.0
        assert float(aq.no2.max()) < 3.0
        assert float(aq.so2.max()) < 1.0
        assert np.all(aq.pm25 <= aq.pm10)

    # Sea salt grows markedly with wind speed -> PM10 higher in gale than calm
    assert float(aq_gale.pm10.mean()) > float(aq_calm.pm10.mean()) + 8.0


# ---------------------------------------------------------------------------
# Module M — Condition Code Priority Table
# ---------------------------------------------------------------------------


def test_condition_code_priority_hierarchy_and_valid_set() -> None:
    """Verify priority: thunder > freezingRain > sleet > snow > rain > fog > windy > sky."""
    cld = np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8, 0.7, 0.2, 0.1, 0.05, 0.25, 0.50, 0.75, 0.95])
    p = np.array([5.0, 2.0, 2.0, 4.0, 1.0, 0.1, 9.0, 3.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    pt = np.array([
        "rain", "freezingRain", "sleet", "snow", "snow", "snow",
        "rain", "rain", "rain", "none", "none", "none", "none", "none", "none", "none",
    ], dtype=object)
    swe = np.array([0.0, 0.0, 1.0, 4.0, 1.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    scm = np.array([0.0, 0.0, 0.5, 4.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    vis = np.array([5000, 3000, 2000, 800, 1500, 4000, 2000, 6000, 8000, 400, 20000, 40000, 40000, 40000, 40000, 40000], dtype=float)
    u10 = np.array([8, 6, 6, 8, 5, 4, 10, 7, 4, 1, 15.0, 3, 3, 3, 3, 3], dtype=float)
    gust = np.array([15, 10, 10, 14, 9, 7, 18, 12, 7, 2, 23.0, 5, 5, 5, 5, 5], dtype=float)
    cape = np.array([600, 0, 0, 0, 0, 0, 0, 200, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)

    codes = classify_hourly_condition(cld, p, pt, swe, scm, vis, u10, gust, cape)
    assert set(codes.tolist()).issubset(VALID_CONDITION_CODES)
    assert codes.tolist() == [
        "thunderstorms",
        "freezingRain",
        "sleet",
        "heavySnow",
        "snow",
        "flurries",
        "heavyRain",
        "showers",
        "drizzle",
        "fog",
        "windy",
        "clear",
        "mostlyClear",
        "partlyCloudy",
        "mostlyCloudy",
        "cloudy",
    ]

    # Daily headline prioritizes thunderstorm over clear afternoon
    daily = summarize_daily_condition(
        np.array(["clear", "clear", "thunderstorms", "mostlyClear"], dtype=object),
        np.array([0.05, 0.05, 0.90, 0.20]),
        np.array([True, True, True, True]),
        daily_precip_mm=4.0,
        daily_snowfall_cm=0.0,
    )
    assert daily == "thunderstorms"


# ---------------------------------------------------------------------------
# Module L — Ensemble Uncertainty & Calibration Metrics
# ---------------------------------------------------------------------------


def test_ensemble_quantiles_precip_prob_and_trailing_nan_handling() -> None:
    """Verify P10<=P90, exact precipProbPct (0.1 mm/h and 0.2 mm/day), and NaN member resilience."""
    nt, nm = 24, 10
    t0 = int(datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc).timestamp())
    ts = t0 + np.arange(nt, dtype=np.int64) * 3600

    # Construct 10 synthetic ensemble members with known temperature spread and 4/10 wet members
    temp_2m = np.full((nt, nm), 283.15) + np.linspace(-2.0, +2.0, nm)[None, :]
    precip = np.zeros((nt, nm))
    precip[:, :4] = 0.5  # 4 of 10 members have 0.5 mm/h (>= 0.1 mm/h -> 40%)

    # Simulate ICON-EPS expiring for the last 2 members on hours 12..23 (NaNs)
    temp_2m[12:, 8:] = np.nan
    precip[12:, 8:] = np.nan

    ens_ds = xr.Dataset(
        data_vars={
            "temp_2m": (("time", "member"), temp_2m),
            "rh_2m": (("time", "member"), np.full((nt, nm), 0.80)),
            "pressure_msl": (("time", "member"), np.full((nt, nm), 101200.0)),
            "u10": (("time", "member"), np.full((nt, nm), 6.0)),
            "v10": (("time", "member"), np.zeros((nt, nm))),
            "wind_gust_10m": (("time", "member"), np.full((nt, nm), 9.0)),
            "cloud_total": (("time", "member"), np.full((nt, nm), 0.50)),
            "precip": (("time", "member"), precip),
            "shortwave_rad": (("time", "member"), np.full((nt, nm), 150.0)),
            "cape": (("time", "member"), np.zeros((nt, nm))),
            "freezing_level_m": (("time", "member"), np.full((nt, nm), 1800.0)),
        },
        coords={"time": np.arange(nt), "time_unix": ("time", ts), "member": [f"m{i}" for i in range(nm)]},
    )

    pt = {
        "land_mask": True, "dem_m": 220.0, "albedo": 0.22, "thermal_inertia": 1150.0,
        "z0_m": 0.08, "sky_view_factor": 0.98, "tpi_3km": -10.0, "tpi_15km": -100.0,
        "tpi_45km": -150.0, "slope_rad": 0.01, "aspect_rad": 0.0,
        "soil_moisture_init": 0.55, "upwind_fetch_km": np.full(16, 120.0),
    }
    # Zero orographic unit_rate table so hourly precip equals member synoptic precip exactly
    tbl = LTOPTransferTable(
        city_ids=("valia",),
        sectors_deg=TRANSFER_SECTORS_DEG,
        speed_bins_ms=TRANSFER_SPEED_BINS_MS,
        nm_bins=TRANSFER_NM_BINS,
        unit_rate=np.zeros((1, 16, TRANSFER_SPEED_BINS_MS.size, TRANSFER_NM_BINS.size)),
        h_ref_m=1250.0,
        cache_key="test",
    )
    barrier = UpwindBarrierProfile(crest_height_m=np.full(16, 220.0), crest_distance_km=np.zeros(16), city_elevation_m=220.0)
    det_up = reconstruct_upstream_from_surface(
        ts, np.full(nt, 283.15), np.full(nt, 0.80), np.full(nt, 101200.0), np.full(nt, 6.0), np.zeros(nt)
    )

    out = run_city_ensemble_physics(
        city_id="valia",
        lat_deg=-45.69,
        lon_deg=-123.61,
        point_terrain=pt,
        barrier_profile=barrier,
        transfer_table=tbl,
        ensemble_city_ds=ens_ds,
        det_upstream=det_up,
        det_temp_c=np.full(nt, 10.0),
        det_gust_ms=np.full(nt, 8.0),
        det_precip_mm=np.full(nt, 0.2),
        spinup_state=make_initial_state(283.15, 0.55),
    )

    assert np.all(np.isfinite(out.temp_p10_c)) and np.all(np.isfinite(out.temp_p90_c))
    assert np.all(out.temp_p10_c < out.temp_p90_c)
    # Hours 0..11: 4 of 10 valid members wet -> 40%
    assert math.isclose(float(out.precip_prob_pct[0]), 40.0, abs_tol=1e-6)
    # Hours 12..23: 4 of 8 valid members wet (2 trailing NaNs excluded) -> 50%
    assert math.isclose(float(out.precip_prob_pct[12]), 50.0, abs_tol=1e-6)

    daily_u = compute_daily_uncertainty_for_indices(out, np.arange(24, dtype=np.int32), 14.0, 6.0)
    assert daily_u["tMaxP10C"] < daily_u["tMaxP90C"]
    assert daily_u["tMinP10C"] < daily_u["tMinP90C"]
    # 4 of 8 members with >= 12 valid hours have > 0.2 mm/day -> 50% (members 8-9 had 12 valid hours, 0 mm -> 4/10 = 40%)
    assert math.isclose(daily_u["precipProbPct"], 40.0, abs_tol=1e-6)


def test_brier_score_and_reliability_diagram() -> None:
    probs = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    obs = np.array([False, False, True, True, True])
    bs = brier_score(probs, obs)
    # Exact: (0^2 + 0.1^2 + 0.5^2 + 0.1^2 + 0^2) / 5 = 0.27 / 5 = 0.054
    assert math.isclose(bs, 0.054, abs_tol=1e-9)
    rel = reliability_diagram(probs, obs, n_bins=5)
    assert len(rel) == 5
    assert sum(int(r["count"]) for r in rel) == 5
