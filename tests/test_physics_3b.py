"""Analytic unit tests for Phase 3B: Modules D (SEB/Temp), E (Foehn), F (Humidity/Fog), G (Phase/Vis)."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np

from avw.physics.constants import (
    T_FREEZE,
    dewpoint_from_temp_rh,
    mixing_ratio_from_vapor_pressure,
    saturation_vapor_pressure,
    solar_zenith_cos,
    wet_bulb_temperature,
)
from avw.physics.foehn import FoehnParams, UpwindBarrierProfile, compute_foehn_parcel, compute_upwind_barrier_profile
from avw.physics.humidity import compute_humidity_cloud_fog
from avw.physics.precip_vis import (
    KOSCHMIEDER_CONST,
    VIS_MAX_M,
    classify_precipitation_phase,
    compute_visibility_m,
    snow_to_liquid_ratio,
)
from avw.physics.temperature import (
    SEBParams,
    adjust_upwind_temp_to_elevation,
    cold_air_pooling_delta,
    fetch_relaxation_blend,
    simulate_temperature_series,
)


# ---------------------------------------------------------------------------
# Module D — Temperature & Surface Energy Balance
# ---------------------------------------------------------------------------


def test_elevation_adjustment_follows_actual_inversion_profile() -> None:
    """Must follow the sounding (including an inversion), not a hard-coded lapse rate."""
    t2 = np.array([275.0])
    pl_z = np.array([[100.0, 500.0, 1500.0]])
    # Low-level inversion: warmer at 500 m (280 K) than at 100 m (276 K)
    pl_t = np.array([[276.0, 280.0, 274.0]])
    t_300 = adjust_upwind_temp_to_elevation(300.0, t2, pl_z, pl_t)
    assert math.isclose(float(t_300[0]), 278.0, abs_tol=1e-6)


def test_fetch_relaxation_limits_and_cold_air_pooling() -> None:
    """Fetch=0 stays at T_up; long fetch approaches T_eq; pooling cools only clear calm basins."""
    t_coast = fetch_relaxation_blend(283.0, 293.0, fetch_km=0.0, wind_ms=5.0, land_mask=True)
    t_inland = fetch_relaxation_blend(283.0, 293.0, fetch_km=400.0, wind_ms=5.0, land_mask=True, tau_s=10000.0)
    assert math.isclose(float(t_coast), 283.0, abs_tol=1e-9)
    assert float(t_inland) > 292.5

    pool_basin_calm = float(cold_air_pooling_delta(-60.0, 1.0, -180.0, -250.0, True))
    pool_basin_windy = float(cold_air_pooling_delta(-60.0, 12.0, -180.0, -250.0, True))
    pool_ridge = float(cold_air_pooling_delta(-60.0, 1.0, +180.0, +250.0, True))
    pool_day = float(cold_air_pooling_delta(+250.0, 1.0, -180.0, -250.0, True))
    assert pool_basin_calm < -1.5
    assert abs(pool_basin_windy) < 0.05
    assert pool_ridge == 0.0 and pool_day == 0.0


def test_seb_emergent_diurnal_range_and_snow_feedback() -> None:
    """Clear summer inland site develops larger diurnal range than cloudy/snow-covered site."""
    # 72 hours starting Dec 14 00:00 UTC (Southern Hemisphere summer)
    t0 = int(datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc).timestamp())
    ts = t0 + np.arange(72, dtype=np.int64) * 3600

    # Sanity check solar geometry at Valia (-45.69, -123.61): high sun at ~20 UTC (local noon)
    cz = solar_zenith_cos(ts[:24], -45.69, -123.61)
    assert float(cz[20]) > 0.85 and float(cz[8]) < -0.2

    pt = {
        "land_mask": True, "dem_m": 220.0, "albedo": 0.22, "thermal_inertia": 1150.0,
        "z0_m": 0.08, "sky_view_factor": 0.98, "tpi_15km": -120.0, "tpi_45km": -200.0,
        "soil_moisture_init": 0.45, "upwind_fetch_km": np.full(16, 130.0),
    }
    t_up = np.full(72, 286.15)  # constant 13 C marine air!
    rh = np.full(72, 0.70)
    p = np.full(72, 99000.0)
    u = np.full(72, 3.5)
    wdir = np.full(72, 270.0)

    out_clear = simulate_temperature_series(ts, -45.69, -123.61, pt, t_up, rh, p, u, wdir, np.zeros(72))
    out_cloudy = simulate_temperature_series(ts, -45.69, -123.61, pt, t_up, rh, p, u, wdir, np.ones(72))
    out_snow = simulate_temperature_series(
        ts, -45.69, -123.61, pt, np.full(72, 272.15), rh, p, u, wdir, np.zeros(72), snow_depth_m=np.full(72, 0.15)
    )
    out_nosnow = simulate_temperature_series(
        ts, -45.69, -123.61, pt, np.full(72, 272.15), rh, p, u, wdir, np.zeros(72), snow_depth_m=np.zeros(72)
    )

    # Check third day (hours 48..72) after spin-up: clear sky produces substantial emergent diurnal range
    dtr_clear = float(np.max(out_clear.temp_k[48:72]) - np.min(out_clear.temp_k[48:72]))
    dtr_cloudy = float(np.max(out_cloudy.temp_k[48:72]) - np.min(out_cloudy.temp_k[48:72]))
    assert dtr_clear > 6.0
    assert dtr_clear > 2.0 * dtr_cloudy
    # High snow albedo lowers daytime maximum temperature compared to bare ground
    assert float(np.max(out_snow.temp_k[48:72])) < float(np.max(out_nosnow.temp_k[48:72]))


# ---------------------------------------------------------------------------
# Module E — Foehn & Lee Warming
# ---------------------------------------------------------------------------


def test_foehn_warms_and_dries_leeward_city_only_when_crossing_barrier() -> None:
    # Build barrier profile: 1,450 m crest due west (sector 12 = 270 deg), flat 220 m due east (sector 4 = 90 deg)
    crest_h = np.full(16, 220.0)
    crest_h[12] = 1450.0
    profile = UpwindBarrierProfile(crest_height_m=crest_h, crest_distance_km=np.full(16, 75.0), city_elevation_m=220.0)

    # Index 0: strong moist westerly over 1,450 m crest; Index 1: easterly from flat coast
    t0 = np.array([288.15, 288.15])
    rh0 = np.array([0.85, 0.85])
    p0 = np.array([101300.0, 101300.0])
    t_base = np.array([286.8, 286.8])  # ~220 m baseline
    p_city = np.array([98700.0, 98700.0])
    u = np.array([14.0, 14.0])
    wdir = np.array([270.0, 90.0])
    fr = np.array([1.1, 1.1])
    p_oro = np.array([-0.8, 0.0])

    out = compute_foehn_parcel(t0, rh0, p0, t_base, p_city, u, wdir, fr, profile, p_oro_city_mmh=p_oro, params=FoehnParams(0.55))

    # Westerly over 1,450 m ridge produces clear foehn warming, drying, and foehn_index > 0.3
    assert out.delta_temp_k[0] > 1.5
    assert out.delta_q_kgkg[0] < -0.0005
    assert out.foehn_index[0] > 0.3
    assert out.dew_point_k[0] <= out.temp_k[0]

    # Easterly from flat plain has zero foehn
    assert out.delta_temp_k[1] == 0.0
    assert out.foehn_index[1] == 0.0


def test_upwind_barrier_ray_detection() -> None:
    dem = np.full((40, 40), 200.0, dtype=np.float32)
    land = np.ones((40, 40), dtype=bool)
    land[:, :3] = False  # ocean on west edge
    dem[:, 12] = 1350.0  # north-south ridge west of city at ix=25
    prof = compute_upwind_barrier_profile(dem, land, iy=20, ix=25)
    assert math.isclose(float(prof.crest_height_m[12]), 1350.0, abs_tol=1e-3)  # sector 12 = 270 deg (West)
    assert math.isclose(float(prof.crest_height_m[4]), 200.0, abs_tol=1e-3)    # sector 4 = 90 deg (East)


# ---------------------------------------------------------------------------
# Module F — Humidity, Cloud & Radiation Fog
# ---------------------------------------------------------------------------


def test_radiation_fog_builds_calm_clear_night_and_burns_off_after_sunrise() -> None:
    # 12 hours: 6 calm clear saturated night hours -> 6 sunny morning hours
    nt = 12
    t = np.full(nt, 278.15)
    p = np.full(nt, 100000.0)
    e_up = 0.98 * saturation_vapor_pressure(t)
    q_up = mixing_ratio_from_vapor_pressure(e_up, p)

    r_net = np.array([-55, -60, -60, -55, -50, -45, 40, 140, 260, 380, 460, 520], dtype=np.float64)
    sw = np.array([0, 0, 0, 0, 0, 0, 80, 220, 380, 520, 620, 680], dtype=np.float64)
    u10 = np.array([0.8, 0.7, 0.7, 0.8, 0.9, 1.0, 1.5, 2.5, 3.5, 4.0, 4.5, 4.5], dtype=np.float64)
    # Daytime warming lowers RH after sunrise
    t[6:] = np.array([279.0, 281.0, 283.5, 286.0, 288.0, 289.5])

    out = compute_humidity_cloud_fog(
        temp_k=t,
        pressure_sfc_pa=p,
        q_up_kgkg=q_up,
        delta_q_foehn_kgkg=np.zeros(nt),
        foehn_index=np.zeros(nt),
        p_oro_mmh=np.zeros(nt),
        precip_total_mmh=np.zeros(nt),
        latent_flux_wm2=np.zeros(nt),
        net_radiation_wm2=r_net,
        shortwave_wm2=sw,
        wind_10m_ms=u10,
        fetch_km=np.full(nt, 120.0),
        tpi_15km=-150.0,
        drv_cloud_total=np.full(nt, 0.10),
    )

    assert np.all(out.dew_point_k <= t + 1e-9)
    # Fog forms by dawn (hour 5) and burns off by late morning (hour 11)
    assert out.fog_lwc_gm3[5] > 0.10
    assert out.fog_lwc_gm3[11] < 0.01


# ---------------------------------------------------------------------------
# Module G — Precipitation Phase, Snowfall & Visibility
# ---------------------------------------------------------------------------


def test_wet_bulb_bounds_and_precip_phase_including_warm_nose() -> None:
    # Wet-bulb strictly bounded: Td <= Tw <= T; saturated air has Td == Tw == T
    t = np.array([283.15, 274.15, 270.15])
    rh = np.array([0.60, 1.00, 0.85])
    td = dewpoint_from_temp_rh(t, rh)
    tw = wet_bulb_temperature(t, rh, 100000.0)
    assert np.all(tw >= td - 1e-4) and np.all(tw <= t + 1e-4)
    assert math.isclose(float(tw[1]), float(t[1]), abs_tol=1e-3)

    # 5 test cases: dry, warm rain, cold snow, mixed near +0.5 C Tw, freezing rain (warm nose aloft)
    p_mm = np.array([0.0, 3.0, 2.0, 2.0, 2.0])
    t_k = np.array([280.0, 283.0, 270.0, 273.8, 271.5])
    rh_a = np.array([0.70, 0.90, 0.95, 0.96, 0.95])
    p_pa = np.full(5, 99000.0)
    fl = np.array([1500.0, 2000.0, 100.0, 400.0, 1200.0])
    u = np.full(5, 4.0)

    # Build upper-air sounding: only index 4 has a deep +4 C warm nose aloft
    pl_z = np.tile(np.array([600.0, 1200.0, 2000.0]), (5, 1))
    pl_t = np.array([
        [278.0, 274.0, 269.0],
        [280.0, 276.0, 271.0],
        [268.0, 265.0, 260.0],
        [272.0, 269.0, 264.0],
        [277.5, 277.0, 270.0],  # +4.3 C warm nose at 600-1200 m above -1.65 C surface!
    ])

    _, sf, rain, swe, snow_cm, _, ptype = classify_precipitation_phase(
        p_mm, t_k, rh_a, p_pa, fl, elevation_m=220.0, wind_10m_ms=u, pl_geopotential_m=pl_z, pl_temp_k=pl_t
    )
    assert ptype.tolist() == ["none", "rain", "snow", "mixed", "freezingRain"]
    assert np.allclose(rain + swe, p_mm, atol=1e-9)
    assert snow_cm[2] > 1.5 and snow_cm[1] == 0.0
    assert 0.15 < sf[3] < 0.85


def test_koschmieder_visibility_kunkel_fog_snow_and_50km_cap() -> None:
    # Clear dry air hits the 50 km cap
    v_clear = float(compute_visibility_m(0.35, 0.0, 0.0, 0.0, 10.0, 3.0))
    assert math.isclose(v_clear, VIS_MAX_M, abs_tol=1e-6)

    # Kunkel (1984) dense fog (LWC = 0.25 g/m^3 -> beta_fog ~ 42.7 km^-1 -> V ~ 90 m)
    v_fog = float(compute_visibility_m(0.99, 0.25, 0.0, 0.0, 10.0, 1.0))
    expected_kunkel_m = (KOSCHMIEDER_CONST / (144.7 * (0.25**0.88))) * 1000.0
    assert abs(v_fog - expected_kunkel_m) < 25.0

    # Equal liquid equivalent: snow reduces visibility far more than rain
    v_rain = float(compute_visibility_m(0.92, 0.0, 2.0, 0.0, 10.0, 4.0))
    v_snow = float(compute_visibility_m(0.92, 0.0, 0.0, 2.0, 12.0, 4.0))
    assert v_snow < v_rain < 10000.0

    # Colder snow produces higher SLR than wet 0 C snow
    assert float(snow_to_liquid_ratio(263.15)) > float(snow_to_liquid_ratio(273.15))
