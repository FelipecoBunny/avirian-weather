"""Analytic unit tests for Phase 3C: Modules H (Soil/Snow), I (Pressure/Apparent), J (Rad/UV)."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np

from avw.physics.constants import G, R_D, T_FREEZE
from avw.physics.pressure_apparent import (
    apparent_temp_bom_c,
    compute_apparent_temperature_k,
    pressure_tendency_3h,
    station_pressure_hypsometric,
    wind_chill_jagti_c,
)
from avw.physics.radiation_uv import (
    compute_radiation_and_uv,
    compute_solar_position,
    ineichen_perez_clear_sky_ghi,
    ozone_climatology_45s_du,
)
from avw.physics.soil_snow import (
    make_initial_state,
    run_soil_snow_series,
    step_soil_snow_hour,
)


# ---------------------------------------------------------------------------
# Module H — Soil & Snowpack State
# ---------------------------------------------------------------------------


def test_snow_on_warm_ground_melts_quickly_while_frozen_ground_preserves_snow() -> None:
    """Prompt invariant: snow falling on warm ground must melt quickly."""
    # Hour 0: 2 mm SWE (~1.8 cm wet snow) falls; hours 1..5: dry, calm, overcast, +0.5 C air
    nt = 6
    t_air = np.full(nt, T_FREEZE + 0.5)
    rh = np.full(nt, 0.90)
    p = np.full(nt, 99000.0)
    u = np.full(nt, 2.0)
    sw = np.zeros(nt)
    cld = np.ones(nt)
    rain = np.zeros(nt)
    snow_in = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    slr = np.full(nt, 9.0)

    # Case 1: warm ground (+6 C) -> should melt completely within a few hours
    warm_state = make_initial_state(T_FREEZE + 6.0, 0.55)
    out_warm = run_soil_snow_series(
        warm_state, t_air, rh, p, u, sw, cld, rain, snow_in, slr, albedo_bare=0.22, z0_bare_m=0.05
    )
    assert out_warm.swe_mm[-1] == 0.0
    assert out_warm.snow_depth_cm[-1] == 0.0
    assert np.sum(out_warm.melt_mm) >= 1.99

    # Case 2: frozen ground (-3 C) & sub-freezing air (-2 C) -> snow persists cleanly
    cold_state = make_initial_state(T_FREEZE - 3.0, 0.55)
    out_cold = run_soil_snow_series(
        cold_state, np.full(nt, T_FREEZE - 2.0), rh, p, u, sw, cld, rain, snow_in, slr, albedo_bare=0.22, z0_bare_m=0.05
    )
    assert math.isclose(float(out_cold.swe_mm[-1]), 2.0, abs_tol=1e-3)
    assert out_cold.snow_depth_cm[-1] > 1.0


def test_rain_on_snow_accelerates_melt_and_deep_soil_damps_diurnal_wave() -> None:
    """Warm rain-on-snow increases melt; two-layer soil damps diurnal amplitude with depth."""
    s0 = make_initial_state(T_FREEZE, 0.6)
    s0 = type(s0)(
        t_soil_top_k=np.asarray(T_FREEZE),
        t_soil_deep_k=np.asarray(T_FREEZE),
        soil_moisture=np.asarray(0.6),
        swe_mm=np.asarray(20.0),
        snow_density_kgm3=np.asarray(200.0),
        snow_age_h=np.asarray(12.0),
    )
    _, melt_dry, _ = step_soil_snow_hour(
        s0, T_FREEZE + 6.0, 0.9, 100000.0, 4.0, 0.0, 1.0, rain_mm=0.0, snow_we_mm=0.0, slr=10.0, albedo_bare=0.2, z0_bare_m=0.05
    )
    _, melt_rain, _ = step_soil_snow_hour(
        s0, T_FREEZE + 6.0, 0.9, 100000.0, 4.0, 0.0, 1.0, rain_mm=15.0, snow_we_mm=0.0, slr=10.0, albedo_bare=0.2, z0_bare_m=0.05
    )
    assert float(melt_rain) > float(melt_dry)

    # 48-hour sinusoidal air temperature wave -> deep soil has strictly smaller amplitude than topsoil
    hrs = np.arange(48, dtype=np.float64)
    t_wave = 285.15 + 7.0 * np.sin(2.0 * np.pi * hrs / 24.0)
    sw_wave = np.maximum(0.0, 700.0 * np.sin(2.0 * np.pi * hrs / 24.0))
    out = run_soil_snow_series(
        make_initial_state(285.15, 0.5),
        t_wave, np.full(48, 0.7), np.full(48, 100000.0), np.full(48, 3.0),
        sw_wave, np.full(48, 0.2), np.zeros(48), np.zeros(48), np.full(48, 10.0),
        albedo_bare=0.22, z0_bare_m=0.05,
    )
    amp_top = float(np.ptp(out.t_soil_top_k[24:]))
    amp_deep = float(np.ptp(out.t_soil_deep_k[24:]))
    assert amp_top > 3.0 * amp_deep > 0.0


# ---------------------------------------------------------------------------
# Module I — Pressure & Apparent Temperature
# ---------------------------------------------------------------------------


def test_hypsometric_station_pressure_and_3h_tendency() -> None:
    """Exact analytic isothermal dry hypsometric check + 3 h tendency."""
    p_msl = 101325.0
    z = 1000.0
    t = 280.0
    p_stn = float(station_pressure_hypsometric(p_msl, z, t, rh=0.0, column_lapse_km=0.0))
    analytic = p_msl * math.exp(-G * z / (R_D * t))
    assert math.isclose(p_stn, analytic, rel_tol=1e-10)
    # Sea level returns MSLP identically
    assert math.isclose(float(station_pressure_hypsometric(p_msl, 0.0, t)), p_msl, rel_tol=1e-12)

    series = np.array([101000.0, 101100.0, 101200.0, 101300.0, 101000.0])
    tr = pressure_tendency_3h(series)
    assert math.isclose(float(tr[3]), +300.0, abs_tol=1e-9)
    assert math.isclose(float(tr[4]), -100.0, abs_tol=1e-9)


def test_apparent_temperature_exact_regimes_and_continuity() -> None:
    """Exact JAG-TI in cold/windy regime, exact BoM in warm regime, smooth across 10 C & 4.8 km/h."""
    # Cold & windy: T = 0 C, V = 10 m/s (36 km/h) -> exact JAG-TI
    v_kmh = 36.0
    expected_wc = 13.12 - 11.37 * (v_kmh**0.16)
    at_cold = float(compute_apparent_temperature_k(T_FREEZE + 0.0, 0.70, 10.0)) - T_FREEZE
    assert math.isclose(at_cold, expected_wc, abs_tol=1e-6)

    # Warm regime: T = 26 C, RH = 60%, V = 3 m/s -> exact BoM
    expected_bom = float(apparent_temp_bom_c(26.0, 0.60, 3.0))
    at_warm = float(compute_apparent_temperature_k(T_FREEZE + 26.0, 0.60, 3.0)) - T_FREEZE
    assert math.isclose(at_warm, expected_bom, abs_tol=1e-6)

    # Continuity scan across T = -5..25 C (0.1 C steps) at V = 5 m/s: max step < 0.25 C
    ts = np.arange(-5.0, 25.01, 0.1) + T_FREEZE
    ats = compute_apparent_temperature_k(ts, np.full_like(ts, 0.70), np.full_like(ts, 5.0))
    assert float(np.max(np.abs(np.diff(ats)))) < 0.25

    # Continuity scan across wind speed V = 0..5 m/s (0.05 m/s steps) at T = 0 C: no jump at 4.8 km/h
    vs = np.arange(0.0, 5.01, 0.05)
    wcs = wind_chill_jagti_c(np.zeros_like(vs), vs)
    assert float(np.max(np.abs(np.diff(wcs)))) < 0.15


# ---------------------------------------------------------------------------
# Module J — Solar Position, GHI & UV Index
# ---------------------------------------------------------------------------


def test_solar_geometry_and_ghi_45s_summer_vs_winter() -> None:
    """At Valia (-45.69, -123.61), Dec solstice noon is high sun & high UV; Jun solstice noon is low."""
    # Local solar noon at lon=-123.61 is ~20:14 UTC
    t_summer = int(datetime(2026, 12, 21, 20, 14, tzinfo=timezone.utc).timestamp())
    t_winter = int(datetime(2026, 6, 21, 20, 14, tzinfo=timezone.utc).timestamp())
    t_night = int(datetime(2026, 12, 21, 8, 14, tzinfo=timezone.utc).timestamp())
    ts = np.array([t_summer, t_winter, t_night], dtype=np.int64)

    sol = compute_solar_position(ts, -45.69, -123.61)
    # Summer solstice elevation at 45.7S: 90 - (45.7 - 23.44) ~ 67.7 deg
    assert 65.0 < float(sol.elevation_deg[0]) < 70.0
    # Winter solstice elevation at 45.7S: 90 - (45.7 + 23.44) ~ 20.9 deg
    assert 18.0 < float(sol.elevation_deg[1]) < 24.0
    assert bool(sol.is_day[0]) and bool(sol.is_day[1]) and not bool(sol.is_day[2])

    ghi_clr = ineichen_perez_clear_sky_ghi(sol, elevation_m=236.0)
    assert 950.0 < float(ghi_clr[0]) < 1150.0
    assert 280.0 < float(ghi_clr[1]) < 420.0
    assert float(ghi_clr[2]) == 0.0


def test_uv_ozone_cloud_altitude_6pct_and_snow_feedback() -> None:
    """Verify 45°S ozone range (290-360 DU), +6%/km altitude scaling, cloud damping, and snow UV boost."""
    doys = np.arange(1, 367, dtype=np.float64)
    oz = ozone_climatology_45s_du(doys)
    assert 290.0 <= float(oz.min()) <= 300.0
    assert 350.0 <= float(oz.max()) <= 360.0

    t_noon = np.array([int(datetime(2026, 12, 21, 20, 14, tzinfo=timezone.utc).timestamp())], dtype=np.int64)
    out_0m = compute_radiation_and_uv(t_noon, -45.69, -123.61, 0.0, np.array([0.0]))
    out_1km = compute_radiation_and_uv(t_noon, -45.69, -123.61, 1000.0, np.array([0.0]))
    out_cld = compute_radiation_and_uv(t_noon, -45.69, -123.61, 0.0, np.array([1.0]))
    out_snow = compute_radiation_and_uv(t_noon, -45.69, -123.61, 0.0, np.array([0.0]), snow_depth_m=np.array([0.10]))

    # Exact +6% per km UV altitude scaling
    assert math.isclose(float(out_1km.uv_index[0]) / float(out_0m.uv_index[0]), 1.06, rel_tol=1e-6)
    # Realistic 45°S summer solstice noon clear-sky UV (~9-11)
    assert 8.5 < float(out_0m.uv_index[0]) < 12.0
    # Overcast Kasten-Czeplak GHI = 0.25 * clear-sky; clouds strongly attenuate UV
    assert math.isclose(float(out_cld.ghi_wm2[0]) / float(out_0m.ghi_wm2[0]), 0.25, rel_tol=1e-6)
    assert float(out_cld.uv_index[0]) < 0.35 * float(out_0m.uv_index[0])
    # Snow albedo boosts UV index
    assert float(out_snow.uv_index[0]) > float(out_0m.uv_index[0]) * 1.12
