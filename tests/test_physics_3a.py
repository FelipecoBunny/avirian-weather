"""Analytic unit tests for Phase 3A: Modules A (Upstream), B (LTOP), and C (Wind)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import xarray as xr

from avw.physics.constants import C_P, G, R_D, T_FREEZE, Z0_SEA, wind_speed_dir_to_uv
from avw.physics.orographic import (
    LTOPParams,
    _eval_irfft2_at_points,
    apply_transfer_table_point,
    build_or_load_transfer_table,
    combine_with_ambient_and_conserve,
    ltop_2d_field,
    ltop_fourier_spectrum,
    prepare_ltop_grid,
)
from avw.physics.upstream import (
    compute_dry_brunt_vaisala_sq,
    compute_moist_brunt_vaisala,
    compute_upstream_state,
    estimate_moisture_scale_height,
)
from avw.physics.wind import (
    apply_valley_channelling,
    compute_gust_speed,
    downscale_wind_2d,
    downscale_wind_point,
    extract_point_terrain,
    friction_backing_angle_deg,
    roughness_reduction_factor,
    stability_mixing_factor,
    topographic_speedup_factor,
)


# ---------------------------------------------------------------------------
# Module A — Upstream State
# ---------------------------------------------------------------------------


def test_isothermal_dry_and_saturated_brunt_vaisala() -> None:
    """Analytic check: isothermal dry layer has N_d^2 = g^2 / (c_p * T), and N_m < N_d."""
    t0 = np.array([280.0])
    dz = np.array([1000.0])
    p_bot = np.array([100000.0])
    # Hydrostatic pressure at z = 1000 m in an isothermal atmosphere
    p_top = p_bot * np.exp(-G * dz / (R_D * t0))

    nd2_dry, nm2_dry = compute_moist_brunt_vaisala(t0, t0, p_bot, p_top, dz, np.array([0.40]))
    analytic_nd2 = (G * G) / (C_P * t0[0])
    assert math.isclose(float(nd2_dry[0]), analytic_nd2, rel_tol=2e-2)
    assert math.isclose(float(nm2_dry[0]), float(nd2_dry[0]), rel_tol=1e-12)

    # Same sounding when saturated (RH = 1.0): latent heating strictly lowers N_m^2
    _, nm2_sat = compute_moist_brunt_vaisala(t0, t0, p_bot, p_top, dz, np.array([1.0]))
    assert 0.0 < float(nm2_sat[0]) < float(nd2_dry[0])


def test_moisture_scale_height_exact_exponential() -> None:
    """Exact analytic recovery of H_w when vapor density decays as exp(-z / H_w)."""
    z = np.array([[100.0, 800.0, 1500.0, 3000.0, 5500.0]])
    t = np.full_like(z, 280.0)  # constant T -> e_s constant -> rho_v proportional to RH
    hw_true = 2200.0
    rh = np.exp(-z / hw_true)
    hw_est = estimate_moisture_scale_height(z, t, rh)
    assert math.isclose(float(hw_est[0]), hw_true, rel_tol=1e-4)


def test_compute_upstream_state_froude_and_mean_wind() -> None:
    """Verify 1000-700 hPa mean wind, freezing level, and Fr = U / (N_m * h_ref)."""
    levels = np.array([1000, 925, 850, 700, 500], dtype=np.int32)
    z_prof = np.array([110.0, 780.0, 1480.0, 3050.0, 5600.0])
    t_prof = 285.15 - 0.006 * z_prof  # crosses 273.15 K at z = 2000 m
    ds = xr.Dataset(
        data_vars={
            "temp_2m": (("time",), np.array([285.15])),
            "rh_2m": (("time",), np.array([0.70])),
            "pl_temp": (("time", "level_hpa"), t_prof[None, :]),
            "pl_rh": (("time", "level_hpa"), np.full((1, 5), 0.70)),
            "pl_u": (("time", "level_hpa"), np.full((1, 5), 15.0)),  # pure westerly
            "pl_v": (("time", "level_hpa"), np.zeros((1, 5))),
            "pl_geopotential_m": (("time", "level_hpa"), z_prof[None, :]),
        },
        coords={"time": [0], "time_unix": ("time", np.array([1700000000], dtype=np.int64)), "level_hpa": levels},
    )
    st = compute_upstream_state(ds, h_ref_m=1250.0)
    assert math.isclose(float(st.wind_speed[0]), 15.0, abs_tol=1e-6)
    assert math.isclose(float(st.wind_dir_deg[0]), 270.0, abs_tol=1e-6)
    assert math.isclose(float(st.freezing_level_m[0]), 2000.0, abs_tol=25.0)
    expected_fr = float(st.wind_speed[0]) / (float(st.n_moist[0]) * 1250.0)
    assert math.isclose(float(st.froude[0]), expected_fr, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# Module B — Smith & Barstad (2004) LTOP
# ---------------------------------------------------------------------------


def _bell_mountain_dem(ny: int = 128, nx: int = 128, peak_m: float = 1200.0, width_km: float = 18.0) -> np.ndarray:
    yy, xx = np.mgrid[0:ny, 0:nx]
    r2 = ((xx - nx / 2.0) ** 2 + (yy - ny / 2.0) ** 2) / (width_km**2)
    return peak_m / (1.0 + r2) ** 1.5


def test_ltop_flat_terrain_gives_zero() -> None:
    dem = np.zeros((64, 64), dtype=np.float64)
    prep = prepare_ltop_grid(dem, grid_spacing_km=1.0, params=LTOPParams(pad_cells=16, dem_smooth_sigma_km=0.0))
    p_oro = ltop_2d_field(prep, u_ms=15.0, v_ms=0.0, n_moist=0.01, hw_m=2500.0, c_w=0.008)
    assert np.allclose(p_oro, 0.0, atol=1e-12)


def test_ltop_windward_enhancement_lee_shadow_advection_and_blocking() -> None:
    """Symmetric bell mountain under westerly wind: windward +, lee -, lag shifts peak downwind, Fr<1 reduces peak."""
    dem = _bell_mountain_dem(128, 128, peak_m=1200.0, width_km=18.0)
    params_fast = LTOPParams(tau_c_s=200.0, tau_f_s=200.0, pad_cells=32, dem_smooth_sigma_km=1.0)
    params_lag = LTOPParams(tau_c_s=1500.0, tau_f_s=1500.0, pad_cells=32, dem_smooth_sigma_km=1.0)
    prep = prepare_ltop_grid(dem, grid_spacing_km=1.0, params=params_fast)

    p_fast = ltop_2d_field(prep, u_ms=15.0, v_ms=0.0, n_moist=0.01, hw_m=2500.0, c_w=0.008, froude=1.5, params=params_fast)
    p_lag = ltop_2d_field(prep, u_ms=15.0, v_ms=0.0, n_moist=0.01, hw_m=2500.0, c_w=0.008, froude=1.5, params=params_lag)
    p_blocked = ltop_2d_field(prep, u_ms=15.0, v_ms=0.0, n_moist=0.01, hw_m=2500.0, c_w=0.008, froude=0.35, h_ref_m=1200.0, params=params_fast)

    cy = 64
    # Windward slope (west of peak, ix=48) is positive; leeward slope (east of peak, ix=88) is negative (rain shadow)
    assert p_fast[cy, 48] > 0.5
    assert p_fast[cy, 88] < -0.2

    # Longer fallout/conversion lag shifts the precipitation maximum farther downwind (larger ix)
    ix_peak_fast = int(np.argmax(p_fast[cy, :]))
    ix_peak_lag = int(np.argmax(p_lag[cy, :]))
    assert ix_peak_lag > ix_peak_fast

    # Low Froude number blocking (Fr < 1) reduces maximum orographic intensity
    assert float(p_blocked.max()) < float(p_fast.max())


def test_ltop_point_contraction_and_transfer_table_match_full_irfft2(tmp_path: Path) -> None:
    """Exact parity between separable point-DFT evaluation and full 2-D irfft2."""
    dem = _bell_mountain_dem(64, 64, peak_m=1000.0, width_km=12.0)
    params = LTOPParams(tau_c_s=1000.0, tau_f_s=1000.0, pad_cells=16, dem_smooth_sigma_km=1.0)
    prep = prepare_ltop_grid(dem, grid_spacing_km=1.0, params=params)

    p_hat = ltop_fourier_spectrum(prep, u_ms=15.0, v_ms=0.0, n_moist=0.01, hw_m=2500.0, c_w=1.0, froude=1.5, h_ref_m=1000.0, params=params)
    full_2d = ltop_2d_field(prep, u_ms=15.0, v_ms=0.0, n_moist=0.01, hw_m=2500.0, c_w=1.0, froude=1.5, h_ref_m=1000.0, params=params) / 3600.0

    ys = np.array([32, 32], dtype=np.int32)
    xs = np.array([22, 42], dtype=np.int32)
    pt_vals = _eval_irfft2_at_points(p_hat, prep.ny_pad, prep.nx_pad, ys, xs)
    assert np.allclose(pt_vals, [full_2d[32, 22], full_2d[32, 42]], atol=1e-10)

    # Also test transfer table caching & interpolation at an exact bin (270 deg, 15 m/s, 0.010)
    tbl = build_or_load_transfer_table(
        prep, {"windward": (32, 22), "lee": (32, 42)}, terrain_sha256="test_sha", h_ref_m=1000.0, cache_dir=tmp_path, params=params
    )
    p_tot, p_oro = apply_transfer_table_point(
        tbl, "windward", np.array([270.0]), np.array([15.0]), np.array([0.010]), np.array([0.008]), np.array([1.0])
    )
    expected_oro = full_2d[32, 22] * 0.008 * 3600.0
    assert math.isclose(float(p_oro[0]), expected_oro, rel_tol=1e-5)
    assert math.isclose(float(p_tot[0]), max(0.0, 1.0 + expected_oro), rel_tol=1e-5)


def test_ltop_moisture_conservation_caps_excess_precip() -> None:
    land = np.ones((20, 20), dtype=bool)
    p_oro = np.full((20, 20), 50.0, dtype=np.float64)  # unrealistically huge anomaly
    cell_area_m2 = 1e6
    # Very small available vapor flux -> excess rain must be strictly bounded
    p_tot = combine_with_ambient_and_conserve(
        p_oro_mmh=p_oro,
        ambient_precip_mmh=1.0,
        land_mask=land,
        cell_area_m2=cell_area_m2,
        vapor_flux_kg_ms=10.0,
        cross_width_m=20000.0,
        max_drying_efficiency=0.5,
    )
    excess_kg_s = float(np.sum(np.maximum(0.0, p_tot - 1.0)) * cell_area_m2 / 3600.0)
    assert excess_kg_s <= 0.5 * 10.0 * 20000.0 + 1e-6


# ---------------------------------------------------------------------------
# Module C — Wind & Gusts
# ---------------------------------------------------------------------------


def test_wind_roughness_topography_stability_and_sh_backing() -> None:
    # 1. Ocean roughness returns 1.0; higher land roughness reduces 10 m wind
    f_ocean = roughness_reduction_factor(Z0_SEA, 0.0, False)
    f_grass = roughness_reduction_factor(0.05, 50.0, True)
    f_forest = roughness_reduction_factor(1.0, 50.0, True)
    assert math.isclose(float(f_ocean), 1.0, abs_tol=1e-9)
    assert 0.35 < float(f_forest) < float(f_grass) < 1.0

    # 2. Flat terrain gives topo factor 1.0; ridge accelerates; basin shelters
    f_flat = topographic_speedup_factor(0.0, 0.0, 0.0, 0.0, 0.0, 270.0, True)
    f_ridge = topographic_speedup_factor(250.0, 350.0, 400.0, 0.05, np.deg2rad(270.0), 270.0, True)
    f_basin = topographic_speedup_factor(-150.0, -250.0, -350.0, 0.04, np.deg2rad(90.0), 270.0, True)
    assert math.isclose(float(f_flat), 1.0, abs_tol=1e-9)
    assert float(f_basin) < 1.0 < float(f_ridge)

    # 3. Southern Hemisphere friction turning over land is +10..+20 deg (clockwise toward low pressure)
    turn_sh = float(friction_backing_angle_deg(0.5, 60.0, True, lat_deg=-45.0))
    turn_nh = float(friction_backing_angle_deg(0.5, 60.0, True, lat_deg=+45.0))
    assert 10.0 <= turn_sh <= 20.0
    assert -20.0 <= turn_nh <= -10.0

    # 4. Daytime heating increases mixing relative to calm clear night
    _, f_day = stability_mixing_factor(650.0, 0.1, 4.0, True)
    _, f_night = stability_mixing_factor(0.0, 0.0, 4.0, True)
    assert float(f_night) < 1.0 < float(f_day)

    # 5. Gust speed always >= mean wind, and rougher surface has higher gust factor
    g_sea = float(compute_gust_speed(10.0, Z0_SEA, 0.0))
    g_urb = float(compute_gust_speed(10.0, 0.80, 0.0))
    assert 10.0 < g_sea < g_urb


def test_wind_valley_channelling_preserves_speed_and_aligns_with_contour() -> None:
    # Slope faces West (aspect=270 deg -> contour runs North-South).
    # Flow coming from WSW (blowing ENE: u>0, v>0) gets deflected more northward (larger v/u).
    u0 = np.array([8.0])
    v0 = np.array([3.0])
    u1, v1 = apply_valley_channelling(u0, v0, slope_rad=0.12, aspect_rad=np.deg2rad(270.0), tpi_15km=-200.0, froude=0.5, land_mask=True)
    assert math.isclose(math.hypot(float(u1[0]), float(v1[0])), math.hypot(8.0, 3.0), rel_tol=1e-9)
    assert float(v1[0]) > float(v0[0])


def test_wind_2d_and_point_exact_parity() -> None:
    ny, nx = 8, 8
    terrain = {
        "land_mask": np.ones((ny, nx), dtype=bool),
        "z0_m": np.full((ny, nx), 0.40, dtype=np.float32),
        "slope_rad": np.full((ny, nx), 0.03, dtype=np.float32),
        "aspect_rad": np.full((ny, nx), 1.2, dtype=np.float32),
        "tpi_3km": np.full((ny, nx), -40.0, dtype=np.float32),
        "tpi_15km": np.full((ny, nx), -120.0, dtype=np.float32),
        "tpi_45km": np.full((ny, nx), -220.0, dtype=np.float32),
        "upwind_fetch_km": np.full((16, ny, nx), 85.0, dtype=np.float32),
        "dem_m": np.full((ny, nx), 220.0, dtype=np.float32),
        "albedo": np.full((ny, nx), 0.2, dtype=np.float32),
        "thermal_inertia": np.full((ny, nx), 1400.0, dtype=np.float32),
        "soil_moisture_init": np.full((ny, nx), 0.5, dtype=np.float32),
        "sky_view_factor": np.full((ny, nx), 0.98, dtype=np.float32),
        "dist_to_coast_km": np.full((ny, nx), 60.0, dtype=np.float32),
    }
    u_drv, v_drv = wind_speed_dir_to_uv(11.0, 265.0)
    w2d = downscale_wind_2d(
        float(u_drv), float(v_drv), 16.0, 400.0, 0.4, 0.9, terrain, pbl_height_m=700.0, cape_jkg=100.0, lat_deg=-45.7
    )
    pt = extract_point_terrain(terrain, 4, 4)
    wpt = downscale_wind_point(
        np.array([float(u_drv)]),
        np.array([float(v_drv)]),
        np.array([16.0]),
        np.array([400.0]),
        np.array([0.4]),
        np.array([0.9]),
        pt,
        pbl_height_m=np.array([700.0]),
        cape_jkg=np.array([100.0]),
        lat_deg=-45.7,
    )
    assert math.isclose(float(w2d.wind_speed_ms[4, 4]), float(wpt.wind_speed_ms[0]), abs_tol=1e-9)
    assert math.isclose(float(w2d.wind_dir_deg[4, 4]), float(wpt.wind_dir_deg[0]), abs_tol=1e-9)
    assert math.isclose(float(w2d.gust_ms[4, 4]), float(wpt.gust_ms[0]), abs_tol=1e-9)
