"""Module C — 10 m wind speed, direction, and gusts over complex island terrain.

Plain-language summary:
The driver models see open ocean at 45°S. To turn that smooth marine wind into
local 10 m island wind and gusts, this module applies six boundary-layer effects:
  1. Roughness change: taller grass, forests, or buildings slow surface wind via
     the logarithmic wind profile blended across the upwind land fetch.
  2. Terrain speed-up and sheltering: exposed ridges accelerate air (Jackson-Hunt
     effect), while deep leeward basins like Valia are sheltered.
  3. Valley channelling & low-Froude deflection: slopes and valleys steer airflow
     along the valley axis, especially when air is stably stratified (Fr < 1).
  4. Stability & diurnal mixing: daytime sunshine mixes faster winds down to
     10 m; calm clear nights allow a shallow stable layer to decouple surface air.
  5. Friction turning (10-20° over land): in the Southern Hemisphere, surface
     friction weakens the leftward Coriolis force, deflecting wind clockwise
     toward low pressure (+10° to +20° in meteorological wind-FROM degrees).
  6. Gust factor: derived from boundary-layer turbulence intensity (roughness,
     atmospheric stability, and mean speed) plus convective/synoptic gust boost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from avw.physics.constants import KAPPA_VK, Z0_SEA, uv_to_wind_speed_dir, wind_speed_dir_to_uv


@dataclass(frozen=True)
class WindParams:
    """Physical boundary-layer constants for Module C."""

    blending_height_m: float = 140.0   # Internal boundary-layer matching height (m)
    fetch_relax_km: float = 10.0       # Distance over which roughness equilibrium develops
    max_friction_turn_deg: float = 19.0
    min_friction_turn_deg: float = 10.0
    gust_peak_factor: float = 2.85     # ~3 s peak factor in boundary-layer turbulence


@dataclass(frozen=True)
class WindOutput:
    """Downscaled 10 m wind vector, speed, direction, and gusts (SI units)."""

    u10_ms: NDArray[np.float64]
    v10_ms: NDArray[np.float64]
    wind_speed_ms: NDArray[np.float64]
    wind_dir_deg: NDArray[np.float64]
    gust_ms: NDArray[np.float64]


def roughness_reduction_factor(
    z0_m: ArrayLike,
    fetch_km: ArrayLike,
    land_mask: ArrayLike,
    blending_height_m: float = 140.0,
    fetch_relax_km: float = 10.0,
) -> NDArray[np.float64]:
    """Log-law 10 m wind speed ratio from ocean roughness z0_sea to local z0.

    Returns 1.0 identically over ocean (or when z0 == z0_sea). Over land, smoothly
    relaxes from 1.0 at the shoreline to the full roughness equilibrium over `fetch_relax_km`.
    """
    z0 = np.clip(np.asarray(z0_m, dtype=np.float64), Z0_SEA, 2.5)
    fetch = np.maximum(0.0, np.asarray(fetch_km, dtype=np.float64))
    is_land = np.asarray(land_mask, dtype=bool)

    sea_ratio = np.log(blending_height_m / Z0_SEA) / np.log(10.0 / Z0_SEA)
    land_ratio = np.log(10.0 / z0) / np.log(blending_height_m / z0)
    f_eq = np.clip(sea_ratio * land_ratio, 0.35, 1.05)

    w_land = np.where(is_land, 1.0 - np.exp(-np.maximum(fetch, 1.0) / max(fetch_relax_km, 0.5)), 0.0)
    return 1.0 - w_land * (1.0 - f_eq)


def topographic_speedup_factor(
    tpi_3km: ArrayLike,
    tpi_15km: ArrayLike,
    tpi_45km: ArrayLike,
    slope_rad: ArrayLike,
    aspect_rad: ArrayLike,
    wind_dir_deg: ArrayLike,
    land_mask: ArrayLike,
) -> NDArray[np.float64]:
    """Jackson-Hunt-style topographic speed-up (ridges) and sheltering (basins/lee slopes).

    Returns 1.0 identically on flat terrain or ocean.
    """
    t3 = np.asarray(tpi_3km, dtype=np.float64)
    t15 = np.asarray(tpi_15km, dtype=np.float64)
    t45 = np.asarray(tpi_45km, dtype=np.float64)
    slp = np.tan(np.clip(np.asarray(slope_rad, dtype=np.float64), 0.0, 1.2))
    asp = np.asarray(aspect_rad, dtype=np.float64)
    is_land = np.asarray(land_mask, dtype=bool)

    # Unit vector of air motion (blowing TOWARD wind_dir + 180)
    flow_az = np.deg2rad(np.asarray(wind_dir_deg, dtype=np.float64) + 180.0)
    # Downslope direction is `aspect_rad`, so upslope direction is `aspect + pi`.
    # Positive upwind_slope = wind blowing uphill (compression/acceleration);
    # Negative = wind descending lee slope (sheltering/separation).
    upwind_slope = -slp * np.cos(flow_az - asp)

    s_tpi = (
        0.34 * np.tanh(t3 / 180.0)
        + 0.28 * np.tanh(t15 / 350.0)
        + 0.26 * np.tanh(t45 / 500.0)
    )
    s_slope = 0.22 * np.tanh(upwind_slope / 0.07)

    factor = np.clip(1.0 + s_tpi + s_slope, 0.48, 1.85)
    return np.where(is_land, factor, 1.0)


def stability_mixing_factor(
    shortwave_wm2: ArrayLike,
    cloud_total: ArrayLike,
    driver_wind_ms: ArrayLike,
    land_mask: ArrayLike,
    pbl_height_m: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute dimensionless stability index zeta and 10 m wind mixing factor.

    zeta < 0: daytime convective mixing (faster 10 m winds, higher turbulence).
    zeta = 0: neutral (overcast, strong wind, or open ocean) -> factor = 1.0.
    zeta > 0: clear calm nighttime inversion (decoupled surface -> weaker 10 m wind).
    """
    sw = np.maximum(0.0, np.asarray(shortwave_wm2, dtype=np.float64))
    cld = np.clip(np.asarray(cloud_total, dtype=np.float64), 0.0, 1.0)
    spd = np.maximum(0.5, np.asarray(driver_wind_ms, dtype=np.float64))
    is_land = np.asarray(land_mask, dtype=bool)

    # Mechanical mixing suppresses thermal stratification as wind speed rises
    mech_damp = 1.0 / (1.0 + (spd / 7.5) ** 2)

    # Daytime convective forcing vs clear-sky nighttime radiative cooling
    day_drive = np.clip((sw - 60.0) / 550.0, 0.0, 1.2)
    night_drive = np.where(sw < 20.0, (1.0 - 0.75 * cld), 0.0)

    zeta = (night_drive - 0.85 * day_drive) * mech_damp

    if pbl_height_m is not None:
        pbl = np.asarray(pbl_height_m, dtype=np.float64)
        valid_pbl = np.isfinite(pbl) & (pbl > 10.0)
        # Shallow PBL (< 300 m) reinforces stability; deep PBL (> 1200 m) reinforces mixing
        pbl_adj = np.where(valid_pbl, np.clip((550.0 - pbl) / 1000.0, -0.35, 0.45), 0.0)
        zeta = zeta + 0.35 * pbl_adj * mech_damp

    zeta = np.where(is_land, np.clip(zeta, -1.0, 1.2), 0.0)
    # Neutral -> 1.0; convective -> up to ~1.12; calm clear night -> down to ~0.68
    f_stab = np.where(
        zeta >= 0.0,
        1.0 - 0.28 * np.tanh(1.1 * zeta),
        1.0 + 0.12 * np.tanh(-1.2 * zeta),
    )
    return zeta, np.where(is_land, f_stab, 1.0)


def friction_backing_angle_deg(
    z0_m: ArrayLike,
    fetch_km: ArrayLike,
    land_mask: ArrayLike,
    lat_deg: float = -45.0,
    min_deg: float = 10.0,
    max_deg: float = 19.0,
    fetch_relax_km: float = 10.0,
) -> NDArray[np.float64]:
    """Cross-isobar surface friction turning angle (degrees added to wind-FROM azimuth).

    In the Southern Hemisphere (lat < 0), friction reduces leftward Coriolis
    deflection so wind turns clockwise toward low pressure (+10° to +19°).
    In the Northern Hemisphere (lat >= 0), wind turns counter-clockwise (-10° to -19°).
    """
    z0 = np.clip(np.asarray(z0_m, dtype=np.float64), Z0_SEA, 2.5)
    fetch = np.maximum(0.0, np.asarray(fetch_km, dtype=np.float64))
    is_land = np.asarray(land_mask, dtype=bool)

    # Scale smoothly between min_deg (smooth pasture) and max_deg (forest/urban)
    log_norm = np.clip(np.log(z0 / 0.02) / np.log(1.0 / 0.02), 0.0, 1.0)
    mag = min_deg + (max_deg - min_deg) * log_norm
    w_land = np.where(is_land, 1.0 - np.exp(-np.maximum(fetch, 2.0) / max(fetch_relax_km, 0.5)), 0.0)
    hemi_sign = 1.0 if lat_deg < 0.0 else -1.0
    return hemi_sign * mag * w_land


def apply_valley_channelling(
    u_ms: NDArray[np.float64],
    v_ms: NDArray[np.float64],
    slope_rad: ArrayLike,
    aspect_rad: ArrayLike,
    tpi_15km: ArrayLike,
    froude: float | NDArray[np.float64],
    land_mask: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Deflect/channel airflow along local terrain contours in valleys and blocked flow.

    Preserves speed magnitude while steering the direction vector smoothly toward
    the local contour tangent (perpendicular to terrain gradient).
    """
    slp = np.tan(np.clip(np.asarray(slope_rad, dtype=np.float64), 0.0, 1.2))
    asp = np.asarray(aspect_rad, dtype=np.float64)
    t15 = np.asarray(tpi_15km, dtype=np.float64)
    fr = np.asarray(froude, dtype=np.float64)
    is_land = np.asarray(land_mask, dtype=bool)

    speed = np.hypot(u_ms, v_ms)
    safe_spd = np.maximum(speed, 1e-6)
    ux = u_ms / safe_spd
    vy = v_ms / safe_spd

    # Downslope unit vector (East=sin(asp), North=cos(asp)); contour tangent is perpendicular
    tx = np.cos(asp)
    ty = -np.sin(asp)
    # Choose the tangent orientation aligned with the incoming flow (dot >= 0)
    dot = ux * tx + vy * ty
    sign = np.where(dot >= 0.0, 1.0, -1.0)
    tx = sign * tx
    ty = sign * ty

    # Channelling strength increases on steeper terrain, in valleys (TPI < 0), and when Fr < 1
    slope_w = np.tanh(slp / 0.06)
    valley_boost = np.where(t15 < 0.0, 0.25 * np.tanh(-t15 / 220.0), 0.0)
    block_boost = 0.35 * np.clip(1.0 - fr, 0.0, 1.0)
    w_chan = np.where(is_land, np.clip(slope_w * (0.18 + valley_boost + block_boost), 0.0, 0.55), 0.0)

    nx_u = (1.0 - w_chan) * ux + w_chan * tx
    ny_v = (1.0 - w_chan) * vy + w_chan * ty
    norm = np.maximum(np.hypot(nx_u, ny_v), 1e-6)
    return speed * (nx_u / norm), speed * (ny_v / norm)


def compute_gust_speed(
    mean_wind_ms: ArrayLike,
    z0_m: ArrayLike,
    zeta: ArrayLike,
    driver_gust_ms: ArrayLike | None = None,
    driver_wind_ms: ArrayLike | None = None,
    cape_jkg: ArrayLike | None = None,
    peak_factor: float = 2.85,
) -> NDArray[np.float64]:
    """Compute 10 m gust speed from boundary-layer turbulence intensity.

    I_u = (c_u * kappa / ln(10 / z0)) * phi_stab(zeta)
    G   = 1 + g_p * I_u
    Always enforces gust >= mean_wind.
    """
    u = np.maximum(0.0, np.asarray(mean_wind_ms, dtype=np.float64))
    z0 = np.clip(np.asarray(z0_m, dtype=np.float64), Z0_SEA, 2.5)
    z_stab = np.asarray(zeta, dtype=np.float64)

    # Neutral streamwise turbulence intensity sigma_u / U (Panofsky & Dutton / Wieringa)
    c_u = 2.35
    ln_term = np.maximum(np.log(10.0 / z0), 1.6)
    i_u_neutral = (c_u * KAPPA_VK) / ln_term

    # Unstable boundary layers increase gustiness; very stable layers damp mechanical gusts
    phi_stab = np.where(
        z_stab < 0.0,
        1.0 + 0.22 * np.tanh(-1.5 * z_stab),
        1.0 - 0.22 * np.tanh(1.2 * z_stab),
    )
    # Mild wind-speed dependence (very light winds have slightly higher relative fluctuations)
    spd_mod = 1.0 + 0.12 * np.exp(-u / 4.0)
    gf = np.clip(1.0 + peak_factor * i_u_neutral * phi_stab * spd_mod, 1.15, 2.25)

    # Incorporate extra synoptic/frontal squall gustiness if driver reports a strong gust ratio
    if driver_gust_ms is not None and driver_wind_ms is not None:
        dg = np.asarray(driver_gust_ms, dtype=np.float64)
        dw = np.maximum(1.0, np.asarray(driver_wind_ms, dtype=np.float64))
        valid = np.isfinite(dg) & np.isfinite(dw)
        drv_ratio = np.where(valid, np.clip(dg / dw, 1.0, 2.5), 1.25)
        extra_synoptic = np.maximum(0.0, drv_ratio - 1.35) * 0.45
        gf = np.clip(gf + extra_synoptic, 1.15, 2.40)

    # Convective downdraft gust enhancement under high CAPE
    conv_boost = np.zeros_like(u)
    if cape_jkg is not None:
        cape = np.where(np.isfinite(cape_jkg), np.maximum(0.0, np.asarray(cape_jkg, dtype=np.float64)), 0.0)
        conv_boost = np.where(cape > 250.0, 0.004 * (cape - 250.0), 0.0)
        conv_boost = np.minimum(conv_boost, 8.0)

    gust = u * gf + conv_boost
    return np.maximum(gust, u)


def _select_sector_fetch(
    upwind_fetch_16: NDArray[np.float32],
    wind_dir_deg: float | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Interpolate upwind fetch (km) from the 16-sector table for given wind-FROM angle(s)."""
    wdir = np.mod(np.asarray(wind_dir_deg, dtype=np.float64), 360.0)
    pos = wdir / 22.5
    s0 = np.floor(pos).astype(np.int32) % 16
    s1 = (s0 + 1) % 16
    w = pos - np.floor(pos)
    if upwind_fetch_16.ndim == 3:
        # 2-D spatial raster (16, ny, nx) with scalar wind_dir_deg
        return (1.0 - float(w)) * upwind_fetch_16[int(s0)] + float(w) * upwind_fetch_16[int(s1)]
    # 1-D point vector (16,) with arbitrary time/member array of wind directions
    return (1.0 - w) * upwind_fetch_16[s0] + w * upwind_fetch_16[s1]


def downscale_wind_2d(
    driver_u10_ms: float,
    driver_v10_ms: float,
    driver_gust_ms: float,
    shortwave_wm2: float,
    cloud_total: float,
    froude: float,
    terrain: dict[str, np.ndarray],
    pbl_height_m: float | None = None,
    cape_jkg: float = 0.0,
    lat_deg: float = -45.0,
    params: WindParams | None = None,
) -> WindOutput:
    """Downscale one hour's synoptic 10 m wind onto the full 1 km island grid."""
    cfg = params or WindParams()
    land = terrain["land_mask"].astype(bool)
    z0 = terrain["z0_m"]
    slope = terrain["slope_rad"]
    aspect = terrain["aspect_rad"]
    tpi3 = terrain["tpi_3km"]
    tpi15 = terrain["tpi_15km"]
    tpi45 = terrain["tpi_45km"]
    fetch16 = terrain["upwind_fetch_km"]

    drv_spd_arr, drv_dir_arr = uv_to_wind_speed_dir(driver_u10_ms, driver_v10_ms)
    drv_spd = float(drv_spd_arr)
    drv_dir = float(drv_dir_arr)

    fetch = _select_sector_fetch(fetch16, drv_dir)
    f_rough = roughness_reduction_factor(z0, fetch, land, cfg.blending_height_m, cfg.fetch_relax_km)
    f_topo = topographic_speedup_factor(tpi3, tpi15, tpi45, slope, aspect, drv_dir, land)
    zeta, f_stab = stability_mixing_factor(shortwave_wm2, cloud_total, drv_spd, land, pbl_height_m)

    # Low-Froude sheltering on steep lee/blocked zones
    fr_block = 1.0 if froude >= 1.0 else np.where(land & (tpi45 < 0.0), 0.85 + 0.15 * max(0.0, froude), 1.0)
    speed = np.maximum(0.0, drv_spd * f_rough * f_topo * f_stab * fr_block)

    # Apply Southern Hemisphere surface friction turning, then valley channelling
    turn = friction_backing_angle_deg(
        z0, fetch, land, lat_deg=lat_deg,
        min_deg=cfg.min_friction_turn_deg, max_deg=cfg.max_friction_turn_deg,
        fetch_relax_km=cfg.fetch_relax_km,
    )
    dir_turned = np.mod(drv_dir + turn, 360.0)
    u_pre, v_pre = wind_speed_dir_to_uv(speed, dir_turned)
    u_out, v_out = apply_valley_channelling(u_pre, v_pre, slope, aspect, tpi15, froude, land)
    spd_out, dir_out = uv_to_wind_speed_dir(u_out, v_out)

    gust_out = compute_gust_speed(
        spd_out, z0, zeta,
        driver_gust_ms=driver_gust_ms, driver_wind_ms=drv_spd,
        cape_jkg=cape_jkg, peak_factor=cfg.gust_peak_factor,
    )

    return WindOutput(
        u10_ms=u_out,
        v10_ms=v_out,
        wind_speed_ms=spd_out,
        wind_dir_deg=dir_out,
        gust_ms=gust_out,
    )


def downscale_wind_point(
    driver_u10_ms: NDArray[np.float64],
    driver_v10_ms: NDArray[np.float64],
    driver_gust_ms: NDArray[np.float64] | None,
    shortwave_wm2: NDArray[np.float64],
    cloud_total: NDArray[np.float64],
    froude: NDArray[np.float64],
    point_terrain: dict[str, float | np.ndarray],
    pbl_height_m: NDArray[np.float64] | None = None,
    cape_jkg: NDArray[np.float64] | None = None,
    lat_deg: float = -45.0,
    params: WindParams | None = None,
) -> WindOutput:
    """Fast vectorized Module C downscaling at a single city point (hours or hours x members).

    Matches `downscale_wind_2d` identically at the city's grid cell.
    """
    cfg = params or WindParams()
    land = bool(point_terrain["land_mask"])
    z0 = float(point_terrain["z0_m"])
    slope = float(point_terrain["slope_rad"])
    aspect = float(point_terrain["aspect_rad"])
    tpi3 = float(point_terrain["tpi_3km"])
    tpi15 = float(point_terrain["tpi_15km"])
    tpi45 = float(point_terrain["tpi_45km"])
    fetch16 = np.asarray(point_terrain["upwind_fetch_km"], dtype=np.float32)

    drv_spd, drv_dir = uv_to_wind_speed_dir(driver_u10_ms, driver_v10_ms)
    fetch = _select_sector_fetch(fetch16, drv_dir)

    f_rough = roughness_reduction_factor(z0, fetch, land, cfg.blending_height_m, cfg.fetch_relax_km)
    f_topo = topographic_speedup_factor(tpi3, tpi15, tpi45, slope, aspect, drv_dir, land)
    zeta, f_stab = stability_mixing_factor(shortwave_wm2, cloud_total, drv_spd, land, pbl_height_m)

    fr_arr = np.asarray(froude, dtype=np.float64)
    fr_block = np.where((fr_arr < 1.0) & land & (tpi45 < 0.0), 0.85 + 0.15 * np.maximum(0.0, fr_arr), 1.0)
    speed = np.maximum(0.0, drv_spd * f_rough * f_topo * f_stab * fr_block)

    turn = friction_backing_angle_deg(
        z0, fetch, land, lat_deg=lat_deg,
        min_deg=cfg.min_friction_turn_deg, max_deg=cfg.max_friction_turn_deg,
        fetch_relax_km=cfg.fetch_relax_km,
    )
    dir_turned = np.mod(drv_dir + turn, 360.0)
    u_pre, v_pre = wind_speed_dir_to_uv(speed, dir_turned)
    u_out, v_out = apply_valley_channelling(u_pre, v_pre, slope, aspect, tpi15, fr_arr, land)
    spd_out, dir_out = uv_to_wind_speed_dir(u_out, v_out)

    gust_out = compute_gust_speed(
        spd_out, z0, zeta,
        driver_gust_ms=driver_gust_ms, driver_wind_ms=drv_spd,
        cape_jkg=cape_jkg, peak_factor=cfg.gust_peak_factor,
    )

    return WindOutput(
        u10_ms=u_out,
        v10_ms=v_out,
        wind_speed_ms=spd_out,
        wind_dir_deg=dir_out,
        gust_ms=gust_out,
    )


def extract_point_terrain(terrain: dict[str, np.ndarray], iy: int, ix: int) -> dict[str, float | np.ndarray]:
    """Slice all Module C static terrain attributes for one grid cell (iy, ix)."""
    return {
        "land_mask": bool(terrain["land_mask"][iy, ix]),
        "z0_m": float(terrain["z0_m"][iy, ix]),
        "slope_rad": float(terrain["slope_rad"][iy, ix]),
        "aspect_rad": float(terrain["aspect_rad"][iy, ix]),
        "tpi_3km": float(terrain["tpi_3km"][iy, ix]),
        "tpi_15km": float(terrain["tpi_15km"][iy, ix]),
        "tpi_45km": float(terrain["tpi_45km"][iy, ix]),
        "upwind_fetch_km": terrain["upwind_fetch_km"][:, iy, ix],
        "dem_m": float(terrain["dem_m"][iy, ix]),
        "albedo": float(terrain["albedo"][iy, ix]),
        "thermal_inertia": float(terrain["thermal_inertia"][iy, ix]),
        "soil_moisture_init": float(terrain["soil_moisture_init"][iy, ix]),
        "sky_view_factor": float(terrain["sky_view_factor"][iy, ix]),
        "dist_to_coast_km": float(terrain["dist_to_coast_km"][iy, ix]),
    }
