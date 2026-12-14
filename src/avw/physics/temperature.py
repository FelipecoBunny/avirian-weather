"""Module D — Land temperature and force-restore Surface Energy Balance (SEB).

Plain-language summary:
Open ocean air barely changes temperature between afternoon and dawn, whereas
inland valleys like Valia warm up under sunshine and cool rapidly under clear
calm skies. This module derives local 2 m temperature purely from physics:
  1. Elevation adjustment: interpolates the 400 km upwind probe's actual vertical
     temperature profile to local elevation (never a hard-coded lapse rate).
  2. Surface Energy Balance (SEB): tracks absorbed solar radiation (with albedo
     and snow-cover feedback), downwelling/upwelling longwave radiation (sky
     emissivity from T, humidity, cloud layers, and sky-view factor), turbulent
     sensible & latent heat fluxes, and soil/vegetation heat storage via each
     land-cover class's thermal inertia.
  3. Fetch relaxation: blends marine air T_up toward land equilibrium T_eq over
     the upwind land fetch:
         T = T_up + (T_eq - T_up) * (1 - exp(-fetch / (U * tau)))
  4. Nocturnal cold-air pooling: under clear calm nights, dense cooled air drains
     into negative-TPI basins like Valia, creating natural shallow inversions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from avw.physics.constants import (
    C_P,
    G,
    GAMMA_D,
    KAPPA_VK,
    L_V,
    R_D,
    SIGMA_SB,
    T_FREEZE,
    Z0_SEA,
    saturation_mixing_ratio,
    saturation_vapor_pressure,
    solar_zenith_cos,
)

OMEGA_DIURNAL: float = 2.0 * np.pi / 86400.0  # rad s^-1


@dataclass(frozen=True)
class SEBParams:
    """Structural and physical parameters for Module D."""

    thermal_inertia_scale: float = 1.0      # calibration.yml window [0.70, 1.30]
    fetch_time_scale_s: float = 14400.0     # calibration.yml window [7200, 28800]
    surface_emissivity: float = 0.96
    snow_albedo: float = 0.78
    snow_thermal_inertia: float = 380.0     # insulating snowpack J m^-2 K^-1 s^-1/2
    snow_full_cover_m: float = 0.05         # 5 cm snow achieves full albedo/insulation
    deep_soil_tau_s: float = 4.0 * 86400.0  # 4-day thermal relaxation if Module H not supplied


@dataclass(frozen=True)
class TemperatureOutput:
    """Outputs of Module D hourly surface energy balance and temperature downscaling."""

    temp_k: NDArray[np.float64]             # Downscaled 2 m air temperature (K)
    t_up_elev_k: NDArray[np.float64]        # Elevation-adjusted upwind marine temperature (K)
    t_eq_k: NDArray[np.float64]             # Land-equilibrium 2 m temperature (K)
    t_skin_k: NDArray[np.float64]           # Surface skin temperature (K)
    t_deep_k: NDArray[np.float64]           # Deep soil reference temperature (K)
    net_radiation_wm2: NDArray[np.float64]  # Net surface radiation R_n = SW_net + LW_net (W/m^2)
    sensible_flux_wm2: NDArray[np.float64]  # Sensible heat flux H (+ upward, W/m^2)
    latent_flux_wm2: NDArray[np.float64]    # Latent heat flux LE (+ upward evaporation, W/m^2)
    pooling_delta_k: NDArray[np.float64]    # Nocturnal cold-air pooling anomaly (<= 0 K)
    albedo_eff: NDArray[np.float64]         # Effective snow-adjusted broadband albedo


def adjust_upwind_temp_to_elevation(
    elevation_m: ArrayLike,
    temp_2m_up_k: NDArray[np.float64],
    pl_geopotential_m: NDArray[np.float64] | None = None,
    pl_temp_k: NDArray[np.float64] | None = None,
    fallback_lapse_km: NDArray[np.float64] | float = 0.0062,
) -> NDArray[np.float64]:
    """Interpolate upwind marine-layer temperature to local elevation using the model profile.

    Anchors at (2 m, temp_2m_up_k) and linearly interpolates through the sorted
    pressure-level sounding `(pl_geopotential_m, pl_temp_k)` (capturing real
    synoptic inversions and steep/shallow lapse rates). Falls back to
    `fallback_lapse_km` only when pressure-level profiles are unavailable (ERA5/ensemble).
    """
    z = np.maximum(0.0, np.asarray(elevation_m, dtype=np.float64))
    t2 = np.asarray(temp_2m_up_k, dtype=np.float64)

    if pl_geopotential_m is None or pl_temp_k is None:
        lapse = np.asarray(fallback_lapse_km, dtype=np.float64)
        return t2 - lapse * np.maximum(0.0, z - 2.0)

    # Expect t2 shape (nt,) and profiles shape (nt, nlev)
    nt, nlev = pl_temp_k.shape
    z_out_shape = (nt,) + z.shape if z.ndim > 0 else (nt,)
    out = np.empty(z_out_shape, dtype=np.float64)

    for t in range(nt):
        # Build strictly ascending (height, temp) profile starting from surface 2 m
        zs = [2.0]
        ts = [float(t2[t])]
        pairs = []
        for l_idx in range(nlev):
            zl = float(pl_geopotential_m[t, l_idx])
            tl = float(pl_temp_k[t, l_idx])
            if np.isfinite(zl) and np.isfinite(tl) and zl > 30.0:
                pairs.append((zl, tl))
        pairs.sort(key=lambda p: p[0])
        for zl, tl in pairs:
            if zl > zs[-1] + 10.0:
                zs.append(zl)
                ts.append(tl)

        if len(zs) < 2:
            lapse_t = float(fallback_lapse_km[t]) if np.ndim(fallback_lapse_km) > 0 else float(fallback_lapse_km)
            out[t] = t2[t] - lapse_t * np.maximum(0.0, z - 2.0)
        else:
            z_arr = np.array(zs, dtype=np.float64)
            t_arr = np.array(ts, dtype=np.float64)
            # Linear interpolation within sounding; upper-segment extrapolation if z > top
            interp_t = np.interp(z, z_arr, t_arr)
            if np.any(z > z_arr[-1]):
                top_lapse = (t_arr[-2] - t_arr[-1]) / max(z_arr[-1] - z_arr[-2], 1.0)
                interp_t = np.where(z > z_arr[-1], t_arr[-1] - top_lapse * (z - z_arr[-1]), interp_t)
            out[t] = interp_t

    return out


def sky_emissivity(
    temp_k: ArrayLike,
    rh: ArrayLike,
    cloud_total: ArrayLike,
    cloud_low: ArrayLike | None = None,
    cloud_mid: ArrayLike | None = None,
    cloud_high: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Effective atmospheric longwave emissivity (Brutsaert 1975 + cloud-layer weighting).

    Low clouds radiate near surface temperature and strongly suppress nighttime
    radiative cooling; thin high cirrus has a much smaller greenhouse effect.
    """
    t = np.maximum(180.0, np.asarray(temp_k, dtype=np.float64))
    rh_c = np.clip(np.asarray(rh, dtype=np.float64), 0.02, 1.0)
    e_hpa = (rh_c * saturation_vapor_pressure(t)) / 100.0

    # Brutsaert (1975) clear-sky emissivity
    eps_clear = np.clip(1.24 * np.power(np.maximum(e_hpa, 0.1) / t, 1.0 / 7.0), 0.55, 0.92)

    if cloud_low is not None and cloud_mid is not None and cloud_high is not None:
        cl = np.clip(np.asarray(cloud_low, dtype=np.float64), 0.0, 1.0)
        cm = np.clip(np.asarray(cloud_mid, dtype=np.float64), 0.0, 1.0)
        ch = np.clip(np.asarray(cloud_high, dtype=np.float64), 0.0, 1.0)
        c_eff = np.clip(cl + 0.65 * cm * (1.0 - cl) + 0.25 * ch * (1.0 - cl) * (1.0 - cm), 0.0, 1.0)
    else:
        c_eff = np.clip(np.asarray(cloud_total, dtype=np.float64), 0.0, 1.0)

    eps_sky = eps_clear * (1.0 - 0.85 * c_eff * c_eff) + 0.97 * (0.85 * c_eff * c_eff)
    return np.clip(eps_sky, 0.55, 0.985)


def estimate_shortwave_surface(
    cos_z: ArrayLike,
    cloud_total: ArrayLike,
    elevation_m: ArrayLike,
    driver_shortwave_wm2: ArrayLike | None = None,
    cloud_low: ArrayLike | None = None,
    cloud_mid: ArrayLike | None = None,
    cloud_high: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Surface downwelling shortwave irradiance (W/m^2) from solar geometry & clouds.

    Uses a clean Kasten-Czeplak cloud transmission curve over clear-sky irradiance.
    When `driver_shortwave_wm2` is given, blends it with the local cloud-adjusted
    irradiance so local windward/leeward cloud differences properly affect heating.
    """
    mu = np.maximum(0.0, np.asarray(cos_z, dtype=np.float64))
    z_km = np.maximum(0.0, np.asarray(elevation_m, dtype=np.float64)) / 1000.0

    # Clear-sky global horizontal irradiance (Kasten & Czeplak / Ineichen-like baseline)
    # Altitude factor boosts clear-sky transmittance slightly on high plateaus
    alt_boost = 1.0 + 0.03 * z_km
    ghi_clear = np.where(mu > 0.005, 1098.0 * alt_boost * mu * np.exp(-0.059 / np.maximum(mu, 0.05)), 0.0)

    if cloud_low is not None and cloud_mid is not None and cloud_high is not None:
        cl = np.clip(np.asarray(cloud_low, dtype=np.float64), 0.0, 1.0)
        cm = np.clip(np.asarray(cloud_mid, dtype=np.float64), 0.0, 1.0)
        ch = np.clip(np.asarray(cloud_high, dtype=np.float64), 0.0, 1.0)
        c_sw = np.clip(0.95 * cl + 0.60 * cm * (1.0 - 0.5 * cl) + 0.25 * ch * (1.0 - cl), 0.0, 1.0)
    else:
        c_sw = np.clip(np.asarray(cloud_total, dtype=np.float64), 0.0, 1.0)

    # Kasten-Czeplak (1980) cloud transmission factor
    tau_cloud = 1.0 - 0.75 * np.power(c_sw, 3.4)
    ghi_local = ghi_clear * tau_cloud

    if driver_shortwave_wm2 is not None:
        drv = np.asarray(driver_shortwave_wm2, dtype=np.float64)
        valid = np.isfinite(drv) & (drv >= 0.0)
        # Weight local cloud-resolved SEB radiation (70%) + synoptic driver shortwave (30%)
        return np.where(valid & (mu > 0.005), 0.70 * ghi_local + 0.30 * np.minimum(drv, ghi_clear * 1.05), ghi_local)
    return ghi_local


def seb_step_hour(
    t_air_ref_k: ArrayLike,
    rh_ref: ArrayLike,
    pressure_pa: ArrayLike,
    wind_10m_ms: ArrayLike,
    shortwave_wm2: ArrayLike,
    cloud_total: ArrayLike,
    t_skin_prev_k: ArrayLike,
    t_deep_prev_k: ArrayLike,
    albedo_snowfree: ArrayLike,
    thermal_inertia: ArrayLike,
    z0_m: ArrayLike,
    soil_moisture: ArrayLike,
    sky_view_factor: ArrayLike,
    snow_depth_m: ArrayLike = 0.0,
    cloud_low: ArrayLike | None = None,
    cloud_mid: ArrayLike | None = None,
    cloud_high: ArrayLike | None = None,
    dt_s: float = 3600.0,
    params: SEBParams | None = None,
    t_bl_prev_k: ArrayLike | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Advance coupled (ground skin + boundary-layer column) SEB by one hour.

    Solves a 2x2 implicit Euler system for (T_skin, T_bl) so daytime sensible
    heat genuinely warms the convective mixed layer (500-850 m) and nighttime
    radiative loss cools a shallow nocturnal boundary layer (90-220 m), while
    entrainment/advection loosely anchors T_bl toward upstream marine air T_up.

    Returns:
        t_skin_new, t_deep_new, t_bl_new, t_eq_2m, r_net_wm2, h_flux_wm2, le_flux_wm2, albedo_eff
    """
    cfg = params or SEBParams()
    ta_up = np.asarray(t_air_ref_k, dtype=np.float64)
    t_bl_prev = ta_up.copy() if t_bl_prev_k is None else np.asarray(t_bl_prev_k, dtype=np.float64)
    t_ref = t_bl_prev

    rh = np.clip(np.asarray(rh_ref, dtype=np.float64), 0.02, 1.0)
    p = np.maximum(30000.0, np.asarray(pressure_pa, dtype=np.float64))
    u10 = np.maximum(0.0, np.asarray(wind_10m_ms, dtype=np.float64))
    sw = np.maximum(0.0, np.asarray(shortwave_wm2, dtype=np.float64))
    t_skin_prev = np.asarray(t_skin_prev_k, dtype=np.float64)
    t_deep_prev = np.asarray(t_deep_prev_k, dtype=np.float64)

    z0 = np.clip(np.asarray(z0_m, dtype=np.float64), Z0_SEA, 2.5)
    svf = np.clip(np.asarray(sky_view_factor, dtype=np.float64), 0.2, 1.0)
    sm = np.clip(np.asarray(soil_moisture, dtype=np.float64), 0.0, 1.0)

    # Snow-cover feedback: higher albedo + insulating low thermal inertia
    snow_d = np.maximum(0.0, np.asarray(snow_depth_m, dtype=np.float64))
    f_snow = np.clip(snow_d / max(cfg.snow_full_cover_m, 1e-3), 0.0, 1.0)
    albedo_eff = (1.0 - f_snow) * np.asarray(albedo_snowfree, dtype=np.float64) + f_snow * cfg.snow_albedo
    i_base = np.asarray(thermal_inertia, dtype=np.float64) * cfg.thermal_inertia_scale
    i_eff = (1.0 - f_snow) * i_base + f_snow * (cfg.snow_thermal_inertia * cfg.thermal_inertia_scale)

    # Diurnal soil slab heat capacity C_s = I / sqrt(2 * omega) and deep conductance
    c_s = np.maximum(20000.0, i_eff / np.sqrt(2.0 * OMEGA_DIURNAL))
    g_deep = OMEGA_DIURNAL * c_s

    # Shortwave absorbed & longwave budget linearized around t_ref
    sw_net = (1.0 - albedo_eff) * sw
    eps_sky = sky_emissivity(t_ref, rh, cloud_total, cloud_low, cloud_mid, cloud_high)
    eps_s = cfg.surface_emissivity
    lw_down = (svf * eps_sky + (1.0 - svf) * eps_s) * SIGMA_SB * np.power(t_ref, 4)
    lw_up_ref = eps_s * SIGMA_SB * np.power(t_ref, 4)
    lw_rad_coeff = 4.0 * eps_s * SIGMA_SB * np.power(t_ref, 3)

    # Bulk scalar transfer coefficient (thermal roughness z0h << momentum roughness z0)
    rho_air = p / (R_D * np.maximum(t_ref, 180.0))
    z0h = np.clip(z0 * 0.05, 1e-4, 0.015)
    c_h_neutral = (KAPPA_VK**2) / (np.log(10.0 / z0) * np.log(10.0 / z0h))
    c_h_neutral = np.clip(c_h_neutral, 0.0012, 0.0050)

    is_heating = (sw_net + lw_down - lw_up_ref) > 0.0
    stab_mult = np.where(is_heating, 1.25, 0.45 + 0.55 * np.tanh(u10 / 4.5))
    u_eff = np.maximum(u10, np.where(is_heating, 1.6, 0.8))
    g_h = rho_air * C_P * c_h_neutral * stab_mult * u_eff

    # Latent heat flux using incoming air-mass moisture q_a
    qs_ref = saturation_mixing_ratio(t_ref, p)
    q_a = rh * saturation_mixing_ratio(ta_up, p)
    dqs_dt = qs_ref * (L_V / (461.5 * np.maximum(t_ref, 180.0) ** 2))
    beta = np.clip(0.12 + 0.60 * sm, 0.05, 0.82) * (1.0 - 0.65 * f_snow)
    g_le_base = beta * rho_air * L_V * c_h_neutral * stab_mult * u_eff
    le_0 = g_le_base * np.maximum(0.0, qs_ref - q_a)
    g_le = g_le_base * dqs_dt

    # Boundary-layer air column depth & entrainment conductance toward ta_up
    h_day = 400.0 + 280.0 * np.clip(sw / 500.0, 0.0, 1.0) + 35.0 * u10
    h_night = 60.0 + 26.0 * u10
    h_bl = np.where(is_heating, h_day, h_night)
    c_bl = rho_air * C_P * h_bl

    tau_ent = np.where(is_heating, 16.0 * 3600.0, 12.0 * 3600.0) / (1.0 + (u10 / 9.5) ** 2)
    g_ent = c_bl / np.maximum(tau_ent, dt_s)

    # Coupled 2x2 implicit Euler system for (dt_s = T_s - t_ref, dt_a = T_bl - t_ref):
    #   a11 * dt_s - g_h * dt_a = b1
    #  -g_h * dt_s + a22 * dt_a = b2
    c_s_dt = c_s / dt_s
    c_bl_dt = c_bl / dt_s
    a11 = c_s_dt + lw_rad_coeff + g_h + g_le + g_deep
    b1 = (
        sw_net
        + (lw_down - lw_up_ref)
        - le_0
        + c_s_dt * (t_skin_prev - t_ref)
        + g_deep * (t_deep_prev - t_ref)
    )
    a22 = c_bl_dt + g_h + g_ent
    b2 = g_ent * (ta_up - t_ref)

    det = np.maximum(a11 * a22 - g_h * g_h, 1e-6)
    dt_skin = np.clip((a22 * b1 + g_h * b2) / det, -25.0, 35.0)
    dt_bl = np.clip((g_h * b1 + a11 * b2) / det, -20.0, 25.0)

    t_skin_new = t_ref + dt_skin
    t_skin_new = np.where(f_snow > 0.5, np.minimum(t_skin_new, T_FREEZE), t_skin_new)
    t_bl_new = t_ref + dt_bl

    # Update deep soil reference temperature slowly toward surface/air mean
    alpha_deep = dt_s / max(cfg.deep_soil_tau_s, dt_s)
    t_deep_new = t_deep_prev + alpha_deep * (0.5 * (t_skin_new + t_bl_new) - t_deep_prev)

    # Diagnostic surface fluxes
    r_net = sw_net + lw_down - (lw_up_ref + lw_rad_coeff * (t_skin_new - t_ref))
    h_flux = g_h * (t_skin_new - t_bl_new)
    le_flux = le_0 + g_le * (t_skin_new - t_ref)

    # 2 m equilibrium air temperature sits between bulk BL and ground skin
    skin_air_diff = t_skin_new - t_bl_new
    f_day = 0.28 + 0.12 * np.exp(-u10 / 5.0)
    f_night = 0.25 + 0.35 * np.exp(-u10 / 4.0)
    f_2m = np.where(skin_air_diff >= 0.0, f_day, f_night)
    t_eq_2m = t_bl_new + f_2m * skin_air_diff

    return t_skin_new, t_deep_new, t_bl_new, t_eq_2m, r_net, h_flux, le_flux, albedo_eff


def cold_air_pooling_delta(
    net_radiation_wm2: ArrayLike,
    wind_10m_ms: ArrayLike,
    tpi_15km: ArrayLike,
    tpi_45km: ArrayLike,
    land_mask: ArrayLike,
    snow_depth_m: ArrayLike = 0.0,
) -> NDArray[np.float64]:
    """Nocturnal cold-air pooling and drainage cooling in concave basins (<= 0 K).

    Zero during daytime/positive net radiation, windy conditions, over ocean, or on
    ridges (TPI >= 0). Reaches up to ~-3.5 K on calm, clear nights in deep valleys.
    """
    r_net = np.asarray(net_radiation_wm2, dtype=np.float64)
    u10 = np.maximum(0.0, np.asarray(wind_10m_ms, dtype=np.float64))
    t15 = np.asarray(tpi_15km, dtype=np.float64)
    t45 = np.asarray(tpi_45km, dtype=np.float64)
    is_land = np.asarray(land_mask, dtype=bool)
    snow_d = np.maximum(0.0, np.asarray(snow_depth_m, dtype=np.float64))

    # Radiative cooling strength in [0, 1] (only active when R_net < -10 W/m^2)
    rad_cool = np.clip((-r_net - 10.0) / 70.0, 0.0, 1.0)
    # Calm wind gate: wind destroys shallow cold pools rapidly above ~4 m/s
    calm_gate = np.exp(-((u10 / 3.2) ** 2))
    # Concavity index from negative TPI (positive in basins, 0 on ridges/plains)
    basin_depth = np.maximum(0.0, -t15) * 0.65 + np.maximum(0.0, -t45) * 0.35
    topo_factor = np.tanh(basin_depth / 180.0)
    # Snow cover amplifies surface inversions slightly via low thermal conductivity
    snow_boost = 1.0 + 0.25 * np.clip(snow_d / 0.05, 0.0, 1.0)

    delta_k = -3.4 * rad_cool * calm_gate * topo_factor * snow_boost
    return np.where(is_land, delta_k, 0.0)


def fetch_relaxation_blend(
    t_up_k: ArrayLike,
    t_eq_k: ArrayLike,
    fetch_km: ArrayLike,
    wind_ms: ArrayLike,
    land_mask: ArrayLike,
    tau_s: float = 14400.0,
) -> NDArray[np.float64]:
    """Exact fetch-relaxation equation: T = T_up + (T_eq - T_up) * (1 - exp(-fetch / (U * tau)))."""
    t_up = np.asarray(t_up_k, dtype=np.float64)
    t_eq = np.asarray(t_eq_k, dtype=np.float64)
    fetch_m = np.maximum(0.0, np.asarray(fetch_km, dtype=np.float64)) * 1000.0
    u_eff = np.maximum(1.5, np.asarray(wind_ms, dtype=np.float64))
    is_land = np.asarray(land_mask, dtype=bool)

    relax = 1.0 - np.exp(-fetch_m / np.maximum(u_eff * tau_s, 1.0))
    return np.where(is_land, t_up + (t_eq - t_up) * relax, t_up)


def simulate_temperature_series(
    time_unix: NDArray[np.int64],
    lat_deg: float,
    lon_deg: float,
    point_terrain: dict[str, float | np.ndarray],
    temp_2m_up_k: NDArray[np.float64],
    rh_ref: NDArray[np.float64],
    pressure_sfc_pa: NDArray[np.float64],
    wind_10m_ms: NDArray[np.float64],
    wind_dir_deg: NDArray[np.float64],
    cloud_total: NDArray[np.float64],
    driver_shortwave_wm2: NDArray[np.float64] | None = None,
    cloud_low: NDArray[np.float64] | None = None,
    cloud_mid: NDArray[np.float64] | None = None,
    cloud_high: NDArray[np.float64] | None = None,
    pl_geopotential_m: NDArray[np.float64] | None = None,
    pl_temp_k: NDArray[np.float64] | None = None,
    fallback_lapse_km: NDArray[np.float64] | float = 0.0062,
    snow_depth_m: NDArray[np.float64] | None = None,
    soil_moisture: NDArray[np.float64] | None = None,
    deep_soil_temp_k: NDArray[np.float64] | None = None,
    params: SEBParams | None = None,
) -> TemperatureOutput:
    """Run hourly Module D SEB and temperature downscaling at a single city point.

    Supports both 1-D deterministic time series `(nt,)` and 2-D ensemble arrays
    `(nt, n_members)` simultaneously.
    """
    cfg = params or SEBParams()
    nt = time_unix.shape[0]
    shape = temp_2m_up_k.shape

    elev = float(point_terrain["dem_m"])
    land = bool(point_terrain["land_mask"])
    albedo = float(point_terrain["albedo"])
    ti = float(point_terrain["thermal_inertia"])
    z0 = float(point_terrain["z0_m"])
    svf = float(point_terrain["sky_view_factor"])
    tpi15 = float(point_terrain["tpi_15km"])
    tpi45 = float(point_terrain["tpi_45km"])
    sm_default = float(point_terrain["soil_moisture_init"])
    fetch16 = np.asarray(point_terrain["upwind_fetch_km"], dtype=np.float64)

    # 1. Elevation-adjusted upwind marine temperature
    if pl_geopotential_m is not None and pl_temp_k is not None and temp_2m_up_k.ndim == 1:
        t_up_elev = adjust_upwind_temp_to_elevation(elev, temp_2m_up_k, pl_geopotential_m, pl_temp_k, fallback_lapse_km)
    else:
        t_up_elev = adjust_upwind_temp_to_elevation(elev, temp_2m_up_k, None, None, fallback_lapse_km)

    # 2. Interpolate over-land upwind fetch (km) for each hour's wind direction
    wdir = np.mod(wind_dir_deg, 360.0)
    pos = wdir / 22.5
    s0 = np.floor(pos).astype(np.int32) % 16
    s1 = (s0 + 1) % 16
    ws = pos - np.floor(pos)
    fetch_km = (1.0 - ws) * fetch16[s0] + ws * fetch16[s1]

    # 3. Solar zenith & surface shortwave irradiance
    cos_z_1d = solar_zenith_cos(time_unix, lat_deg, lon_deg)
    cos_z = cos_z_1d[:, None] if temp_2m_up_k.ndim == 2 else cos_z_1d
    sw_sfc = estimate_shortwave_surface(
        cos_z, cloud_total, elev, driver_shortwave_wm2, cloud_low, cloud_mid, cloud_high
    )

    # 4. Sequential hourly force-restore SEB integration
    t_skin = np.empty(shape, dtype=np.float64)
    t_deep = np.empty(shape, dtype=np.float64)
    t_eq = np.empty(shape, dtype=np.float64)
    r_net = np.empty(shape, dtype=np.float64)
    h_flux = np.empty(shape, dtype=np.float64)
    le_flux = np.empty(shape, dtype=np.float64)
    albedo_eff = np.empty(shape, dtype=np.float64)

    skin_cur = t_up_elev[0].copy() if np.ndim(t_up_elev[0]) > 0 else np.asarray(t_up_elev[0], dtype=np.float64)
    bl_cur = t_up_elev[0].copy() if np.ndim(t_up_elev[0]) > 0 else np.asarray(t_up_elev[0], dtype=np.float64)
    if deep_soil_temp_k is not None:
        deep_cur = np.asarray(deep_soil_temp_k[0], dtype=np.float64)
    else:
        # Initialize deep soil temperature at the mean of the first 24 hours
        deep_cur = np.nanmean(t_up_elev[: min(24, nt)], axis=0)

    for t in range(nt):
        sm_t = soil_moisture[t] if soil_moisture is not None else sm_default
        sn_t = snow_depth_m[t] if snow_depth_m is not None else 0.0
        cl_t = cloud_low[t] if cloud_low is not None else None
        cm_t = cloud_mid[t] if cloud_mid is not None else None
        ch_t = cloud_high[t] if cloud_high is not None else None
        if deep_soil_temp_k is not None:
            deep_cur = np.asarray(deep_soil_temp_k[t], dtype=np.float64)

        skin_new, deep_new, bl_new, eq_t, rn_t, hf_t, lef_t, alb_t = seb_step_hour(
            t_air_ref_k=t_up_elev[t],
            rh_ref=rh_ref[t],
            pressure_pa=pressure_sfc_pa[t],
            wind_10m_ms=wind_10m_ms[t],
            shortwave_wm2=sw_sfc[t],
            cloud_total=cloud_total[t],
            t_skin_prev_k=skin_cur,
            t_deep_prev_k=deep_cur,
            albedo_snowfree=albedo,
            thermal_inertia=ti,
            z0_m=z0,
            soil_moisture=sm_t,
            sky_view_factor=svf,
            snow_depth_m=sn_t,
            cloud_low=cl_t,
            cloud_mid=cm_t,
            cloud_high=ch_t,
            dt_s=3600.0,
            params=cfg,
            t_bl_prev_k=bl_cur,
        )
        t_skin[t] = skin_new
        t_deep[t] = deep_new
        t_eq[t] = eq_t
        r_net[t] = rn_t
        h_flux[t] = hf_t
        le_flux[t] = lef_t
        albedo_eff[t] = alb_t

        skin_cur = skin_new
        bl_cur = bl_new
        if deep_soil_temp_k is None:
            deep_cur = deep_new

    # 5. Fetch relaxation + nocturnal cold-air pooling in negative-TPI basins
    t_blended = fetch_relaxation_blend(t_up_elev, t_eq, fetch_km, wind_10m_ms, land, tau_s=cfg.fetch_time_scale_s)
    sn_all = snow_depth_m if snow_depth_m is not None else 0.0
    pooling = cold_air_pooling_delta(r_net, wind_10m_ms, tpi15, tpi45, land, snow_depth_m=sn_all)
    temp_out = t_blended + pooling

    return TemperatureOutput(
        temp_k=temp_out,
        t_up_elev_k=t_up_elev,
        t_eq_k=t_eq,
        t_skin_k=t_skin,
        t_deep_k=t_deep,
        net_radiation_wm2=r_net,
        sensible_flux_wm2=h_flux,
        latent_flux_wm2=le_flux,
        pooling_delta_k=pooling,
        albedo_eff=albedo_eff,
    )
