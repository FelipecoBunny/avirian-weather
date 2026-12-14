"""Module H — Stateless two-layer soil temperature, soil moisture, and snowpack.

Plain-language summary:
To keep every pipeline run 100% reproducible without carrying hidden state files
between hourly CI jobs, this module spins up soil temperatures, soil moisture,
and snowpack from scratch over 21 days of driver history, then steps forward
through the -48 h .. +240 h window.

Snowpack energy balance includes four melt terms:
  1. Net radiation on snow (shortwave with aging snow albedo + longwave)
  2. Sensible heat flux from above-freezing air
  3. Rain-on-snow sensible heat from liquid rain hitting the snowpack
  4. Ground heat flux conducted upward from warm topsoil (so light snow falling
     on warm ground melts quickly while removing latent heat from the topsoil).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from avw.physics.constants import (
    C_P,
    G,
    KAPPA_VK,
    L_F,
    L_V,
    R_D,
    SIGMA_SB,
    T_FREEZE,
    solar_zenith_cos,
)
from avw.physics.precip_vis import classify_precipitation_phase
from avw.physics.temperature import estimate_shortwave_surface, sky_emissivity

C_WATER: float = 4186.0          # Specific heat of liquid water (J kg^-1 K^-1)
RHO_WATER: float = 1000.0        # Liquid water density (kg m^-3)
Z0_SNOW: float = 0.003           # Aerodynamic roughness of snow surface (m)


@dataclass(frozen=True)
class SoilSnowParams:
    """Physical parameters for the two-layer soil and single-layer snowpack model."""

    topsoil_depth_m: float = 0.10        # Reactive top soil layer (m)
    deepsoil_depth_m: float = 0.60       # Multi-day subsoil reservoir (m)
    soil_heat_cap_jm3k: float = 2.2e6    # Volumetric heat capacity of moist soil (J m^-3 K^-1)
    soil_conductivity_wmk: float = 1.25  # Soil thermal conductivity (W m^-1 K^-1)
    soil_bucket_mm: float = 120.0        # Root-zone water storage capacity (mm)
    snow_fresh_albedo: float = 0.82
    snow_old_albedo: float = 0.55
    snow_albedo_decay_days: float = 4.0
    snow_max_density_kgm3: float = 420.0


@dataclass(frozen=True)
class SoilSnowState:
    """Instantaneous state vector handed from the 21-day spin-up into the forecast run."""

    t_soil_top_k: NDArray[np.float64]     # Scalar or (n_members,)
    t_soil_deep_k: NDArray[np.float64]
    soil_moisture: NDArray[np.float64]    # [0.10, 1.0]
    swe_mm: NDArray[np.float64]           # Snow water equivalent (mm == kg m^-2)
    snow_density_kgm3: NDArray[np.float64]
    snow_age_h: NDArray[np.float64]       # Hours since last fresh snow


@dataclass(frozen=True)
class SoilSnowOutput:
    """Hourly soil and snowpack time series (works for `(nt,)` and `(nt, n_members)`)."""

    t_soil_top_k: NDArray[np.float64]
    t_soil_deep_k: NDArray[np.float64]
    soil_moisture: NDArray[np.float64]
    swe_mm: NDArray[np.float64]
    snow_depth_m: NDArray[np.float64]
    snow_depth_cm: NDArray[np.float64]
    snow_density_kgm3: NDArray[np.float64]
    melt_mm: NDArray[np.float64]          # Hourly snowmelt water equivalent (mm/h)
    ground_heat_flux_wm2: NDArray[np.float64]
    final_state: SoilSnowState


def make_initial_state(
    t_init_k: float | NDArray[np.float64],
    soil_moisture_init: float = 0.55,
) -> SoilSnowState:
    """Create a clean snow-free initial state at the start of the 21-day spin-up."""
    t0 = np.asarray(t_init_k, dtype=np.float64)
    return SoilSnowState(
        t_soil_top_k=t0.copy(),
        t_soil_deep_k=t0.copy(),
        soil_moisture=np.full_like(t0, np.clip(soil_moisture_init, 0.10, 1.0)),
        swe_mm=np.zeros_like(t0),
        snow_density_kgm3=np.full_like(t0, 120.0),
        snow_age_h=np.zeros_like(t0),
    )


def broadcast_state_to_members(state: SoilSnowState, n_members: int) -> SoilSnowState:
    """Broadcast a scalar spin-up state to `(n_members,)` for vectorized ensemble runs."""
    def _b(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full(n_members, float(np.asarray(x).item()), dtype=np.float64)

    return SoilSnowState(
        t_soil_top_k=_b(state.t_soil_top_k),
        t_soil_deep_k=_b(state.t_soil_deep_k),
        soil_moisture=_b(state.soil_moisture),
        swe_mm=_b(state.swe_mm),
        snow_density_kgm3=_b(state.snow_density_kgm3),
        snow_age_h=_b(state.snow_age_h),
    )


def step_soil_snow_hour(
    state: SoilSnowState,
    temp_air_k: NDArray[np.float64] | float,
    rh: NDArray[np.float64] | float,
    pressure_sfc_pa: NDArray[np.float64] | float,
    wind_10m_ms: NDArray[np.float64] | float,
    shortwave_wm2: NDArray[np.float64] | float,
    cloud_total: NDArray[np.float64] | float,
    rain_mm: NDArray[np.float64] | float,
    snow_we_mm: NDArray[np.float64] | float,
    slr: NDArray[np.float64] | float,
    albedo_bare: float,
    z0_bare_m: float,
    sky_view_factor: float = 1.0,
    dt_s: float = 3600.0,
    params: SoilSnowParams | None = None,
) -> tuple[SoilSnowState, NDArray[np.float64], NDArray[np.float64]]:
    """Advance two-layer soil temperature, soil moisture, and snowpack by one hour.

    Returns:
        new_state, melt_mm, ground_heat_flux_wm2
    """
    cfg = params or SoilSnowParams()

    ta = np.asarray(temp_air_k, dtype=np.float64)
    rh_c = np.clip(np.asarray(rh, dtype=np.float64), 0.05, 1.0)
    p = np.maximum(50000.0, np.asarray(pressure_sfc_pa, dtype=np.float64))
    u10 = np.maximum(0.0, np.asarray(wind_10m_ms, dtype=np.float64))
    sw = np.maximum(0.0, np.asarray(shortwave_wm2, dtype=np.float64))
    cld = np.clip(np.asarray(cloud_total, dtype=np.float64), 0.0, 1.0)
    rain = np.maximum(0.0, np.asarray(rain_mm, dtype=np.float64))
    snow_in = np.maximum(0.0, np.asarray(snow_we_mm, dtype=np.float64))
    slr_a = np.clip(np.asarray(slr, dtype=np.float64), 5.5, 22.0)

    t1 = state.t_soil_top_k.copy()
    t2 = state.t_soil_deep_k.copy()
    sm = state.soil_moisture.copy()
    swe = state.swe_mm.copy()
    rho_s = state.snow_density_kgm3.copy()
    age_h = state.snow_age_h.copy()

    # 1. Add fresh snowfall and mix density mass-weighted
    rho_new = np.clip(RHO_WATER / slr_a, 60.0, 220.0)
    swe_pre = swe + snow_in
    has_snow = swe_pre > 1e-4

    # Mass-weighted snow density update when fresh snow falls
    rho_mixed = np.where(
        swe_pre > 1e-4,
        (swe * rho_s + snow_in * rho_new) / np.maximum(swe_pre, 1e-6),
        120.0,
    )
    # Reset snow age proportionally when fresh snow refreshes the surface
    age_pre = np.where(
        snow_in >= 0.3,
        age_h * (swe / np.maximum(swe_pre, 1e-6)),
        np.where(has_snow, age_h + dt_s / 3600.0, 0.0),
    )

    # 2. Downwelling longwave radiation
    eps_sky = sky_emissivity(ta, rh_c, cld)
    lw_down = (sky_view_factor * eps_sky + (1.0 - sky_view_factor) * 0.96) * SIGMA_SB * np.power(ta, 4)

    # 3. Snowpack melt energy budget (only active where has_snow)
    # Aging snow albedo between fresh (~0.82) and old (~0.55)
    alb_snow = cfg.snow_old_albedo + (cfg.snow_fresh_albedo - cfg.snow_old_albedo) * np.exp(
        -age_pre / (24.0 * cfg.snow_albedo_decay_days)
    )
    # Net radiation on melting snow surface (T_snow_sfc = T_freeze)
    q_rad_snow = (1.0 - alb_snow) * sw + lw_down - 0.98 * SIGMA_SB * (T_FREEZE**4)

    # Sensible heat flux into snowpack
    rho_air = p / (R_D * np.maximum(ta, 180.0))
    c_h_snow = (KAPPA_VK**2) / (np.log(10.0 / Z0_SNOW) * np.log(10.0 / (0.1 * Z0_SNOW)))
    c_h_snow = float(np.clip(c_h_snow, 0.0012, 0.0045))
    q_sens_snow = rho_air * C_P * c_h_snow * np.maximum(u10, 1.0) * (ta - T_FREEZE)

    # Rain-on-snow sensible heat flux (W m^-2): rain_mm/3600 is kg m^-2 s^-1
    q_rain_snow = C_WATER * (rain / dt_s) * np.maximum(0.0, ta - T_FREEZE)

    # Ground heat flux from topsoil into the snowpack base (W m^-2).
    # Conduction across half the topsoil slab (0.05 m) plus direct warm-ground contact
    # for thin snow layers (< 5 mm SWE) so light snow on warm soil melts rapidly.
    k_g = cfg.soil_conductivity_wmk / (0.5 * cfg.topsoil_depth_m)  # ~25 W m^-2 K^-1
    thin_contact = 1.0 + 1.5 * np.exp(-swe_pre / 4.0)
    q_ground_snow = np.where(has_snow, k_g * thin_contact * (t1 - T_FREEZE), 0.0)
    # Cap upward heat extraction so topsoil cannot drop below freezing from melting alone
    c_top = cfg.soil_heat_cap_jm3k * cfg.topsoil_depth_m
    max_ground_out = np.maximum(0.0, (t1 - T_FREEZE) * c_top / dt_s)
    q_ground_snow = np.where(q_ground_snow > 0.0, np.minimum(q_ground_snow, max_ground_out), q_ground_snow)

    # Total melt energy (W m^-2) -> melt water equivalent (mm = kg m^-2)
    q_melt_total = q_rad_snow + q_sens_snow + q_rain_snow + np.maximum(0.0, q_ground_snow)
    melt_pot = np.where(has_snow & (q_melt_total > 0.0), (q_melt_total * dt_s) / L_F, 0.0)
    melt_mm = np.minimum(swe_pre, melt_pot)
    swe_new = swe_pre - melt_mm

    # Compact surviving snowpack slowly (faster when melting/wet)
    is_melting = melt_mm > 0.01
    compaction_tau_h = np.where(is_melting, 36.0, 144.0)
    rho_new_end = rho_mixed + (cfg.snow_max_density_kgm3 - rho_mixed) * (1.0 - np.exp(-(dt_s / 3600.0) / compaction_tau_h))
    surviving = swe_new > 1e-4
    swe_new = np.where(surviving, swe_new, 0.0)
    rho_end = np.where(surviving, np.clip(rho_new_end, 60.0, cfg.snow_max_density_kgm3), 120.0)
    age_end = np.where(surviving, age_pre, 0.0)

    # Actual ground heat flux extracted from topsoil by snow melt/cooling
    # When melt is limited by available SWE, only draw the heat actually consumed
    actual_snow_draw = np.where(
        has_snow & (melt_pot > 1e-6),
        q_ground_snow * np.minimum(1.0, melt_mm / np.maximum(melt_pot, 1e-6)),
        q_ground_snow,
    )

    # 4. Two-layer soil temperature update (implicit Euler)
    c_deep = cfg.soil_heat_cap_jm3k * cfg.deepsoil_depth_m
    # Conductive coupling between top layer center and deep layer center
    dz_12 = 0.5 * (cfg.topsoil_depth_m + cfg.deepsoil_depth_m)
    k_12 = cfg.soil_conductivity_wmk / dz_12

    # Bare-ground surface energy exchange for topsoil (blended off as snow cover thickens)
    snow_cover_frac = np.clip(swe_pre / 10.0, 0.0, 1.0)  # ~10 mm SWE (~8-10 cm) insulates ground
    z0_eff = max(float(z0_bare_m), 0.005)
    c_h_bare = float(np.clip((KAPPA_VK**2) / (np.log(10.0 / z0_eff) * np.log(10.0 / (0.1 * z0_eff))), 0.0015, 0.010))
    g_air = rho_air * C_P * c_h_bare * np.maximum(u10, 1.2)
    rad_lin = 4.0 * 0.96 * SIGMA_SB * np.power(ta, 3)

    sw_bare = (1.0 - albedo_bare) * sw
    lw_net_at_ta = lw_down - 0.96 * SIGMA_SB * np.power(ta, 4)
    # Approximate evaporative cooling proportional to net radiation & soil moisture
    evap_wm2 = np.clip(sm * 0.45 * np.maximum(0.0, sw_bare + lw_net_at_ta), 0.0, 260.0) * (1.0 - snow_cover_frac)
    bare_forcing = (1.0 - snow_cover_frac) * (sw_bare + lw_net_at_ta - evap_wm2)
    bare_cond = (1.0 - snow_cover_frac) * (g_air + rad_lin)

    # Coupled 2x2 implicit Euler linear system for (t1_new, t2_new):
    #   a11 * t1_new - k_12 * t2_new = rhs1
    #   -k_12 * t1_new + a22 * t2_new = rhs2
    a11 = (c_top / dt_s) + bare_cond + k_12
    rhs1 = (c_top / dt_s) * t1 + bare_cond * ta + bare_forcing - actual_snow_draw
    a22 = (c_deep / dt_s) + k_12
    rhs2 = (c_deep / dt_s) * t2

    det = a11 * a22 - k_12 * k_12
    t1_new = (a22 * rhs1 + k_12 * rhs2) / det
    t2_new = (k_12 * rhs1 + a11 * rhs2) / det

    # 5. Soil moisture leaky-bucket update (mm -> fraction [0.10, 1.0])
    evap_mm = (evap_wm2 * dt_s) / L_V
    storage_mm = sm * cfg.soil_bucket_mm + rain + melt_mm - evap_mm
    # Gentle gravitational drainage above field capacity (75% of bucket)
    drain_mm = np.maximum(0.0, storage_mm - 0.75 * cfg.soil_bucket_mm) * (dt_s / (36.0 * 3600.0))
    sm_new = np.clip((storage_mm - drain_mm) / cfg.soil_bucket_mm, 0.10, 1.0)

    new_state = SoilSnowState(
        t_soil_top_k=t1_new,
        t_soil_deep_k=t2_new,
        soil_moisture=sm_new,
        swe_mm=swe_new,
        snow_density_kgm3=rho_end,
        snow_age_h=age_end,
    )
    return new_state, melt_mm, actual_snow_draw


def run_soil_snow_series(
    initial_state: SoilSnowState,
    temp_air_k: NDArray[np.float64],
    rh: NDArray[np.float64],
    pressure_sfc_pa: NDArray[np.float64],
    wind_10m_ms: NDArray[np.float64],
    shortwave_wm2: NDArray[np.float64],
    cloud_total: NDArray[np.float64],
    rain_mm: NDArray[np.float64],
    snow_we_mm: NDArray[np.float64],
    slr: NDArray[np.float64],
    albedo_bare: float,
    z0_bare_m: float,
    sky_view_factor: float = 1.0,
    params: SoilSnowParams | None = None,
) -> SoilSnowOutput:
    """Integrate two-layer soil & snowpack across `(nt,)` or `(nt, n_members)`."""
    cfg = params or SoilSnowParams()
    shape = temp_air_k.shape
    nt = shape[0]

    t1_out = np.empty(shape, dtype=np.float64)
    t2_out = np.empty(shape, dtype=np.float64)
    sm_out = np.empty(shape, dtype=np.float64)
    swe_out = np.empty(shape, dtype=np.float64)
    depth_m_out = np.empty(shape, dtype=np.float64)
    rho_out = np.empty(shape, dtype=np.float64)
    melt_out = np.empty(shape, dtype=np.float64)
    gflux_out = np.empty(shape, dtype=np.float64)

    state = initial_state
    for t in range(nt):
        state, melt_t, gflux_t = step_soil_snow_hour(
            state=state,
            temp_air_k=temp_air_k[t],
            rh=rh[t],
            pressure_sfc_pa=pressure_sfc_pa[t],
            wind_10m_ms=wind_10m_ms[t],
            shortwave_wm2=shortwave_wm2[t],
            cloud_total=cloud_total[t],
            rain_mm=rain_mm[t],
            snow_we_mm=snow_we_mm[t],
            slr=slr[t],
            albedo_bare=albedo_bare,
            z0_bare_m=z0_bare_m,
            sky_view_factor=sky_view_factor,
            dt_s=3600.0,
            params=cfg,
        )
        t1_out[t] = state.t_soil_top_k
        t2_out[t] = state.t_soil_deep_k
        sm_out[t] = state.soil_moisture
        swe_out[t] = state.swe_mm
        rho_out[t] = state.snow_density_kgm3
        depth_m_out[t] = np.where(state.swe_mm > 1e-4, state.swe_mm / np.maximum(state.snow_density_kgm3, 60.0), 0.0)
        melt_out[t] = melt_t
        gflux_out[t] = gflux_t

    return SoilSnowOutput(
        t_soil_top_k=t1_out,
        t_soil_deep_k=t2_out,
        soil_moisture=sm_out,
        swe_mm=swe_out,
        snow_depth_m=depth_m_out,
        snow_depth_cm=depth_m_out * 100.0,
        snow_density_kgm3=rho_out,
        melt_mm=melt_out,
        ground_heat_flux_wm2=gflux_out,
        final_state=state,
    )


def spinup_soil_snow_from_history(
    spinup_time_unix: NDArray[np.int64],
    stop_before_unix: int,
    lat_deg: float,
    lon_deg: float,
    point_terrain: dict[str, float | np.ndarray],
    temp_2m_k: NDArray[np.float64],
    rh_2m: NDArray[np.float64],
    pressure_msl_pa: NDArray[np.float64],
    wind_speed_10m_ms: NDArray[np.float64],
    cloud_total: NDArray[np.float64],
    precip_mmh: NDArray[np.float64],
    shortwave_wm2: NDArray[np.float64] | None = None,
    precip_scale_factor: float = 1.0,
    params: SoilSnowParams | None = None,
) -> SoilSnowState:
    """Stateless 21-day spin-up up to `stop_before_unix` (the start of the -48 h window).

    Adjusts marine spin-up temperature to local elevation, derives rain/snow phase
    consistently via Module G, and integrates two-layer soil & snowpack cleanly.
    """
    keep = spinup_time_unix < stop_before_unix
    if not np.any(keep):
        t0 = float(np.nanmean(temp_2m_k[: min(24, temp_2m_k.size)]))
        return make_initial_state(t0, float(point_terrain["soil_moisture_init"]))

    ts = spinup_time_unix[keep]
    elev = float(point_terrain["dem_m"])
    t_raw = np.nan_to_num(temp_2m_k[keep], nan=float(np.nanmean(temp_2m_k)))
    # Adjust open-ocean driver spin-up temp to local elevation (6.2 K/km maritime lapse)
    t_loc = t_raw - 0.0062 * max(0.0, elev - 2.0)
    rh_loc = np.clip(np.nan_to_num(rh_2m[keep], nan=0.80), 0.10, 1.0)
    mslp = np.nan_to_num(pressure_msl_pa[keep], nan=101325.0)
    p_sfc = mslp * np.exp(-G * elev / (R_D * np.maximum(t_loc, 220.0)))
    u10 = np.maximum(0.0, np.nan_to_num(wind_speed_10m_ms[keep], nan=4.0)) * 0.65
    cld = np.clip(np.nan_to_num(cloud_total[keep], nan=0.65), 0.0, 1.0)
    p_tot = np.maximum(0.0, np.nan_to_num(precip_mmh[keep], nan=0.0)) * max(0.1, precip_scale_factor)

    cos_z = solar_zenith_cos(ts, lat_deg, lon_deg)
    sw_drv = shortwave_wm2[keep] if shortwave_wm2 is not None else None
    sw_loc = estimate_shortwave_surface(cos_z, cld, elev, sw_drv)

    fl_est = np.maximum(0.0, (t_raw - T_FREEZE) / 0.0062)
    _, _, rain_mm, snow_we_mm, _, slr, _ = classify_precipitation_phase(
        precip_mmh=p_tot,
        temp_k=t_loc,
        rh=rh_loc,
        pressure_sfc_pa=p_sfc,
        freezing_level_m=fl_est,
        elevation_m=elev,
        wind_10m_ms=u10,
    )

    init_t = float(np.mean(t_loc[: min(48, t_loc.size)]))
    init_state = make_initial_state(init_t, float(point_terrain["soil_moisture_init"]))
    out = run_soil_snow_series(
        initial_state=init_state,
        temp_air_k=t_loc,
        rh=rh_loc,
        pressure_sfc_pa=p_sfc,
        wind_10m_ms=u10,
        shortwave_wm2=sw_loc,
        cloud_total=cld,
        rain_mm=rain_mm,
        snow_we_mm=snow_we_mm,
        slr=slr,
        albedo_bare=float(point_terrain["albedo"]),
        z0_bare_m=float(point_terrain["z0_m"]),
        sky_view_factor=float(point_terrain["sky_view_factor"]),
        params=params,
    )
    return out.final_state
