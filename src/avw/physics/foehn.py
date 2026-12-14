"""Module E — Parcel streamline foehn and lee-warming model.

Plain-language summary:
When moist marine air climbs over the Western Coastal Range (crest ~1,463 m west
of Valia), water vapor condenses into clouds and rains out on the windward slopes,
releasing latent heat into the air. Descending the lee side into Valia Basin, that
now-drier air warms at the steeper dry-adiabatic rate (9.8 K/km instead of the
moist ~5.5 K/km), arriving noticeably warmer and drier — a classic foehn wind.

This module:
  1. Traces the 16-sector upwind terrain barrier height directly from the 1 km DEM.
  2. Lifts a surface marine parcel dry-adiabatically to its LCL, then moist-
     adiabatically to the upwind crest.
  3. Uses Module B's orographic precipitation response to set the fraction of
     condensed water rained out on the windward slope (remaining cloud liquid
     re-evaporates during descent).
  4. Descends dry-adiabatically to city elevation and mixes partially with the
     leeward ambient air using `foehn_mixing_efficiency` (calibration.yml).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from avw.physics.constants import (
    C_P,
    G,
    GAMMA_D,
    L_V,
    R_D,
    dewpoint_from_vapor_pressure,
    mixing_ratio_from_vapor_pressure,
    moist_adiabatic_lapse_rate,
    saturation_mixing_ratio,
    saturation_vapor_pressure,
    vapor_pressure_from_mixing_ratio,
)


@dataclass(frozen=True)
class FoehnParams:
    """Structural & physical parameters for Module E."""

    foehn_mixing_efficiency: float = 0.55   # calibration.yml window [0.30, 0.80]
    min_cross_barrier_wind_ms: float = 2.5  # Minimum wind to drive lee descent
    max_search_km: float = 160.0            # Max upwind ray distance to look for a barrier


@dataclass(frozen=True)
class UpwindBarrierProfile:
    """Precomputed 16-sector upwind mountain barrier heights for one city."""

    crest_height_m: NDArray[np.float64]     # shape (16,) peak elevation along upwind ray
    crest_distance_km: NDArray[np.float64]  # shape (16,) distance to that peak
    city_elevation_m: float


@dataclass(frozen=True)
class FoehnOutput:
    """Outputs of Module E parcel foehn model."""

    foehn_index: NDArray[np.float64]        # [0, 1] dimensionless foehn strength
    delta_temp_k: NDArray[np.float64]       # Warming added to lee temperature (>= 0 K)
    delta_q_kgkg: NDArray[np.float64]       # Mixing-ratio drying removed (<= 0 kg/kg)
    temp_k: NDArray[np.float64]             # Post-foehn air temperature (K)
    dew_point_k: NDArray[np.float64]        # Post-foehn dew point (K, <= temp_k)
    mixing_ratio_kgkg: NDArray[np.float64]  # Post-foehn mixing ratio (kg/kg)
    upwind_crest_m: NDArray[np.float64]     # Active upwind barrier height for each hour (m)


def compute_upwind_barrier_profile(
    dem_m: NDArray[np.floating],
    land_mask: NDArray[np.bool_],
    iy: int,
    ix: int,
    grid_spacing_km: float = 1.0,
    max_search_km: float = 160.0,
) -> UpwindBarrierProfile:
    """Trace 16 compass rays upwind from (iy, ix) to find the highest barrier before ocean."""
    ny, nx = dem_m.shape
    city_z = float(dem_m[iy, ix])
    crest_h = np.full(16, city_z, dtype=np.float64)
    crest_d = np.zeros(16, dtype=np.float64)
    max_steps = int(round(max_search_km / grid_spacing_km))

    for s in range(16):
        az_rad = np.deg2rad(s * 22.5)
        # Upwind unit step on standard grid (+x East = sin, +y North = cos)
        dx_u = float(np.sin(az_rad))
        dy_u = float(np.cos(az_rad))
        best_z = city_z
        best_dist = 0.0
        for step in range(1, max_steps + 1):
            sx = int(round(ix + step * dx_u))
            sy = int(round(iy + step * dy_u))
            if sx < 0 or sx >= nx or sy < 0 or sy >= ny:
                break
            if not land_mask[sy, sx]:
                break  # Reached upwind coast
            z_here = float(dem_m[sy, sx])
            if z_here > best_z:
                best_z = z_here
                best_dist = step * grid_spacing_km
        crest_h[s] = best_z
        crest_d[s] = best_dist

    return UpwindBarrierProfile(
        crest_height_m=crest_h,
        crest_distance_km=crest_d,
        city_elevation_m=city_z,
    )


def _interpolate_barrier(
    profile: UpwindBarrierProfile,
    wind_dir_deg: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Circularly interpolate upwind barrier height (m) for arbitrary wind-FROM arrays."""
    wdir = np.mod(wind_dir_deg, 360.0)
    pos = wdir / 22.5
    s0 = np.floor(pos).astype(np.int32) % 16
    s1 = (s0 + 1) % 16
    w = pos - np.floor(pos)
    return (1.0 - w) * profile.crest_height_m[s0] + w * profile.crest_height_m[s1]


def compute_foehn_parcel(
    t_up_sfc_k: NDArray[np.float64],
    rh_up_sfc: NDArray[np.float64],
    p_up_sfc_pa: NDArray[np.float64],
    t_city_base_k: NDArray[np.float64],
    p_city_pa: NDArray[np.float64],
    wind_speed_ms: NDArray[np.float64],
    wind_dir_deg: NDArray[np.float64],
    froude: NDArray[np.float64],
    barrier_profile: UpwindBarrierProfile,
    p_oro_city_mmh: NDArray[np.float64] | None = None,
    ambient_precip_mmh: NDArray[np.float64] | None = None,
    params: FoehnParams | None = None,
) -> FoehnOutput:
    """Compute thermodynamic + isentropic foehn warming and drying at a leeward city.

    Supports both 1-D `(nt,)` and 2-D `(nt, n_members)` arrays seamlessly.
    """
    cfg = params or FoehnParams()
    t0 = np.asarray(t_up_sfc_k, dtype=np.float64)
    rh0 = np.clip(np.asarray(rh_up_sfc, dtype=np.float64), 0.05, 1.0)
    p0 = np.maximum(50000.0, np.asarray(p_up_sfc_pa, dtype=np.float64))
    t_base = np.asarray(t_city_base_k, dtype=np.float64)
    p_city = np.maximum(50000.0, np.asarray(p_city_pa, dtype=np.float64))
    u_flow = np.maximum(0.0, np.asarray(wind_speed_ms, dtype=np.float64))
    fr = np.maximum(0.0, np.asarray(froude, dtype=np.float64))

    z_city = barrier_profile.city_elevation_m
    h_crest = _interpolate_barrier(barrier_profile, wind_dir_deg)
    barrier_drop = np.maximum(0.0, h_crest - z_city)

    # Upstream vapor & LCL height (Espy formula: z_LCL = 125 * (T0 - Td0))
    e0 = rh0 * saturation_vapor_pressure(t0)
    q0 = mixing_ratio_from_vapor_pressure(e0, p0)
    td0 = dewpoint_from_vapor_pressure(e0, temp_k=t0)
    z_lcl = np.maximum(0.0, 125.0 * (t0 - td0))

    # Effective parcel ascent from sea level (z=2 m) to crest height h_crest
    dz_dry_up = np.minimum(np.maximum(0.0, h_crest - 2.0), z_lcl)
    t_lcl = t0 - GAMMA_D * dz_dry_up
    dz_moist_up = np.maximum(0.0, h_crest - 2.0 - dz_dry_up)

    # Mid-layer pressure & moist adiabatic lapse rate for saturated ascent
    t_mid_guess = t_lcl - 0.0055 * 0.5 * dz_moist_up
    z_mid = 2.0 + dz_dry_up + 0.5 * dz_moist_up
    p_mid = p0 * np.exp(-G * z_mid / (R_D * np.maximum(t_mid_guess, 180.0)))
    gamma_m = moist_adiabatic_lapse_rate(t_mid_guess, p_mid)

    t_crest = t_lcl - gamma_m * dz_moist_up
    p_crest = p0 * np.exp(-G * np.maximum(0.0, h_crest - 2.0) / (R_D * np.maximum(0.5 * (t0 + t_crest), 180.0)))

    # Water condensed during saturated ascent to the crest
    qs_crest = saturation_mixing_ratio(t_crest, p_crest)
    dq_cond = np.where(dz_moist_up > 0.0, np.maximum(0.0, q0 - qs_crest), 0.0)

    # Rainout fraction tied to Module B (orographic lee depletion) & synoptic moisture:
    # Negative p_oro_city_mmh indicates strong windward condensation + leeward subsidence.
    base_rainout = 0.45 + 0.35 * np.tanh(dz_moist_up / 900.0)
    if p_oro_city_mmh is not None:
        p_oro = np.asarray(p_oro_city_mmh, dtype=np.float64)
        # Stronger lee shadow (more negative p_oro) -> higher windward precipitation removal
        lee_sig = np.clip(-p_oro / 0.8, 0.0, 1.0)
        base_rainout = np.clip(0.35 + 0.50 * lee_sig + 0.15 * np.tanh(dz_moist_up / 1000.0), 0.25, 0.90)
    if ambient_precip_mmh is not None:
        amb = np.maximum(0.0, np.asarray(ambient_precip_mmh, dtype=np.float64))
        base_rainout = np.clip(base_rainout + 0.15 * np.tanh(amb / 0.5), 0.25, 0.92)

    q_removed = dq_cond * base_rainout
    q_re_evap = dq_cond * (1.0 - base_rainout)

    # Dry-adiabatic descent from crest down to city elevation minus re-evaporation cooling
    t_parcel_lee = t_crest + GAMMA_D * barrier_drop - (L_V / C_P) * q_re_evap
    # Only count genuine warming above the city's elevation-adjusted/SEB baseline
    raw_warming = np.maximum(0.0, t_parcel_lee - t_base)

    # Flow gate: requires cross-barrier flow, significant barrier drop (> 150 m), and
    # enough momentum to descend into the lee basin (suppressed when deeply blocked Fr << 0.4)
    wind_gate = np.clip((u_flow - cfg.min_cross_barrier_wind_ms) / 9.0, 0.0, 1.0)
    barrier_gate = np.clip((barrier_drop - 150.0) / 550.0, 0.0, 1.0)
    froude_gate = np.clip((fr - 0.20) / 0.65, 0.0, 1.0)
    flow_weight = wind_gate * barrier_gate * froude_gate

    eff = np.clip(cfg.foehn_mixing_efficiency, 0.0, 1.0) * flow_weight
    delta_t = eff * raw_warming
    delta_q = -eff * q_removed

    t_out = t_base + delta_t
    q_out = np.maximum(1e-5, q0 + delta_q)
    # Cap mixing ratio at saturation of t_out
    q_out = np.minimum(q_out, saturation_mixing_ratio(t_out, p_city))
    e_out = vapor_pressure_from_mixing_ratio(q_out, p_city)
    td_out = dewpoint_from_vapor_pressure(e_out, temp_k=t_out)

    # Dimensionless foehn index in [0, 1] combining warming & drying strength
    foehn_index = np.clip(0.75 * np.tanh(delta_t / 4.5) + 0.25 * flow_weight * np.tanh((q_removed * 1000.0) / 2.5), 0.0, 1.0)
    foehn_index = np.where(barrier_drop > 150.0, foehn_index, 0.0)

    return FoehnOutput(
        foehn_index=foehn_index,
        delta_temp_k=delta_t,
        delta_q_kgkg=delta_q,
        temp_k=t_out,
        dew_point_k=td_out,
        mixing_ratio_kgkg=q_out,
        upwind_crest_m=h_crest,
    )
