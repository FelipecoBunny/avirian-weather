"""Module A — Upstream synoptic state from the 400 km upwind probe.

Plain-language summary:
Before marine air hits Avirian's mountains, we characterize the undisturbed air
mass using the upwind probe's vertical sounding (1000-500 hPa):
  - Layer-mean wind (1000-700 hPa) sets the steering flow across the barrier.
  - Brunt-Vaisala frequency N_m measures vertical stiffness (dry N when air is
    unsaturated; the Durran & Klemp 1982 saturated form when moist, because
    condensing vapor releases latent heat and softens static stability).
  - Moisture scale height H_w tells how rapidly water vapor falls off aloft.
  - Freezing level marks where rain transitions to snow in the free atmosphere.
  - Froude number Fr = U / (N_m * h_ref) measures whether wind has enough
    kinetic energy to climb the coastal range (Fr >= 1) or gets partially
    blocked and deflected around it (Fr < 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from avw.physics.constants import (
    C_P,
    EPSILON,
    G,
    GAMMA_D,
    L_V,
    R_D,
    R_V,
    T_FREEZE,
    moist_adiabatic_lapse_rate,
    potential_temperature,
    saturation_mixing_ratio,
    uv_to_wind_speed_dir,
    vapor_density,
)

# Bounds keeping linear mountain-wave diagnostics numerically well-behaved
NM_MIN: float = 0.0025   # s^-1 (weakly stable/near-neutral floor)
NM_MAX: float = 0.030    # s^-1 (strong inversion cap)
HW_MIN_M: float = 800.0
HW_MAX_M: float = 5000.0


@dataclass(frozen=True)
class UpstreamState:
    """Hourly upstream atmospheric parameters along the simulation timeline."""

    time_unix: NDArray[np.int64]         # (nt,)
    u_mean: NDArray[np.float64]          # (nt,) 1000-700 hPa mean eastward wind (m/s)
    v_mean: NDArray[np.float64]          # (nt,) 1000-700 hPa mean northward wind (m/s)
    wind_speed: NDArray[np.float64]      # (nt,) layer-mean wind speed U (m/s)
    wind_dir_deg: NDArray[np.float64]    # (nt,) layer-mean wind-FROM direction (deg)
    n_dry: NDArray[np.float64]           # (nt,) dry Brunt-Vaisala frequency (s^-1)
    n_moist: NDArray[np.float64]         # (nt,) effective N_m (s^-1, clamped >= NM_MIN)
    n_moist_sq_raw: NDArray[np.float64]  # (nt,) unclamped N_m^2 (s^-2) for diagnostics
    layer_rh: NDArray[np.float64]        # (nt,) 1000-700 hPa mean RH [0, 1]
    lapse_rate_km: NDArray[np.float64]   # (nt,) environmental -dT/dz in 1000-700 hPa (K/m)
    gamma_m: NDArray[np.float64]         # (nt,) layer-mean moist adiabatic lapse rate (K/m)
    moisture_scale_h_m: NDArray[np.float64]  # (nt,) vapor scale height H_w (m)
    rho_v0: NDArray[np.float64]          # (nt,) near-surface vapor density (kg m^-3)
    vapor_flux_kg_ms: NDArray[np.float64]    # (nt,) column vapor flux ~ rho_v0 * H_w * U (kg m^-1 s^-1)
    freezing_level_m: NDArray[np.float64]    # (nt,) 0 C altitude (m)
    froude: NDArray[np.float64]          # (nt,) Fr = U / (N_m * h_ref)
    h_ref_m: float                       # reference barrier height (m)


def compute_dry_brunt_vaisala_sq(
    temp_bot_k: NDArray[np.float64],
    temp_top_k: NDArray[np.float64],
    p_bot_pa: NDArray[np.float64],
    p_top_pa: NDArray[np.float64],
    dz_m: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Dry Brunt-Vaisala frequency squared: N_d^2 = (g / theta_bar) * (dtheta / dz)."""
    th_bot = potential_temperature(temp_bot_k, p_bot_pa)
    th_top = potential_temperature(temp_top_k, p_top_pa)
    th_mid = 0.5 * (th_bot + th_top)
    dz_safe = np.maximum(dz_m, 10.0)
    return (G / th_mid) * ((th_top - th_bot) / dz_safe)


def compute_saturated_brunt_vaisala_sq(
    temp_bot_k: NDArray[np.float64],
    temp_top_k: NDArray[np.float64],
    p_bot_pa: NDArray[np.float64],
    p_top_pa: NDArray[np.float64],
    dz_m: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Durran & Klemp (1982, Eq. 36) saturated Brunt-Vaisala frequency squared.

    Formula:
        N_m^2 = (g / T) * (dT/dz + Gamma_m) * (1 + L_v * q_s / (R_d * T))
                - (g / (1 + q_s)) * (dq_s / dz)

    Assumes environmental air is saturated with negligible suspended liquid water
    (q_w = q_s). Latent heating reduces N_m^2 relative to dry N_d^2.
    """
    dz_safe = np.maximum(dz_m, 10.0)
    t_mid = 0.5 * (temp_bot_k + temp_top_k)
    p_mid = 0.5 * (p_bot_pa + p_top_pa)
    dt_dz = (temp_top_k - temp_bot_k) / dz_safe

    qs_bot = saturation_mixing_ratio(temp_bot_k, p_bot_pa)
    qs_top = saturation_mixing_ratio(temp_top_k, p_top_pa)
    qs_mid = saturation_mixing_ratio(t_mid, p_mid)
    dqs_dz = (qs_top - qs_bot) / dz_safe

    gamma_m = moist_adiabatic_lapse_rate(t_mid, p_mid)
    term_buoy = (G / t_mid) * (dt_dz + gamma_m) * (1.0 + (L_V * qs_mid) / (R_D * t_mid))
    term_water = (G / (1.0 + qs_mid)) * dqs_dz
    return term_buoy - term_water


def compute_moist_brunt_vaisala(
    temp_bot_k: NDArray[np.float64],
    temp_top_k: NDArray[np.float64],
    p_bot_pa: NDArray[np.float64],
    p_top_pa: NDArray[np.float64],
    dz_m: NDArray[np.float64],
    layer_rh: NDArray[np.float64],
    sat_rh_lo: float = 0.85,
    sat_rh_hi: float = 0.92,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (N_d^2, N_m^2) using dry N when unsaturated and Durran-Klemp when saturated.

    Uses dry N_d^2 for RH <= sat_rh_lo, full Durran-Klemp N_m^2 for RH >= sat_rh_hi,
    and a smooth linear transition across [sat_rh_lo, sat_rh_hi] to prevent hourly jumps.
    """
    nd2 = compute_dry_brunt_vaisala_sq(temp_bot_k, temp_top_k, p_bot_pa, p_top_pa, dz_m)
    ns2 = compute_saturated_brunt_vaisala_sq(temp_bot_k, temp_top_k, p_bot_pa, p_top_pa, dz_m)
    w_sat = np.clip((layer_rh - sat_rh_lo) / max(sat_rh_hi - sat_rh_lo, 1e-6), 0.0, 1.0)
    nm2 = (1.0 - w_sat) * nd2 + w_sat * ns2
    return nd2, nm2


def estimate_moisture_scale_height(
    z_m: NDArray[np.float64],
    temp_k: NDArray[np.float64],
    rh: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fit exponential moisture scale height H_w (m) from a (nt, nlev) sounding.

    Fits ln(rho_v(z)) = a - z / H_w across pressure levels with valid vapor density.
    """
    rho_v = vapor_density(temp_k, rh)
    nt, _ = z_m.shape
    hw = np.full(nt, 2500.0, dtype=np.float64)

    for t in range(nt):
        valid = np.isfinite(z_m[t]) & np.isfinite(rho_v[t]) & (rho_v[t] > 1e-6)
        if int(valid.sum()) >= 2:
            zv = z_m[t, valid]
            ln_rv = np.log(rho_v[t, valid])
            z_mean = float(zv.mean())
            y_mean = float(ln_rv.mean())
            denom = float(np.sum((zv - z_mean) ** 2))
            if denom > 1e4:
                slope = float(np.sum((zv - z_mean) * (ln_rv - y_mean)) / denom)
                if slope < -1e-5:
                    hw[t] = -1.0 / slope

    return np.clip(hw, HW_MIN_M, HW_MAX_M)


def estimate_freezing_level_from_profile(
    z_m: NDArray[np.float64],
    temp_k: NDArray[np.float64],
    temp_2m_k: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Find the lowest 0 C altitude (m) by linear interpolation through the profile."""
    nt, nlev = z_m.shape
    out = np.zeros(nt, dtype=np.float64)

    for t in range(nt):
        t_sfc = float(temp_2m_k[t]) if np.isfinite(temp_2m_k[t]) else float(temp_k[t, 0])
        if t_sfc <= T_FREEZE:
            out[t] = 0.0
            continue
        found = False
        prev_z = 2.0
        prev_t = t_sfc
        for l_idx in range(nlev):
            zt = float(z_m[t, l_idx])
            tt = float(temp_k[t, l_idx])
            if not (np.isfinite(zt) and np.isfinite(tt)) or zt <= prev_z:
                continue
            if tt <= T_FREEZE:
                frac = (prev_t - T_FREEZE) / max(prev_t - tt, 1e-6)
                out[t] = prev_z + frac * (zt - prev_z)
                found = True
                break
            prev_z, prev_t = zt, tt
        if not found:
            # Extrapolate above top level at standard 6.5 K/km
            out[t] = prev_z + max(0.0, prev_t - T_FREEZE) / 0.0065

    return np.maximum(0.0, out)


def compute_upstream_state(
    upwind_probe_ds: xr.Dataset,
    h_ref_m: float = 1250.0,
) -> UpstreamState:
    """Compute hourly Module A upstream state from `upwind_probe_ds`."""
    time_unix = upwind_probe_ds["time_unix"].to_numpy().astype(np.int64)
    levels_hpa = upwind_probe_ds["level_hpa"].to_numpy().astype(np.float64)

    # Sort levels from highest pressure (surface/1000 hPa) to lowest (500 hPa)
    order = np.argsort(levels_hpa)[::-1]
    p_hpa = levels_hpa[order]
    p_pa = p_hpa * 100.0

    pl_t = upwind_probe_ds["pl_temp"].to_numpy().astype(np.float64)[:, order]
    pl_rh = upwind_probe_ds["pl_rh"].to_numpy().astype(np.float64)[:, order]
    pl_u = upwind_probe_ds["pl_u"].to_numpy().astype(np.float64)[:, order]
    pl_v = upwind_probe_ds["pl_v"].to_numpy().astype(np.float64)[:, order]
    pl_z = upwind_probe_ds["pl_geopotential_m"].to_numpy().astype(np.float64)[:, order]

    t2m = upwind_probe_ds["temp_2m"].to_numpy().astype(np.float64)
    rh2m = upwind_probe_ds["rh_2m"].to_numpy().astype(np.float64)

    # Select 1000-700 hPa layer for steering wind and static stability
    lower_idx = np.flatnonzero(p_hpa >= 700.0)
    if lower_idx.size < 2:
        raise ValueError("Upwind probe dataset must contain at least two levels in 1000-700 hPa.")

    p_low = p_pa[lower_idx]
    # Trapezoidal pressure weights across 1000 -> 700 hPa (strictly positive)
    dp = np.abs(np.diff(p_low))
    w_trap = np.zeros(lower_idx.size, dtype=np.float64)
    w_trap[:-1] += 0.5 * dp
    w_trap[1:] += 0.5 * dp
    w_trap /= np.sum(w_trap)

    u_low = pl_u[:, lower_idx]
    v_low = pl_v[:, lower_idx]
    rh_low = pl_rh[:, lower_idx]
    t_low = pl_t[:, lower_idx]
    z_low = pl_z[:, lower_idx]

    u_mean = np.sum(u_low * w_trap[None, :], axis=1)
    v_mean = np.sum(v_low * w_trap[None, :], axis=1)
    wind_speed, wind_dir_deg = uv_to_wind_speed_dir(u_mean, v_mean)
    layer_rh = np.clip(np.sum(rh_low * w_trap[None, :], axis=1), 0.0, 1.0)

    # Compute N_d^2 and Durran-Klemp N_m^2 across each sub-layer in 1000-700 hPa,
    # then average weighted by pressure thickness dp.
    nt = time_unix.size
    nd2_acc = np.zeros(nt, dtype=np.float64)
    nm2_acc = np.zeros(nt, dtype=np.float64)
    gamma_env_acc = np.zeros(nt, dtype=np.float64)
    gamma_m_acc = np.zeros(nt, dtype=np.float64)
    w_sum = np.zeros(nt, dtype=np.float64)

    for k in range(lower_idx.size - 1):
        t_b, t_t = t_low[:, k], t_low[:, k + 1]
        z_b, z_t = z_low[:, k], z_low[:, k + 1]
        rh_sub = 0.5 * (rh_low[:, k] + rh_low[:, k + 1])
        dz = z_t - z_b
        p_b = np.full(nt, p_low[k], dtype=np.float64)
        p_t = np.full(nt, p_low[k + 1], dtype=np.float64)

        valid = np.isfinite(t_b) & np.isfinite(t_t) & np.isfinite(dz) & (dz > 50.0)
        sub_nd2, sub_nm2 = compute_moist_brunt_vaisala(t_b, t_t, p_b, p_t, np.where(valid, dz, 500.0), rh_sub)
        sub_gamma_env = -(t_t - t_b) / np.where(valid, dz, 500.0)
        sub_gamma_m = moist_adiabatic_lapse_rate(0.5 * (t_b + t_t), 0.5 * (p_b + p_t))

        wk = np.where(valid, dp[k], 0.0)
        nd2_acc += wk * sub_nd2
        nm2_acc += wk * sub_nm2
        gamma_env_acc += wk * sub_gamma_env
        gamma_m_acc += wk * sub_gamma_m
        w_sum += wk

    w_safe = np.maximum(w_sum, 1.0)
    nd2 = nd2_acc / w_safe
    nm2_raw = nm2_acc / w_safe
    lapse_rate_km = np.clip(gamma_env_acc / w_safe, 0.002, GAMMA_D)
    gamma_m = gamma_m_acc / w_safe

    n_dry = np.sqrt(np.clip(nd2, NM_MIN**2, NM_MAX**2))
    n_moist = np.sqrt(np.clip(nm2_raw, NM_MIN**2, NM_MAX**2))

    # Moisture scale height & near-surface vapor flux
    hw_m = estimate_moisture_scale_height(pl_z, pl_t, pl_rh)
    rho_v0 = vapor_density(t2m, rh2m)
    vapor_flux = rho_v0 * hw_m * wind_speed

    # Freezing level: prefer driver's explicit field, fall back to profile crossing
    profile_fl = estimate_freezing_level_from_profile(pl_z, pl_t, t2m)
    if "freezing_level_m" in upwind_probe_ds:
        drv_fl = upwind_probe_ds["freezing_level_m"].to_numpy().astype(np.float64)
        freezing_level_m = np.where(np.isfinite(drv_fl) & (drv_fl >= 0.0), drv_fl, profile_fl)
    else:
        freezing_level_m = profile_fl

    # Froude number Fr = U / (N_m * h_ref)
    froude = wind_speed / (n_moist * max(h_ref_m, 1.0))

    return UpstreamState(
        time_unix=time_unix,
        u_mean=u_mean,
        v_mean=v_mean,
        wind_speed=wind_speed,
        wind_dir_deg=wind_dir_deg,
        n_dry=n_dry,
        n_moist=n_moist,
        n_moist_sq_raw=nm2_raw,
        layer_rh=layer_rh,
        lapse_rate_km=lapse_rate_km,
        gamma_m=gamma_m,
        moisture_scale_h_m=hw_m,
        rho_v0=rho_v0,
        vapor_flux_kg_ms=vapor_flux,
        freezing_level_m=freezing_level_m,
        froude=froude,
        h_ref_m=h_ref_m,
    )


def reconstruct_upstream_from_surface(
    time_unix: NDArray[np.int64],
    temp_2m_k: NDArray[np.float64],
    rh_2m: NDArray[np.float64],
    pressure_msl_pa: NDArray[np.float64],
    u10_ms: NDArray[np.float64],
    v10_ms: NDArray[np.float64],
    freezing_level_m: NDArray[np.float64] | None = None,
    h_ref_m: float = 1250.0,
    lapse_rate_km: float = 0.0062,
) -> UpstreamState:
    """Estimate UpstreamState from surface-only fields (for ERA5 reanalysis or ensemble members).

    Uses marine boundary-layer scaling (850 hPa wind ~ 1.25x ocean 10 m wind with
    slight Ekman turning) and Southern Ocean maritime lapse rate (6.2 K/km).
    """
    t2 = np.asarray(temp_2m_k, dtype=np.float64)
    rh = np.clip(np.asarray(rh_2m, dtype=np.float64), 0.0, 1.0)
    p0 = np.asarray(pressure_msl_pa, dtype=np.float64)

    # Approximate 1000-700 hPa steering wind from open-ocean 10 m wind
    u_mean = np.asarray(u10_ms, dtype=np.float64) * 1.22
    v_mean = np.asarray(v10_ms, dtype=np.float64) * 1.22
    wind_speed, wind_dir_deg = uv_to_wind_speed_dir(u_mean, v_mean)

    # Construct a representative 1500 m marine layer for N_d and Durran-Klemp N_m
    dz = np.full_like(t2, 1500.0)
    t_top = t2 - lapse_rate_km * dz
    p_top = p0 * np.exp(-G * dz / (R_D * 0.5 * (t2 + t_top)))
    nd2, nm2_raw = compute_moist_brunt_vaisala(t2, t_top, p0, p_top, dz, rh)

    n_dry = np.sqrt(np.clip(nd2, NM_MIN**2, NM_MAX**2))
    n_moist = np.sqrt(np.clip(nm2_raw, NM_MIN**2, NM_MAX**2))
    gamma_m = moist_adiabatic_lapse_rate(0.5 * (t2 + t_top), 0.5 * (p0 + p_top))

    # Theoretical Clausius-Clapeyron moisture scale height H_w = R_v * T^2 / (L_v * gamma)
    hw_m = np.clip((R_V * (t2**2)) / (L_V * lapse_rate_km), HW_MIN_M, HW_MAX_M)
    rho_v0 = vapor_density(t2, rh)
    vapor_flux = rho_v0 * hw_m * wind_speed

    if freezing_level_m is not None:
        fl = np.where(
            np.isfinite(freezing_level_m) & (freezing_level_m >= 0.0),
            freezing_level_m,
            np.maximum(0.0, (t2 - T_FREEZE) / lapse_rate_km),
        )
    else:
        fl = np.maximum(0.0, (t2 - T_FREEZE) / lapse_rate_km)

    froude = wind_speed / (n_moist * max(h_ref_m, 1.0))

    return UpstreamState(
        time_unix=time_unix.astype(np.int64),
        u_mean=u_mean,
        v_mean=v_mean,
        wind_speed=wind_speed,
        wind_dir_deg=wind_dir_deg,
        n_dry=n_dry,
        n_moist=n_moist,
        n_moist_sq_raw=nm2_raw,
        layer_rh=rh,
        lapse_rate_km=np.full_like(t2, lapse_rate_km),
        gamma_m=gamma_m,
        moisture_scale_h_m=hw_m,
        rho_v0=rho_v0,
        vapor_flux_kg_ms=vapor_flux,
        freezing_level_m=fl,
        froude=froude,
        h_ref_m=h_ref_m,
    )
