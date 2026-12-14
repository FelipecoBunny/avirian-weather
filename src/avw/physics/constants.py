"""Shared SI atmospheric constants and pure thermodynamic helper functions.

All functions accept scalars or NumPy arrays and operate strictly in SI units:
  - Temperature: K
  - Pressure: Pa
  - Vapor density: kg m^-3
  - Mixing ratio / specific humidity: kg kg^-1
  - Lapse rates: K m^-1
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Fundamental dry/moist air constants (SI)
G: float = 9.80665              # Standard gravity (m s^-2)
R_D: float = 287.058            # Specific gas constant for dry air (J kg^-1 K^-1)
R_V: float = 461.50             # Specific gas constant for water vapor (J kg^-1 K^-1)
EPSILON: float = R_D / R_V      # Ratio of molecular weights (~0.6220)
C_P: float = 1004.67            # Specific heat of dry air at constant pressure (J kg^-1 K^-1)
L_V: float = 2.501e6            # Latent heat of vaporization at 0 C (J kg^-1)
L_F: float = 3.337e5            # Latent heat of fusion (J kg^-1)
P0: float = 100000.0            # Reference pressure for potential temperature (Pa)
GAMMA_D: float = G / C_P        # Dry adiabatic lapse rate (~0.009761 K m^-1)
KAPPA_VK: float = 0.40          # von Karman constant (dimensionless)
Z0_SEA: float = 0.0002          # Open-ocean aerodynamic roughness length (m)
T_FREEZE: float = 273.15        # 0 C in Kelvin


def saturation_vapor_pressure(temp_k: ArrayLike) -> NDArray[np.float64]:
    """Bolton (1980) saturation vapor pressure over liquid water in Pa.

    Accurate to < 0.1% across -30 C to +35 C.
    """
    t_c = np.asarray(temp_k, dtype=np.float64) - T_FREEZE
    return 611.2 * np.exp((17.67 * t_c) / np.maximum(t_c + 243.5, 1.0))


def saturation_mixing_ratio(temp_k: ArrayLike, pressure_pa: ArrayLike) -> NDArray[np.float64]:
    """Saturation water-vapor mixing ratio q_s (kg kg^-1)."""
    e_s = saturation_vapor_pressure(temp_k)
    p = np.asarray(pressure_pa, dtype=np.float64)
    denom = np.maximum(p - e_s, 100.0)
    return EPSILON * e_s / denom


def vapor_density(temp_k: ArrayLike, rh: ArrayLike) -> NDArray[np.float64]:
    """Water-vapor density rho_v (kg m^-3) from temperature (K) and RH [0, 1]."""
    t = np.asarray(temp_k, dtype=np.float64)
    e = np.clip(np.asarray(rh, dtype=np.float64), 0.0, 1.0) * saturation_vapor_pressure(t)
    return e / (R_V * np.maximum(t, 150.0))


def potential_temperature(temp_k: ArrayLike, pressure_pa: ArrayLike) -> NDArray[np.float64]:
    """Dry potential temperature theta (K)."""
    t = np.asarray(temp_k, dtype=np.float64)
    p = np.maximum(np.asarray(pressure_pa, dtype=np.float64), 100.0)
    return t * (P0 / p) ** (R_D / C_P)


def moist_adiabatic_lapse_rate(temp_k: ArrayLike, pressure_pa: ArrayLike) -> NDArray[np.float64]:
    """Pseudoadiabatic moist lapse rate Gamma_m (K m^-1, positive value)."""
    t = np.maximum(np.asarray(temp_k, dtype=np.float64), 180.0)
    q_s = saturation_mixing_ratio(t, pressure_pa)
    num = 1.0 + (L_V * q_s) / (R_D * t)
    den = 1.0 + (EPSILON * (L_V**2) * q_s) / (C_P * R_D * (t**2))
    return GAMMA_D * (num / den)


def uv_to_wind_speed_dir(u: ArrayLike, v: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert eastward u, northward v (m/s) to speed (m/s) and wind-FROM deg [0, 360)."""
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    speed = np.hypot(u_arr, v_arr)
    direction = np.mod(np.rad2deg(np.arctan2(-u_arr, -v_arr)), 360.0)
    return speed, direction


def wind_speed_dir_to_uv(speed_ms: ArrayLike, dir_from_deg: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert speed (m/s) and wind-FROM deg to eastward u, northward v (m/s)."""
    spd = np.asarray(speed_ms, dtype=np.float64)
    rad = np.deg2rad(np.asarray(dir_from_deg, dtype=np.float64))
    return -spd * np.sin(rad), -spd * np.cos(rad)

SIGMA_SB: float = 5.670374419e-8  # Stefan-Boltzmann constant (W m^-2 K^-4)


def vapor_pressure_from_mixing_ratio(q: ArrayLike, pressure_pa: ArrayLike) -> NDArray[np.float64]:
    """Actual water-vapor partial pressure e (Pa) from mixing ratio q (kg kg^-1)."""
    q_arr = np.maximum(0.0, np.asarray(q, dtype=np.float64))
    p_arr = np.maximum(100.0, np.asarray(pressure_pa, dtype=np.float64))
    return (q_arr * p_arr) / (EPSILON + q_arr)


def mixing_ratio_from_vapor_pressure(e_pa: ArrayLike, pressure_pa: ArrayLike) -> NDArray[np.float64]:
    """Water-vapor mixing ratio q (kg kg^-1) from vapor pressure e (Pa)."""
    e_arr = np.maximum(0.0, np.asarray(e_pa, dtype=np.float64))
    p_arr = np.maximum(np.asarray(pressure_pa, dtype=np.float64), e_arr + 100.0)
    return EPSILON * e_arr / (p_arr - e_arr)


def dewpoint_from_vapor_pressure(e_pa: ArrayLike, temp_k: ArrayLike | None = None) -> NDArray[np.float64]:
    """Invert Bolton (1980) saturation vapor pressure to dew point (K).

    If `temp_k` is provided, guarantees the physical invariant dew_point <= temp_k.
    """
    e_safe = np.maximum(np.asarray(e_pa, dtype=np.float64), 0.1)
    ln_ratio = np.log(e_safe / 611.2)
    td_c = (243.5 * ln_ratio) / np.maximum(17.67 - ln_ratio, 0.5)
    td_k = td_c + T_FREEZE
    if temp_k is not None:
        td_k = np.minimum(td_k, np.asarray(temp_k, dtype=np.float64))
    return td_k


def dewpoint_from_temp_rh(temp_k: ArrayLike, rh: ArrayLike) -> NDArray[np.float64]:
    """Dew point (K) from temperature (K) and RH [0, 1], always <= temp_k."""
    t = np.asarray(temp_k, dtype=np.float64)
    rh_c = np.clip(np.asarray(rh, dtype=np.float64), 1e-4, 1.0)
    e_pa = rh_c * saturation_vapor_pressure(t)
    return dewpoint_from_vapor_pressure(e_pa, temp_k=t)


def wet_bulb_temperature(
    temp_k: ArrayLike,
    rh: ArrayLike,
    pressure_pa: ArrayLike = 101325.0,
) -> NDArray[np.float64]:
    """Exact psychrometric wet-bulb temperature (K) via Newton iteration from Stull (2011).

    Solves e_s(T_w) - gamma_p * (T - T_w) = e_a where gamma_p = c_p * p / (epsilon * L_v).
    Guaranteed to satisfy T_d <= T_w <= T across all valid atmospheric states.
    """
    t = np.asarray(temp_k, dtype=np.float64)
    t_c = t - T_FREEZE
    rh_c = np.clip(np.asarray(rh, dtype=np.float64), 1e-4, 1.0)
    rh_pct = rh_c * 100.0
    p = np.maximum(np.asarray(pressure_pa, dtype=np.float64), 30000.0)

    e_a = rh_c * saturation_vapor_pressure(t)
    gamma_p = (C_P * p) / (EPSILON * L_V)

    # Stull (2011) closed-form initial guess (already within ~0.3 C in normal range)
    tw_c = (
        t_c * np.arctan(0.151977 * np.sqrt(rh_pct + 8.313659))
        + np.arctan(t_c + rh_pct)
        - np.arctan(rh_pct - 1.676331)
        + 0.00391838 * (rh_pct**1.5) * np.arctan(0.023101 * rh_pct)
        - 4.686035
    )
    tw_k = np.clip(tw_c + T_FREEZE, t - 35.0, t)

    # 5 Newton-Raphson iterations converge to < 1e-4 K
    for _ in range(5):
        es_w = saturation_vapor_pressure(tw_k)
        tc_w = tw_k - T_FREEZE
        # d(e_s)/dT from Bolton (1980)
        des_dt = es_w * (17.67 * 243.5) / np.maximum((tc_w + 243.5) ** 2, 1.0)
        f_val = es_w - gamma_p * (t - tw_k) - e_a
        df_dt = des_dt + gamma_p
        step = np.clip(f_val / np.maximum(df_dt, 1e-6), -5.0, 5.0)
        tw_k = tw_k - step

    td_k = dewpoint_from_vapor_pressure(e_a, temp_k=t)
    return np.clip(tw_k, td_k, t)


def solar_zenith_cos(
    time_unix: ArrayLike,
    lat_deg: ArrayLike,
    lon_deg: ArrayLike,
) -> NDArray[np.float64]:
    """Cosine of solar zenith angle using Spencer (1971) / NOAA solar geometry.

    Positive during daylight (sun above horizon), <= 0 at night.
    """
    ts = np.asarray(time_unix, dtype=np.float64)
    lat = np.deg2rad(np.asarray(lat_deg, dtype=np.float64))
    lon = np.asarray(lon_deg, dtype=np.float64)

    # Fractional UTC day of year relative to J2000-aligned epoch (Jan 1 1970 = Thursday)
    days_since_epoch = ts / 86400.0
    # Convert to Julian Date (1970-01-01 00:00 UTC = JD 2440587.5)
    jd = days_since_epoch + 2440587.5
    n_j2000 = jd - 2451545.0

    # Mean longitude & anomaly (deg) -> ecliptic longitude -> declination (NOAA low-error form)
    g_rad = np.deg2rad(np.mod(357.529 + 0.98560028 * n_j2000, 360.0))
    q_deg = np.mod(280.459 + 0.98564736 * n_j2000, 360.0)
    lam_rad = np.deg2rad(q_deg + 1.915 * np.sin(g_rad) + 0.020 * np.sin(2.0 * g_rad))
    eps_rad = np.deg2rad(23.439 - 0.00000036 * n_j2000)

    sin_dec = np.sin(eps_rad) * np.sin(lam_rad)
    cos_dec = np.sqrt(np.maximum(0.0, 1.0 - sin_dec * sin_dec))

    # Right ascension & equation of time (minutes)
    ra_deg = np.mod(np.rad2deg(np.arctan2(np.cos(eps_rad) * np.sin(lam_rad), np.cos(lam_rad))), 360.0)
    eot_deg = np.mod(q_deg - ra_deg + 180.0, 360.0) - 180.0  # degrees (4 min per deg)

    utc_hours = np.mod(ts / 3600.0, 24.0)
    # Solar hour angle: 0 deg at local solar noon, positive in afternoon
    hour_angle_rad = np.deg2rad((utc_hours - 12.0) * 15.0 + lon + eot_deg)

    cos_z = np.sin(lat) * sin_dec + np.cos(lat) * cos_dec * np.cos(hour_angle_rad)
    return np.clip(cos_z, -1.0, 1.0)
