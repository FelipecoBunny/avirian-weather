"""Module I — Station pressure (hypsometric), 3 h tendency, and apparent temperature.

Plain-language summary:
  - Station pressure converts sea-level pressure (MSLP) to local elevation using
    the hypsometric equation with column mean virtual temperature (accounting
    for both temperature and humidity density effects).
  - 3 h pressure tendency is P_msl(t) - P_msl(t - 3 h), showing whether a storm
    front is approaching (falling) or high pressure is building (rising).
  - Apparent temperature ("feels like") uses:
      * Canadian / JAG-TI wind chill when T <= 10 °C and wind > 4.8 km/h
      * Steadman / Australian BoM apparent temperature when warm
      * Smooth C^1 cubic Hermite transitions across the wind and temperature
        boundaries so values never jump discontinuously as weather changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from avw.physics.constants import (
    G,
    R_D,
    T_FREEZE,
    mixing_ratio_from_vapor_pressure,
    saturation_vapor_pressure,
)

WIND_CHILL_MIN_KMH: float = 4.8
BLEND_TEMP_LO_C: float = 10.0
BLEND_TEMP_HI_C: float = 16.0


@dataclass(frozen=True)
class PressureApparentOutput:
    """Outputs of Module I in SI units (Pa, K)."""

    msl_pa: NDArray[np.float64]
    station_pa: NDArray[np.float64]
    msl_trend_3h_pa: NDArray[np.float64]
    apparent_temp_k: NDArray[np.float64]


def _smoothstep(x: NDArray[np.float64], edge0: float, edge1: float) -> NDArray[np.float64]:
    """C^1 cubic Hermite smoothstep mapping [edge0, edge1] -> [0, 1]."""
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def station_pressure_hypsometric(
    msl_pa: ArrayLike,
    elevation_m: ArrayLike,
    temp_k: ArrayLike,
    rh: ArrayLike = 0.70,
    column_lapse_km: float = 0.0065,
) -> NDArray[np.float64]:
    """Convert MSLP (Pa) to station pressure (Pa) via the hypsometric equation.

    Uses mean virtual temperature T_v_mean between sea level and station altitude:
        P_stn = P_msl * exp(-g * z / (R_d * T_v_mean))
    """
    p_msl = np.maximum(50000.0, np.asarray(msl_pa, dtype=np.float64))
    z = np.maximum(0.0, np.asarray(elevation_m, dtype=np.float64))
    t = np.maximum(180.0, np.asarray(temp_k, dtype=np.float64))
    rh_c = np.clip(np.asarray(rh, dtype=np.float64), 0.0, 1.0)

    e_pa = rh_c * saturation_vapor_pressure(t)
    q = mixing_ratio_from_vapor_pressure(e_pa, p_msl)
    # Virtual temperature at station plus half-column lapse to sea level
    tv_station = t * (1.0 + 0.608 * q)
    tv_mean = tv_station + 0.5 * column_lapse_km * z
    return p_msl * np.exp(-(G * z) / (R_D * np.maximum(tv_mean, 180.0)))


def pressure_tendency_3h(msl_pa: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute exact 3-hour MSLP change along axis 0: P(t) - P(t - 3 h).

    For indices 0, 1, 2 (earliest edge of the -48 h history buffer), scales cleanly
    from available elapsed hours so no NaN values are introduced.
    """
    p = np.asarray(msl_pa, dtype=np.float64)
    trend = np.zeros_like(p)
    nt = p.shape[0]
    if nt > 3:
        trend[3:] = p[3:] - p[:-3]
    if nt > 1:
        trend[1] = (p[1] - p[0]) * 3.0
    if nt > 2:
        trend[2] = (p[2] - p[0]) * 1.5
    return trend


def wind_chill_jagti_c(temp_c: ArrayLike, wind_ms: ArrayLike) -> NDArray[np.float64]:
    """Canadian / North American JAG-TI wind chill index in °C.

    Exact formula for T <= 10 °C and V > 4.8 km/h:
        T_wc = 13.12 + 0.6215*T - 11.37*V_kmh^0.16 + 0.3965*T*V_kmh^0.16
    For calm-to-light winds (0 <= V <= 4.8 km/h), linearly interpolates from
    ambient T_c at 0 km/h to the exact JAG-TI value at 4.8 km/h (matching
    Environment Canada's light-wind extension with zero discontinuity).
    """
    t_c = np.asarray(temp_c, dtype=np.float64)
    v_kmh = np.maximum(0.0, np.asarray(wind_ms, dtype=np.float64)) * 3.6
    v_safe = np.maximum(v_kmh, WIND_CHILL_MIN_KMH)
    v_pow = np.power(v_safe, 0.16)
    wc_raw = 13.12 + 0.6215 * t_c - 11.37 * v_pow + 0.3965 * t_c * v_pow
    # Wind chill never warms above ambient air temperature when cold
    wc_clamped = np.minimum(wc_raw, t_c)

    w_wind = np.clip(v_kmh / WIND_CHILL_MIN_KMH, 0.0, 1.0)
    return t_c + w_wind * (wc_clamped - t_c)


def apparent_temp_bom_c(
    temp_c: ArrayLike,
    rh: ArrayLike,
    wind_ms: ArrayLike,
) -> NDArray[np.float64]:
    """Steadman (1994) / Australian Bureau of Meteorology shade apparent temperature (°C).

    Formula: AT = T_c + 0.33 * e_hPa - 0.70 * v_ms - 4.00
    """
    t_c = np.asarray(temp_c, dtype=np.float64)
    rh_c = np.clip(np.asarray(rh, dtype=np.float64), 0.0, 1.0)
    v_ms = np.maximum(0.0, np.asarray(wind_ms, dtype=np.float64))
    e_hpa = (rh_c * saturation_vapor_pressure(t_c + T_FREEZE)) / 100.0
    return t_c + 0.33 * e_hpa - 0.70 * v_ms - 4.00


def compute_apparent_temperature_k(
    temp_k: ArrayLike,
    rh: ArrayLike,
    wind_10m_ms: ArrayLike,
) -> NDArray[np.float64]:
    """Continuous apparent temperature (K) blending JAG-TI wind chill and Steadman/BoM.

    - T <= 10 °C: Canadian/JAG-TI wind chill (with smooth ramp above 4.8 km/h).
    - 10 °C < T < 16 °C: C^1 cubic Hermite blend between wind chill and Steadman/BoM.
    - T >= 16 °C: Steadman/BoM apparent temperature.
    """
    t_k = np.asarray(temp_k, dtype=np.float64)
    t_c = t_k - T_FREEZE

    t_cold = wind_chill_jagti_c(t_c, wind_10m_ms)
    t_warm = apparent_temp_bom_c(t_c, rh, wind_10m_ms)
    w_warm = _smoothstep(t_c, BLEND_TEMP_LO_C, BLEND_TEMP_HI_C)

    at_c = (1.0 - w_warm) * t_cold + w_warm * t_warm
    return at_c + T_FREEZE


def compute_pressure_and_apparent(
    msl_pa: NDArray[np.float64],
    elevation_m: float,
    temp_k: NDArray[np.float64],
    rh: NDArray[np.float64],
    wind_10m_ms: NDArray[np.float64],
) -> PressureApparentOutput:
    """Run all Module I diagnostics across `(nt,)` or `(nt, n_members)`."""
    p_msl = np.asarray(msl_pa, dtype=np.float64)
    p_stn = station_pressure_hypsometric(p_msl, elevation_m, temp_k, rh)
    trend_3h = pressure_tendency_3h(p_msl)
    app_k = compute_apparent_temperature_k(temp_k, rh, wind_10m_ms)
    return PressureApparentOutput(
        msl_pa=p_msl,
        station_pa=p_stn,
        msl_trend_3h_pa=trend_3h,
        apparent_temp_k=app_k,
    )
