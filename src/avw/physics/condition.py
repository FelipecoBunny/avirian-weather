"""Module M — Deterministic weather ConditionCode priority table.

Priority hierarchy (highest priority first -> exact Section 6 ConditionCode):
  1. thunderstorms : CAPE >= 300 J/kg with precip >= 0.2 mm/h, OR CAPE >= 800 J/kg
                     with cloud >= 60%
  2. freezingRain  : precipType == 'freezingRain' and precip >= 0.05 mm/h
  3. sleet         : precipType in ('sleet', 'mixed') and precip >= 0.05 mm/h
  4. snow family   : precipType == 'snow' and (precip >= 0.05 mm/h or snowfall >= 0.05 cm/h)
       - heavySnow   : snowfall >= 3.0 cm/h (or snowWe >= 3.0 mm/h)
       - snowShowers : showery/convective signal and snowfall >= 0.2 cm/h
       - snow        : snowfall >= 0.8 cm/h
       - lightSnow   : snowfall >= 0.2 cm/h
       - flurries    : < 0.2 cm/h
  5. rain family   : precipType == 'rain' and precip >= 0.05 mm/h
       - heavyRain   : precip >= 7.5 mm/h
       - showers     : showery/convective signal and precip >= 0.3 mm/h
       - rain        : precip >= 2.0 mm/h
       - lightRain   : precip >= 0.4 mm/h
       - drizzle     : 0.05 <= precip < 0.4 mm/h
  6. fog           : visibility < 1,000 m
  7. windy         : 10 m wind >= 13.9 m/s (50 km/h) OR gust >= 20.8 m/s (75 km/h)
  8. sky cover     : cloud fraction <0.12 clear, <0.35 mostlyClear, <0.62 partlyCloudy,
                     <0.85 mostlyCloudy, >=0.85 cloudy
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

VALID_CONDITION_CODES: frozenset[str] = frozenset(
    {
        "clear",
        "mostlyClear",
        "partlyCloudy",
        "mostlyCloudy",
        "cloudy",
        "fog",
        "drizzle",
        "lightRain",
        "rain",
        "heavyRain",
        "showers",
        "sleet",
        "freezingRain",
        "flurries",
        "lightSnow",
        "snow",
        "heavySnow",
        "snowShowers",
        "windy",
        "thunderstorms",
    }
)

# Priority ranks used when selecting the headline daily condition from hourly codes
_HAZARD_PRIORITY: dict[str, int] = {
    "thunderstorms": 100,
    "freezingRain": 95,
    "heavySnow": 90,
    "heavyRain": 85,
    "sleet": 80,
    "snow": 75,
    "snowShowers": 70,
    "rain": 65,
    "lightSnow": 60,
    "showers": 55,
    "lightRain": 50,
    "flurries": 45,
    "drizzle": 40,
    "fog": 35,
    "windy": 30,
    "cloudy": 20,
    "mostlyCloudy": 15,
    "partlyCloudy": 10,
    "mostlyClear": 5,
    "clear": 0,
}


def sky_condition_from_cloud(cloud_frac: float) -> str:
    """Map a scalar total cloud fraction [0, 1] to the 5 clear-to-cloudy codes."""
    if cloud_frac < 0.12:
        return "clear"
    if cloud_frac < 0.35:
        return "mostlyClear"
    if cloud_frac < 0.62:
        return "partlyCloudy"
    if cloud_frac < 0.85:
        return "mostlyCloudy"
    return "cloudy"


def classify_hourly_condition(
    cloud_total: ArrayLike,
    precip_mmh: ArrayLike,
    precip_type: ArrayLike,
    snow_we_mmh: ArrayLike,
    snowfall_cmh: ArrayLike,
    visibility_m: ArrayLike,
    wind_10m_ms: ArrayLike,
    gust_10m_ms: ArrayLike,
    cape_jkg: ArrayLike,
    showers_mmh: ArrayLike | None = None,
) -> NDArray[np.object_]:
    """Deterministically assign a Section 6 ConditionCode to every hour."""
    cld = np.clip(np.asarray(cloud_total, dtype=np.float64), 0.0, 1.0)
    p = np.maximum(0.0, np.asarray(precip_mmh, dtype=np.float64))
    ptype = np.asarray(precip_type, dtype=object)
    s_we = np.maximum(0.0, np.asarray(snow_we_mmh, dtype=np.float64))
    s_cm = np.maximum(0.0, np.asarray(snowfall_cmh, dtype=np.float64))
    vis = np.maximum(0.0, np.asarray(visibility_m, dtype=np.float64))
    u10 = np.maximum(0.0, np.asarray(wind_10m_ms, dtype=np.float64))
    gust = np.maximum(0.0, np.asarray(gust_10m_ms, dtype=np.float64))
    cape = np.where(np.isfinite(cape_jkg), np.maximum(0.0, np.asarray(cape_jkg, dtype=np.float64)), 0.0)

    if showers_mmh is not None:
        shw = np.where(np.isfinite(showers_mmh), np.maximum(0.0, np.asarray(showers_mmh, dtype=np.float64)), 0.0)
    else:
        shw = np.zeros_like(p)

    # Showery signal: driver showers dominate total precip or modest instability with broken clouds
    is_showery = (shw >= 0.45 * np.maximum(p, 0.05)) & (shw >= 0.15)
    is_showery = is_showery | ((cape >= 120.0) & (cld < 0.88))

    out = np.empty(p.shape, dtype=object)
    it = np.nditer(p, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        p_i = float(p[idx])
        pt_i = str(ptype[idx])
        c_i = float(cld[idx])
        swe_i = float(s_we[idx])
        scm_i = float(s_cm[idx])
        v_i = float(vis[idx])
        u_i = float(u10[idx])
        g_i = float(gust[idx])
        cp_i = float(cape[idx])
        sh_i = bool(is_showery[idx])

        # 1. Thunderstorms
        if (cp_i >= 300.0 and p_i >= 0.2) or (cp_i >= 800.0 and c_i >= 0.60):
            code = "thunderstorms"
        # 2. Freezing rain
        elif pt_i == "freezingRain" and p_i >= 0.05:
            code = "freezingRain"
        # 3. Sleet / mixed wintry
        elif pt_i in ("sleet", "mixed") and p_i >= 0.05:
            code = "sleet"
        # 4. Snow family
        elif pt_i == "snow" and (p_i >= 0.05 or scm_i >= 0.05):
            if scm_i >= 3.0 or swe_i >= 3.0:
                code = "heavySnow"
            elif sh_i and scm_i >= 0.2:
                code = "snowShowers"
            elif scm_i >= 0.8:
                code = "snow"
            elif scm_i >= 0.2:
                code = "lightSnow"
            else:
                code = "flurries"
        # 5. Rain family
        elif pt_i == "rain" and p_i >= 0.05:
            if p_i >= 7.5:
                code = "heavyRain"
            elif sh_i and p_i >= 0.3:
                code = "showers"
            elif p_i >= 2.0:
                code = "rain"
            elif p_i >= 0.4:
                code = "lightRain"
            else:
                code = "drizzle"
        # 6. Fog
        elif v_i < 1000.0:
            code = "fog"
        # 7. Windy (T1 thresholds: 50 km/h mean or 75 km/h gust)
        elif u_i >= 13.9 or g_i >= 20.8:
            code = "windy"
        # 8. Sky cover
        else:
            code = sky_condition_from_cloud(c_i)

        out[idx] = code
        it.iternext()

    return out


def summarize_daily_condition(
    hourly_codes: NDArray[np.object_],
    hourly_cloud_total: NDArray[np.float64],
    hourly_is_day: NDArray[np.bool_],
    daily_precip_mm: float,
    daily_snowfall_cm: float,
) -> str:
    """Choose one representative daily ConditionCode from a local day's hourly records."""
    codes = [str(c) for c in hourly_codes.tolist()]
    if not codes:
        return "clear"

    # Severe hazards always headline the day if present in at least 1 hour
    for hazard in ("thunderstorms", "freezingRain"):
        if hazard in codes:
            return hazard

    # Significant snow/sleet/rain days pick the highest-priority precipitation code
    if daily_snowfall_cm >= 0.5 or daily_precip_mm >= 1.0:
        precip_codes = [c for c in codes if _HAZARD_PRIORITY.get(c, 0) >= 40]
        if precip_codes:
            return max(precip_codes, key=lambda c: _HAZARD_PRIORITY.get(c, 0))

    # Persistent fog (>= 3 h) or windy (>= 3 h) headline dry days
    if codes.count("fog") >= 3:
        return "fog"
    if codes.count("windy") >= 3:
        return "windy"

    # Otherwise summarize daytime mean sky cover (fallback to all-day mean if polar/partial)
    day_cld = hourly_cloud_total[hourly_is_day] if np.any(hourly_is_day) else hourly_cloud_total
    return sky_condition_from_cloud(float(np.nanmean(day_cld)))
