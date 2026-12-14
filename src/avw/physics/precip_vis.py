"""Module G — Precipitation phase, snowfall depth, and Koschmieder visibility.

Plain-language summary:
Deciding whether falling water arrives as rain, snow, sleet, or freezing rain
depends on both the surface wet-bulb temperature (evaporative cooling can turn
rain into snow even slightly above 0 °C!) and the temperature profile overhead:
  - A warm nose aloft (> 0.5 °C) above sub-freezing surface air produces
    freezing rain (deep warm nose) or sleet (partially refrozen pellets).
  - Otherwise, a smooth probabilistic transition across wet-bulb 0.0–1.5 °C
    splits hourly liquid equivalent cleanly into rain + snow water equivalent,
    and converts snow SWE into cm using a temperature-dependent snow-to-liquid
    ratio (heavier wet snow near 0 °C, lighter dry snow well below freezing).
Visibility combines clean marine aerosol (growing with RH), Kunkel (1984) fog
liquid water extinction, rain extinction, and Rasmussen et al. (1999) snow
extinction via Koschmieder's law, capped at 50 km.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from avw.physics.constants import T_FREEZE, wet_bulb_temperature

KOSCHMIEDER_CONST: float = 3.912023005428146  # -ln(0.02)
VIS_MIN_M: float = 20.0
VIS_MAX_M: float = 50000.0


@dataclass(frozen=True)
class PrecipVisOutput:
    """Outputs of Module G precipitation phase, snowfall, and visibility."""

    wet_bulb_k: NDArray[np.float64]         # Surface wet-bulb temperature (K)
    snow_fraction: NDArray[np.float64]      # Snow fraction of total precip [0, 1]
    rain_mm: NDArray[np.float64]            # Liquid rain (mm/h)
    snow_we_mm: NDArray[np.float64]         # Snow water equivalent (mm/h)
    snowfall_cm: NDArray[np.float64]        # Fresh snowfall depth (cm/h)
    slr: NDArray[np.float64]                # Snow-to-liquid ratio (cm snow / cm SWE)
    precip_type: NDArray[np.object_]        # 'none'|'rain'|'snow'|'sleet'|'freezingRain'|'mixed'
    visibility_m: NDArray[np.float64]       # Horizontal visibility (m), capped at 50,000 m


def snow_to_liquid_ratio(temp_k: ArrayLike, wind_10m_ms: ArrayLike = 3.0) -> NDArray[np.float64]:
    """Temperature- and wind-dependent Snow-to-Liquid Ratio (SLR, dimensionless).

    Wet snow near 0 C: ~7-9; cold maritime snow at -5 C: ~13; dry snow at -12 C: ~18.
    Strong winds fracture dendrites and slightly compact fresh snow.
    """
    t_c = np.asarray(temp_k, dtype=np.float64) - T_FREEZE
    u10 = np.maximum(0.0, np.asarray(wind_10m_ms, dtype=np.float64))

    # Smooth Kuchera-inspired curve from 7.5 at >= +1 C up to ~19 at -15 C
    slr_base = np.where(
        t_c >= 0.0,
        np.maximum(6.0, 8.5 - 1.5 * t_c),
        8.5 + 10.5 * (1.0 - np.exp(t_c / 8.5)),
    )
    # Wind compaction reduces SLR up to 20% in gale-force gusts
    wind_factor = 1.0 - 0.20 * np.tanh(np.maximum(0.0, u10 - 6.0) / 12.0)
    return np.clip(slr_base * wind_factor, 5.5, 22.0)


def detect_warm_nose_aloft(
    elevation_m: float,
    pl_geopotential_m: NDArray[np.float64] | None,
    pl_temp_k: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | tuple[None, None]:
    """Return (max_warm_nose_c, warm_layer_depth_m) above `elevation_m` if profiles exist."""
    if pl_geopotential_m is None or pl_temp_k is None:
        return None, None
    nt = pl_temp_k.shape[0]
    max_warm_c = np.full(nt, -99.0, dtype=np.float64)
    warm_depth_m = np.zeros(nt, dtype=np.float64)

    for t in range(nt):
        z_t = pl_geopotential_m[t]
        t_c = pl_temp_k[t] - T_FREEZE
        above = np.isfinite(z_t) & np.isfinite(t_c) & (z_t > elevation_m + 150.0) & (z_t < elevation_m + 3500.0)
        if np.any(above):
            za = z_t[above]
            ta = t_c[above]
            max_warm_c[t] = float(np.max(ta))
            # Estimate depth of > 0 C layer aloft
            pos = ta > 0.0
            if np.any(pos):
                z_pos = za[pos]
                warm_depth_m[t] = max(200.0, float(np.max(z_pos) - np.min(z_pos)) + 250.0)

    return max_warm_c, warm_depth_m


def classify_precipitation_phase(
    precip_mmh: NDArray[np.float64],
    temp_k: NDArray[np.float64],
    rh: NDArray[np.float64],
    pressure_sfc_pa: NDArray[np.float64],
    freezing_level_m: NDArray[np.float64],
    elevation_m: float,
    wind_10m_ms: NDArray[np.float64],
    pl_geopotential_m: NDArray[np.float64] | None = None,
    pl_temp_k: NDArray[np.float64] | None = None,
    precip_trace_mmh: float = 0.01,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.object_],
]:
    """Partition hourly precipitation into rain, snow, sleet, freezing rain, or mixed."""
    p_tot = np.maximum(0.0, np.asarray(precip_mmh, dtype=np.float64))
    t = np.asarray(temp_k, dtype=np.float64)
    t_c = t - T_FREEZE
    tw_k = wet_bulb_temperature(t, rh, pressure_sfc_pa)
    tw_c = tw_k - T_FREEZE
    fl_agl = np.asarray(freezing_level_m, dtype=np.float64) - elevation_m

    # Smooth probabilistic snow fraction centered around wet-bulb +0.55 C (0..1.5 C transition)
    # Slightly modulated when freezing level sits well above terrain (deep melting layer)
    melt_shift = np.clip((fl_agl - 300.0) / 1200.0, -0.35, 0.55)
    tw_eff = tw_c + 0.35 * melt_shift
    snow_frac = 1.0 / (1.0 + np.exp((tw_eff - 0.55) / 0.32))
    # Force pure snow when very cold and pure rain when clearly warm
    snow_frac = np.where(tw_c <= -1.2, 1.0, np.where(tw_c >= 2.8, 0.0, snow_frac))

    # Check for elevated warm nose (freezing rain / sleet when surface T <= 0 C)
    max_warm_c, warm_depth_m = detect_warm_nose_aloft(elevation_m, pl_geopotential_m, pl_temp_k)
    has_warm_nose = np.zeros(p_tot.shape, dtype=bool)
    is_frz_rain = np.zeros(p_tot.shape, dtype=bool)
    is_sleet = np.zeros(p_tot.shape, dtype=bool)

    if max_warm_c is not None and warm_depth_m is not None:
        mw = max_warm_c[:, None] if p_tot.ndim == 2 else max_warm_c
        wd = warm_depth_m[:, None] if p_tot.ndim == 2 else warm_depth_m
        has_warm_nose = (t_c <= 0.0) & (mw > 0.5)
        # Deep warm nose (> 2.5 C or > 500 m) -> supercooled liquid drops reach ground as freezing rain
        is_frz_rain = has_warm_nose & ((mw >= 2.5) | (wd >= 600.0))
        # Modest warm nose (0.5..2.5 C) -> partially melted flakes refreeze into sleet
        is_sleet = has_warm_nose & (~is_frz_rain)

    # Adjust snow fraction for warm-nose cases
    snow_frac = np.where(is_frz_rain, 0.0, snow_frac)
    snow_frac = np.where(is_sleet, 0.5, snow_frac)

    has_precip = p_tot >= precip_trace_mmh
    snow_we = np.where(has_precip, p_tot * snow_frac, 0.0)
    rain_mm = np.where(has_precip, p_tot - snow_we, 0.0)

    slr = snow_to_liquid_ratio(t, wind_10m_ms)
    snowfall_cm = (snow_we * slr) / 10.0  # mm SWE * SLR / 10 = cm snow

    # Categorical precip_type consistent with temperature profile & snow_frac
    ptype = np.full(p_tot.shape, "none", dtype=object)
    ptype = np.where(has_precip & (snow_frac >= 0.85), "snow", ptype)
    ptype = np.where(has_precip & (snow_frac <= 0.15), "rain", ptype)
    ptype = np.where(has_precip & (snow_frac > 0.15) & (snow_frac < 0.85), "mixed", ptype)
    ptype = np.where(has_precip & is_sleet, "sleet", ptype)
    ptype = np.where(has_precip & is_frz_rain, "freezingRain", ptype)

    return tw_k, snow_frac, rain_mm, snow_we, snowfall_cm, slr, ptype


def compute_visibility_m(
    rh: ArrayLike,
    fog_lwc_gm3: ArrayLike,
    rain_mmh: ArrayLike,
    snow_we_mmh: ArrayLike,
    slr: ArrayLike,
    wind_10m_ms: ArrayLike,
) -> NDArray[np.float64]:
    """Horizontal meteorological visibility (m) via Koschmieder's law, capped at 50 km.

    Combines:
      - Clean marine Rayleigh + RH-dependent hygroscopic sea-salt aerosol
      - Kunkel (1984) fog liquid-water extinction: beta_fog = 144.7 * LWC^0.88
      - Raindrop extinction (Atlas/Ulbrich): beta_rain = 0.365 * R^0.63
      - Snowflake extinction (Rasmussen et al. 1999): beta_snow = 1.6 * S_we^0.75 * (SLR/10)^0.4
    """
    rh_c = np.clip(np.asarray(rh, dtype=np.float64), 0.05, 0.999)
    lwc = np.maximum(0.0, np.asarray(fog_lwc_gm3, dtype=np.float64))
    r = np.maximum(0.0, np.asarray(rain_mmh, dtype=np.float64))
    s_we = np.maximum(0.0, np.asarray(snow_we_mmh, dtype=np.float64))
    slr_a = np.clip(np.asarray(slr, dtype=np.float64), 5.0, 22.0)
    u10 = np.maximum(0.0, np.asarray(wind_10m_ms, dtype=np.float64))

    # 1. Clean Southern Ocean Rayleigh + hygroscopic marine aerosol (km^-1)
    beta_rayleigh = 0.012
    sea_spray = 1.0 + 0.04 * np.maximum(0.0, u10 - 6.0)
    # Hygroscopic swelling grows smoothly as RH approaches 100%
    beta_aerosol = 0.032 * sea_spray * np.power(np.maximum(1.0 - rh_c, 0.015), -0.60)

    # 2. Kunkel (1984) fog extinction (km^-1, LWC in g m^-3)
    beta_fog = np.where(lwc > 1e-4, 144.7 * np.power(lwc, 0.88), 0.0)

    # 3. Liquid precipitation extinction (km^-1)
    beta_rain = np.where(r > 1e-4, 0.365 * np.power(r, 0.63), 0.0)

    # 4. Snow extinction (Rasmussen et al. 1999: dry large flakes reduce visibility more per mm SWE)
    beta_snow = np.where(s_we > 1e-4, 1.60 * np.power(s_we, 0.75) * np.power(slr_a / 10.0, 0.40), 0.0)

    beta_total = np.maximum(beta_rayleigh + beta_aerosol + beta_fog + beta_rain + beta_snow, 1e-4)
    vis_m = (KOSCHMIEDER_CONST / beta_total) * 1000.0
    return np.clip(vis_m, VIS_MIN_M, VIS_MAX_M)


def run_precip_phase_and_visibility(
    precip_mmh: NDArray[np.float64],
    temp_k: NDArray[np.float64],
    rh: NDArray[np.float64],
    pressure_sfc_pa: NDArray[np.float64],
    freezing_level_m: NDArray[np.float64],
    elevation_m: float,
    wind_10m_ms: NDArray[np.float64],
    fog_lwc_gm3: NDArray[np.float64],
    pl_geopotential_m: NDArray[np.float64] | None = None,
    pl_temp_k: NDArray[np.float64] | None = None,
) -> PrecipVisOutput:
    """Run full Module G diagnostics for a city time series or ensemble array."""
    tw_k, snow_frac, rain_mm, snow_we, snowfall_cm, slr, ptype = classify_precipitation_phase(
        precip_mmh=precip_mmh,
        temp_k=temp_k,
        rh=rh,
        pressure_sfc_pa=pressure_sfc_pa,
        freezing_level_m=freezing_level_m,
        elevation_m=elevation_m,
        wind_10m_ms=wind_10m_ms,
        pl_geopotential_m=pl_geopotential_m,
        pl_temp_k=pl_temp_k,
    )
    vis_m = compute_visibility_m(
        rh=rh,
        fog_lwc_gm3=fog_lwc_gm3,
        rain_mmh=rain_mm,
        snow_we_mmh=snow_we,
        slr=slr,
        wind_10m_ms=wind_10m_ms,
    )
    return PrecipVisOutput(
        wet_bulb_k=tw_k,
        snow_fraction=snow_frac,
        rain_mm=rain_mm,
        snow_we_mm=snow_we,
        snowfall_cm=snowfall_cm,
        slr=slr,
        precip_type=ptype,
        visibility_m=vis_m,
    )
