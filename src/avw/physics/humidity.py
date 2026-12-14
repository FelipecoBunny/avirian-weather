"""Module F — Humidity conservation, cloud layers, LCL, and radiation fog.

Plain-language summary:
Water vapor travels with the air mass:
  - Starts from the upstream mixing ratio, loses moisture to orographic/foehn
    rainout, and gains moisture from evaporation over wet ground along the fetch.
  - Relative humidity and dew point are recalculated from the final local
    temperature (so foehn warming or afternoon heating lowers RH, while
    nocturnal cooling pushes RH toward 100%).
  - Cloud base comes from the Lifting Condensation Level (LCL) compared against
    terrain. Windward slopes build extra low orographic cloud; leeward foehn
    subsidence clears low cloud so Valia gets realistic sunshine.
  - Radiation fog builds through clear, calm, high-RH nights (especially in
    basins) and burns off progressively after sunrise as solar heating returns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from avw.physics.constants import (
    L_V,
    R_D,
    dewpoint_from_vapor_pressure,
    mixing_ratio_from_vapor_pressure,
    saturation_mixing_ratio,
    saturation_vapor_pressure,
    vapor_pressure_from_mixing_ratio,
)


@dataclass(frozen=True)
class HumidityCloudOutput:
    """Outputs of Module F humidity, cloud fractions, LCL, and fog liquid water."""

    mixing_ratio_kgkg: NDArray[np.float64]  # Conserved + adjusted q (kg/kg)
    rh: NDArray[np.float64]                 # Relative humidity fraction [0.05, 1.0]
    dew_point_k: NDArray[np.float64]        # Dew point (K), strictly <= temp_k
    lcl_agl_m: NDArray[np.float64]          # Cloud base height above ground (m)
    cloud_low: NDArray[np.float64]          # Low cloud fraction [0, 1]
    cloud_mid: NDArray[np.float64]          # Mid cloud fraction [0, 1]
    cloud_high: NDArray[np.float64]         # High cloud fraction [0, 1]
    cloud_total: NDArray[np.float64]        # Total cloud fraction [0, 1]
    fog_lwc_gm3: NDArray[np.float64]        # Near-surface fog liquid water content (g m^-3)


def compute_humidity_cloud_fog(
    temp_k: NDArray[np.float64],
    pressure_sfc_pa: NDArray[np.float64],
    q_up_kgkg: NDArray[np.float64],
    delta_q_foehn_kgkg: NDArray[np.float64],
    foehn_index: NDArray[np.float64],
    p_oro_mmh: NDArray[np.float64],
    precip_total_mmh: NDArray[np.float64],
    latent_flux_wm2: NDArray[np.float64],
    net_radiation_wm2: NDArray[np.float64],
    shortwave_wm2: NDArray[np.float64],
    wind_10m_ms: NDArray[np.float64],
    fetch_km: NDArray[np.float64],
    tpi_15km: float,
    drv_cloud_total: NDArray[np.float64],
    drv_cloud_low: NDArray[np.float64] | None = None,
    drv_cloud_mid: NDArray[np.float64] | None = None,
    drv_cloud_high: NDArray[np.float64] | None = None,
    pbl_height_m: NDArray[np.float64] | None = None,
) -> HumidityCloudOutput:
    """Run Module F across an hourly series `(nt,)` or ensemble array `(nt, n_members)`."""
    t = np.asarray(temp_k, dtype=np.float64)
    p = np.maximum(50000.0, np.asarray(pressure_sfc_pa, dtype=np.float64))
    q_up = np.maximum(1e-5, np.asarray(q_up_kgkg, dtype=np.float64))
    dq_f = np.asarray(delta_q_foehn_kgkg, dtype=np.float64)
    f_idx = np.clip(np.asarray(foehn_index, dtype=np.float64), 0.0, 1.0)
    p_oro = np.asarray(p_oro_mmh, dtype=np.float64)
    p_tot = np.maximum(0.0, np.asarray(precip_total_mmh, dtype=np.float64))
    le = np.maximum(0.0, np.asarray(latent_flux_wm2, dtype=np.float64))
    r_net = np.asarray(net_radiation_wm2, dtype=np.float64)
    sw = np.maximum(0.0, np.asarray(shortwave_wm2, dtype=np.float64))
    u10 = np.maximum(0.0, np.asarray(wind_10m_ms, dtype=np.float64))
    fetch_m = np.maximum(0.0, np.asarray(fetch_km, dtype=np.float64)) * 1000.0

    # 1. Conserve mixing ratio along trajectory:
    #    subtract foehn rainout and local precipitation washout; add evaporation over wet ground.
    rho_air = p / (R_D * np.maximum(t, 180.0))
    if pbl_height_m is not None:
        h_pbl = np.where(np.isfinite(pbl_height_m) & (pbl_height_m > 150.0), pbl_height_m, 750.0)
    else:
        h_pbl = np.full_like(t, 750.0)

    # Residence time over land capped at 6 h for boundary-layer moisture uptake
    t_res = np.minimum(fetch_m / np.maximum(u10, 2.0), 6.0 * 3600.0)
    dq_evap = (le / (rho_air * L_V * h_pbl)) * t_res
    dq_evap = np.clip(dq_evap, 0.0, 0.0020)

    # Modest local moisture removal during heavy precipitation
    dq_precip_loss = -np.minimum(0.0006, 0.00008 * p_tot)

    q_raw = np.maximum(1e-5, q_up + dq_f + dq_evap + dq_precip_loss)
    qs_local = saturation_mixing_ratio(t, p)

    # Supersaturation condenses directly into near-surface fog/stratus liquid water
    excess_q = np.maximum(0.0, q_raw - qs_local)
    q_final = np.minimum(q_raw, qs_local)

    e_final = vapor_pressure_from_mixing_ratio(q_final, p)
    es_local = saturation_vapor_pressure(t)
    rh = np.clip(e_final / np.maximum(es_local, 1.0), 0.05, 1.0)
    td = dewpoint_from_vapor_pressure(e_final, temp_k=t)

    # 2. Cloud base above ground (LCL via Espy formula)
    lcl_agl = np.maximum(0.0, 125.0 * (t - td))

    # 3. Cloud layers adjusted from driver
    c_tot_drv = np.clip(np.where(np.isfinite(drv_cloud_total), drv_cloud_total, 0.5), 0.0, 1.0)
    if drv_cloud_low is not None and drv_cloud_mid is not None and drv_cloud_high is not None:
        c_low_0 = np.clip(np.where(np.isfinite(drv_cloud_low), drv_cloud_low, c_tot_drv * 0.55), 0.0, 1.0)
        c_mid_0 = np.clip(np.where(np.isfinite(drv_cloud_mid), drv_cloud_mid, c_tot_drv * 0.40), 0.0, 1.0)
        c_high_0 = np.clip(np.where(np.isfinite(drv_cloud_high), drv_cloud_high, c_tot_drv * 0.35), 0.0, 1.0)
    else:
        c_low_0 = np.clip(c_tot_drv * 0.65, 0.0, 1.0)
        c_mid_0 = np.clip(c_tot_drv * 0.45, 0.0, 1.0)
        c_high_0 = np.clip(c_tot_drv * 0.35, 0.0, 1.0)

    # Windward uplift builds extra low cloud; leeward subsidence + foehn clears low cloud
    upslope_cloud = np.where(p_oro > 0.05, 0.45 * np.tanh(p_oro / 0.8), 0.0)
    lee_clearing = np.where(p_oro < -0.02, 0.35 * np.tanh(-p_oro / 0.6), 0.0) + 0.55 * f_idx
    # High surface RH with low LCL also supports low stratus
    stratus_boost = np.clip((rh - 0.90) / 0.10, 0.0, 1.0) * 0.30

    # Active precipitation guarantees at least solid low/mid cloud cover
    precip_floor = np.where(p_tot >= 0.1, np.clip(0.55 + 0.35 * np.tanh(p_tot / 1.5), 0.0, 0.95), 0.0)

    c_low = np.clip(c_low_0 + upslope_cloud + stratus_boost - lee_clearing, 0.0, 1.0)
    c_low = np.maximum(c_low, precip_floor * 0.85)
    c_mid = np.clip(c_mid_0 - 0.18 * f_idx + 0.12 * np.tanh(np.maximum(0.0, p_oro) / 1.5), 0.0, 1.0)
    c_mid = np.maximum(c_mid, precip_floor * 0.60)
    c_high = np.clip(c_high_0 - 0.05 * f_idx, 0.0, 1.0)

    # 4. Sequential radiation fog & hill-fog liquid water content (g m^-3)
    #    Accumulates under clear, calm, high-RH nights; burns off progressively after sunrise.
    nt = t.shape[0]
    fog_lwc = np.zeros_like(t, dtype=np.float64)
    basin_boost = 1.0 + 0.45 * np.tanh(max(0.0, -tpi_15km) / 150.0)

    # Hill/stratus condensation component (instantaneous from supersaturation or ground-touching LCL)
    lwc_supersat = excess_q * rho_air * 1000.0 * 0.35  # g m^-3 (partial fallout/deposition)
    lwc_hill = np.where((lcl_agl < 45.0) & (c_low > 0.65) & (rh > 0.96), 0.08 * (1.0 - lcl_agl / 45.0), 0.0)

    rad_fog_state = np.zeros(t.shape[1:], dtype=np.float64) if t.ndim > 1 else np.asarray(0.0, dtype=np.float64)

    for k in range(nt):
        is_night_cool = (r_net[k] < -5.0) & (sw[k] < 15.0)
        calm_f = np.exp(-((u10[k] / 2.6) ** 2))
        humid_f = np.clip((rh[k] - 0.91) / 0.08, 0.0, 1.0)
        clear_f = 1.0 - 0.65 * np.maximum(c_low[k], c_mid[k])

        # Growth rate (g m^-3 per hour) under ideal radiation-fog conditions
        growth = np.where(is_night_cool, 0.095 * calm_f * humid_f * np.maximum(0.15, clear_f) * basin_boost, 0.0)

        # Burn-off decay: sunlight, wind mixing, or falling RH disperse radiation fog
        sun_burn = np.clip(sw[k] / 140.0, 0.0, 1.0) * 0.65
        wind_mix = np.clip((u10[k] - 2.5) / 4.5, 0.0, 1.0) * 0.55
        dry_burn = np.clip((0.92 - rh[k]) / 0.10, 0.0, 1.0) * 0.65
        decay = np.clip(sun_burn + wind_mix + dry_burn, 0.05, 0.95)

        rad_fog_state = np.clip(rad_fog_state * (1.0 - decay) + growth, 0.0, 0.45)
        rad_fog_state = np.where(rad_fog_state < 0.005, 0.0, rad_fog_state)

        fog_lwc[k] = np.clip(np.maximum(rad_fog_state, lwc_supersat[k] + lwc_hill[k]), 0.0, 0.60)

    # Dense fog implies surface stratus in c_low
    c_low = np.where(fog_lwc >= 0.04, np.maximum(c_low, np.clip(fog_lwc / 0.12, 0.5, 1.0)), c_low)

    # Random-maximum cloud overlap for total cloud cover (always >= max layer)
    c_rand = 1.0 - (1.0 - c_low) * (1.0 - c_mid) * (1.0 - c_high)
    c_max = np.maximum(np.maximum(c_low, c_mid), c_high)
    c_total = np.clip(0.55 * c_rand + 0.45 * c_max, c_max, 1.0)

    return HumidityCloudOutput(
        mixing_ratio_kgkg=q_final,
        rh=rh,
        dew_point_k=td,
        lcl_agl_m=lcl_agl,
        cloud_low=c_low,
        cloud_mid=c_mid,
        cloud_high=c_high,
        cloud_total=c_total,
        fog_lwc_gm3=fog_lwc,
    )
