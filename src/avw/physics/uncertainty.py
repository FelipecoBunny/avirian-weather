"""Module L — Member-wise ensemble physics (C-I) and probabilistic uncertainty.

Plain-language summary:
Rather than inventing fake error bars around a single forecast, we run the
island physics (B transfer table + C wind + D temperature/SEB + E foehn +
F humidity/cloud/fog + G phase/visibility + H soil/snow + I pressure/apparent)
for every single ensemble member (ECMWF ENS + GFS ENS + ICON-EPS = ~122 members)
at each city point in one vectorized NumPy pass.

From that member ensemble we publish:
  - Hourly tempP10C, tempP90C, precipP90Mm, gustP90Ms
  - Hourly precipProbPct = % of valid members with precip >= 0.1 mm/h
  - Daily tMax/tMin P10/P90 and daily precipProbPct (% of members >= 0.2 mm/day)
  - Full member-wise cubes kept in memory for Phase 4 alert likelihoods

Also includes Brier score and reliability-diagram functions for Phase 5 calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import warnings

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from avw.physics.constants import (
    T_FREEZE,
    mixing_ratio_from_vapor_pressure,
    saturation_vapor_pressure,
    uv_to_wind_speed_dir,
)
from avw.physics.foehn import FoehnParams, UpwindBarrierProfile, compute_foehn_parcel
from avw.physics.humidity import compute_humidity_cloud_fog
from avw.physics.orographic import LTOPTransferTable, apply_transfer_table_point, compute_uplift_sensitivity_cw_array
from avw.physics.precip_vis import run_precip_phase_and_visibility
from avw.physics.pressure_apparent import compute_pressure_and_apparent, station_pressure_hypsometric
from avw.physics.radiation_uv import compute_radiation_and_uv
from avw.physics.soil_snow import (
    SoilSnowParams,
    SoilSnowState,
    broadcast_state_to_members,
    run_soil_snow_series,
)
from avw.physics.temperature import SEBParams, simulate_temperature_series
from avw.physics.upstream import UpstreamState, reconstruct_upstream_from_surface
from avw.physics.wind import WindParams, downscale_wind_point

HOURLY_PRECIP_PROB_THRESHOLD_MM: float = 0.1
DAILY_PRECIP_PROB_THRESHOLD_MM: float = 0.2


@dataclass(frozen=True)
class EnsembleCityOutput:
    """Member-wise downscaled physics cubes and published uncertainty quantiles."""

    member_ids: tuple[str, ...]
    n_members: int
    # Hourly summary quantiles aligned with `time_unix` (nt,)
    temp_p10_c: NDArray[np.float64]
    temp_p90_c: NDArray[np.float64]
    precip_p90_mm: NDArray[np.float64]
    gust_p90_ms: NDArray[np.float64]
    precip_prob_pct: NDArray[np.float64]
    # Full member cubes (nt, n_members) retained for Phase 4 alerts & daily quantiles
    member_temp_c: NDArray[np.float64]
    member_apparent_c: NDArray[np.float64]
    member_wind_ms: NDArray[np.float64]
    member_gust_ms: NDArray[np.float64]
    member_precip_mm: NDArray[np.float64]
    member_snowfall_cm: NDArray[np.float64]
    member_visibility_m: NDArray[np.float64]
    member_cape_jkg: NDArray[np.float64]


def _nanpercentile_safe(arr: NDArray[np.float64], q: float, fallback: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute percentile along member axis=1 ignoring NaN trailing members (e.g. ICON > 7.5 d)."""
    with np.errstate(all="ignore"):
        valid_counts = np.sum(np.isfinite(arr), axis=1)
        out = np.nanpercentile(arr, q, axis=1)
        return np.where(valid_counts > 0, out, fallback)


def _nanfrac_ge(arr: NDArray[np.float64], threshold: float) -> NDArray[np.float64]:
    """Fraction of finite ensemble members along axis=1 that are >= threshold, in [0, 1]."""
    valid = np.isfinite(arr)
    denom = np.sum(valid, axis=1)
    hits = np.sum(valid & (arr >= threshold), axis=1)
    return np.divide(hits, denom, out=np.zeros(arr.shape[0], dtype=np.float64), where=denom > 0)


def run_city_ensemble_physics(
    city_id: str,
    lat_deg: float,
    lon_deg: float,
    point_terrain: dict[str, float | np.ndarray],
    barrier_profile: UpwindBarrierProfile,
    transfer_table: LTOPTransferTable,
    ensemble_city_ds: xr.Dataset,
    det_upstream: UpstreamState,
    det_temp_c: NDArray[np.float64],
    det_gust_ms: NDArray[np.float64],
    det_precip_mm: NDArray[np.float64],
    spinup_state: SoilSnowState,
    det_model_spread: dict[str, NDArray[np.float64]] | None = None,
    h_ref_m: float = 1250.0,
    wind_params: WindParams | None = None,
    seb_params: SEBParams | None = None,
    foehn_params: FoehnParams | None = None,
    soil_params: SoilSnowParams | None = None,
) -> EnsembleCityOutput:
    """Vectorized execution of Modules B(table) and C-I across all ensemble members."""
    time_unix = ensemble_city_ds["time_unix"].to_numpy().astype(np.int64)
    member_ids = tuple(str(m) for m in ensemble_city_ds["member"].values.tolist())
    nt = time_unix.size
    nm = len(member_ids)
    elev = float(point_terrain["dem_m"])

    def _get(var: str, default_val: float) -> NDArray[np.float64]:
        if var in ensemble_city_ds:
            return ensemble_city_ds[var].to_numpy().astype(np.float64)
        return np.full((nt, nm), default_val, dtype=np.float64)

    # Raw ensemble member fields (shape: nt, nm). Note: ICON-EPS has NaNs after day 7.5.
    t2_raw = _get("temp_2m", np.nan)
    rh_raw = _get("rh_2m", np.nan)
    mslp_raw = _get("pressure_msl", np.nan)
    u10_raw = _get("u10", np.nan)
    v10_raw = _get("v10", np.nan)
    gust_raw = _get("wind_gust_10m", np.nan)
    cld_raw = _get("cloud_total", np.nan)
    p_amb_raw = _get("precip", np.nan)
    sw_raw = _get("shortwave_rad", np.nan)
    cape_raw = _get("cape", 0.0)
    fl_raw = _get("freezing_level_m", np.nan)
    pbl_raw = _get("pbl_height_m", np.nan) if "pbl_height_m" in ensemble_city_ds else None
    cl_raw = _get("cloud_low", np.nan) if "cloud_low" in ensemble_city_ds else None
    cm_raw = _get("cloud_mid", np.nan) if "cloud_mid" in ensemble_city_ds else None
    ch_raw = _get("cloud_high", np.nan) if "cloud_high" in ensemble_city_ds else None

    # Track where a member actually has valid forecast data (keeps trailing NaN members excluded)
    valid_mask = np.isfinite(t2_raw) & np.isfinite(mslp_raw) & np.isfinite(u10_raw) & np.isfinite(v10_raw)

    # Fill missing cells temporarily with row medians so vectorized math never emits NaNs
    def _fill_row_median(arr: NDArray[np.float64], fallback_1d: NDArray[np.float64] | float) -> NDArray[np.float64]:
        with np.errstate(all="ignore"):
            med = np.nanmedian(arr, axis=1)
        fb = np.broadcast_to(np.asarray(fallback_1d, dtype=np.float64), (nt,))
        med = np.where(np.isfinite(med), med, fb)
        return np.where(np.isfinite(arr), arr, med[:, None])

    t2_m = _fill_row_median(t2_raw, det_temp_c + T_FREEZE)
    rh_m = np.clip(_fill_row_median(rh_raw, 0.80), 0.05, 1.0)
    mslp_m = _fill_row_median(mslp_raw, 101325.0)
    u10_m = _fill_row_median(u10_raw, det_upstream.u_mean / 1.22)
    v10_m = _fill_row_median(v10_raw, det_upstream.v_mean / 1.22)
    gust_m = _fill_row_median(gust_raw, det_gust_ms)
    cld_m = np.clip(_fill_row_median(cld_raw, 0.50), 0.0, 1.0)
    p_amb_m = np.maximum(0.0, _fill_row_median(p_amb_raw, det_precip_mm))
    sw_m = np.maximum(0.0, _fill_row_median(sw_raw, 0.0))
    cape_m = np.maximum(0.0, np.where(np.isfinite(cape_raw), cape_raw, 0.0))
    fl_m = _fill_row_median(fl_raw, det_upstream.freezing_level_m)

    # Reconstruct member-wise upstream state (2-D vectorized across nt x nm)
    up_m = reconstruct_upstream_from_surface(
        time_unix=time_unix,
        temp_2m_k=t2_m,
        rh_2m=rh_m,
        pressure_msl_pa=mslp_m,
        u10_ms=u10_m,
        v10_ms=v10_m,
        freezing_level_m=fl_m,
        h_ref_m=h_ref_m,
        lapse_rate_km=float(np.median(det_upstream.lapse_rate_km)),
    )

    # Module B via cached transfer table (vectorized across all members!)
    c_w_m = compute_uplift_sensitivity_cw_array(
    up_m.rho_v0, up_m.gamma_m, up_m.lapse_rate_km, up_m.layer_rh, p_amb_m
)

    p_tot_m, p_oro_m = apply_transfer_table_point(
        transfer_table,
        city_id,
        up_m.wind_dir_deg,
        up_m.wind_speed,
        up_m.n_moist,
        c_w_m,
        p_amb_m,
    )

    # Module C: Wind & gusts
    w_m = downscale_wind_point(
        driver_u10_ms=u10_m,
        driver_v10_ms=v10_m,
        driver_gust_ms=gust_m,
        shortwave_wm2=sw_m,
        cloud_total=cld_m,
        froude=up_m.froude,
        point_terrain=point_terrain,
        pbl_height_m=pbl_raw,
        cape_jkg=cape_m,
        lat_deg=lat_deg,
        params=wind_params,
    )

    # Hypsometric initial station pressure
    p_sfc_m = station_pressure_hypsometric(mslp_m, elev, t2_m, rh_m)

    # Module D: Temperature & SEB
    deep_soil_2d = np.full((nt, nm), float(np.asarray(spinup_state.t_soil_deep_k).item()), dtype=np.float64)
    t_out_m = simulate_temperature_series(
        time_unix=time_unix,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        point_terrain=point_terrain,
        temp_2m_up_k=t2_m,
        rh_ref=rh_m,
        pressure_sfc_pa=p_sfc_m,
        wind_10m_ms=w_m.wind_speed_ms,
        wind_dir_deg=w_m.wind_dir_deg,
        cloud_total=cld_m,
        driver_shortwave_wm2=sw_m,
        cloud_low=cl_raw,
        cloud_mid=cm_raw,
        cloud_high=ch_raw,
        fallback_lapse_km=det_upstream.lapse_rate_km[:, None],
        deep_soil_temp_k=deep_soil_2d,
        params=seb_params,
    )

    # Module E: Foehn warming
    f_out_m = compute_foehn_parcel(
        t_up_sfc_k=t2_m,
        rh_up_sfc=rh_m,
        p_up_sfc_pa=mslp_m,
        t_city_base_k=t_out_m.temp_k,
        p_city_pa=p_sfc_m,
        wind_speed_ms=up_m.wind_speed,
        wind_dir_deg=up_m.wind_dir_deg,
        froude=up_m.froude,
        barrier_profile=barrier_profile,
        p_oro_city_mmh=p_oro_m,
        ambient_precip_mmh=p_amb_m,
        params=foehn_params,
    )

    # Module F: Humidity, clouds & fog
    e_up_m = rh_m * saturation_vapor_pressure(t2_m)
    q_up_m = mixing_ratio_from_vapor_pressure(e_up_m, mslp_m)
    fetch16 = np.asarray(point_terrain["upwind_fetch_km"], dtype=np.float64)
    pos = np.mod(w_m.wind_dir_deg, 360.0) / 22.5
    s0 = np.floor(pos).astype(np.int32) % 16
    s1 = (s0 + 1) % 16
    ws = pos - np.floor(pos)
    fetch_m = (1.0 - ws) * fetch16[s0] + ws * fetch16[s1]

    rad_m = compute_radiation_and_uv(time_unix, lat_deg, lon_deg, elev, cld_m, cl_raw, cm_raw, ch_raw)
    h_out_m = compute_humidity_cloud_fog(
        temp_k=f_out_m.temp_k,
        pressure_sfc_pa=p_sfc_m,
        q_up_kgkg=q_up_m,
        delta_q_foehn_kgkg=f_out_m.delta_q_kgkg,
        foehn_index=f_out_m.foehn_index,
        p_oro_mmh=p_oro_m,
        precip_total_mmh=p_tot_m,
        latent_flux_wm2=t_out_m.latent_flux_wm2,
        net_radiation_wm2=t_out_m.net_radiation_wm2,
        shortwave_wm2=rad_m.ghi_wm2,
        wind_10m_ms=w_m.wind_speed_ms,
        fetch_km=fetch_m,
        tpi_15km=float(point_terrain["tpi_15km"]),
        drv_cloud_total=cld_m,
        drv_cloud_low=cl_raw,
        drv_cloud_mid=cm_raw,
        drv_cloud_high=ch_raw,
        pbl_height_m=pbl_raw,
    )

    # Module G: Precipitation phase & visibility
    g_out_m = run_precip_phase_and_visibility(
        precip_mmh=p_tot_m,
        temp_k=f_out_m.temp_k,
        rh=h_out_m.rh,
        pressure_sfc_pa=p_sfc_m,
        freezing_level_m=up_m.freezing_level_m,
        elevation_m=elev,
        wind_10m_ms=w_m.wind_speed_ms,
        fog_lwc_gm3=h_out_m.fog_lwc_gm3,
    )

    # Module H: Soil & snowpack across all members
    spin_bcast = broadcast_state_to_members(spinup_state, nm)
    _ = run_soil_snow_series(
        initial_state=spin_bcast,
        temp_air_k=f_out_m.temp_k,
        rh=h_out_m.rh,
        pressure_sfc_pa=p_sfc_m,
        wind_10m_ms=w_m.wind_speed_ms,
        shortwave_wm2=rad_m.ghi_wm2,
        cloud_total=h_out_m.cloud_total,
        rain_mm=g_out_m.rain_mm,
        snow_we_mm=g_out_m.snow_we_mm,
        slr=g_out_m.slr,
        albedo_bare=float(point_terrain["albedo"]),
        z0_bare_m=float(point_terrain["z0_m"]),
        sky_view_factor=float(point_terrain["sky_view_factor"]),
        params=soil_params,
    )

    # Module I: Pressure & apparent temperature
    pi_m = compute_pressure_and_apparent(mslp_m, elev, f_out_m.temp_k, h_out_m.rh, w_m.wind_speed_ms)

    # Mask back any trailing NaN member-hours (e.g. ICON-EPS beyond day 7.5)
    temp_c_cube = np.where(valid_mask, f_out_m.temp_k - T_FREEZE, np.nan)
    app_c_cube = np.where(valid_mask, pi_m.apparent_temp_k - T_FREEZE, np.nan)
    wind_cube = np.where(valid_mask, w_m.wind_speed_ms, np.nan)
    gust_cube = np.where(valid_mask, w_m.gust_ms, np.nan)
    precip_cube = np.where(valid_mask, p_tot_m, np.nan)
    snow_cm_cube = np.where(valid_mask, g_out_m.snowfall_cm, np.nan)
    vis_cube = np.where(valid_mask, g_out_m.visibility_m, np.nan)
    cape_cube = np.where(valid_mask, cape_m, np.nan)

    # Compute hourly P10 / P90 and precip probability
    temp_p10 = _nanpercentile_safe(temp_c_cube, 10.0, det_temp_c)
    temp_p90 = _nanpercentile_safe(temp_c_cube, 90.0, det_temp_c)
    precip_p90 = np.maximum(0.0, _nanpercentile_safe(precip_cube, 90.0, det_precip_mm))
    gust_p90 = np.maximum(0.0, _nanpercentile_safe(gust_cube, 90.0, det_gust_ms))
    precip_prob_pct = 100.0 * _nanfrac_ge(precip_cube, HOURLY_PRECIP_PROB_THRESHOLD_MM)

    # Fold deterministic multi-model spread in as extra uncertainty floor (Phase 2 requirement)
    if det_model_spread:
        if "temp_2m_model_spread" in det_model_spread:
            t_sp = np.nan_to_num(det_model_spread["temp_2m_model_spread"], nan=0.0)
            # 1.28 * sigma corresponds to P10/P90 half-width of a Gaussian
            half_w = 0.5 * (temp_p90 - temp_p10)
            extra = np.maximum(0.0, 1.2816 * t_sp - half_w)
            temp_p10 = temp_p10 - extra
            temp_p90 = temp_p90 + extra
        if "wind_gust_10m_model_spread" in det_model_spread:
            g_sp = np.nan_to_num(det_model_spread["wind_gust_10m_model_spread"], nan=0.0)
            gust_p90 = np.maximum(gust_p90, det_gust_ms + 1.2816 * g_sp)
        if "precip_model_spread" in det_model_spread:
            p_sp = np.nan_to_num(det_model_spread["precip_model_spread"], nan=0.0)
            precip_p90 = np.maximum(precip_p90, det_precip_mm + 1.2816 * p_sp)

    # Enforce strict quantile ordering & non-negativity
    temp_p10 = np.minimum(temp_p10, temp_p90)
    precip_p90 = np.maximum(0.0, precip_p90)
    gust_p90 = np.maximum(0.0, gust_p90)
    precip_prob_pct = np.clip(precip_prob_pct, 0.0, 100.0)

    return EnsembleCityOutput(
        member_ids=member_ids,
        n_members=nm,
        temp_p10_c=temp_p10,
        temp_p90_c=temp_p90,
        precip_p90_mm=precip_p90,
        gust_p90_ms=gust_p90,
        precip_prob_pct=precip_prob_pct,
        member_temp_c=temp_c_cube,
        member_apparent_c=app_c_cube,
        member_wind_ms=wind_cube,
        member_gust_ms=gust_cube,
        member_precip_mm=precip_cube,
        member_snowfall_cm=snow_cm_cube,
        member_visibility_m=vis_cube,
        member_cape_jkg=cape_cube,
    )


def compute_daily_uncertainty_for_indices(
    ens: EnsembleCityOutput,
    day_hour_indices: NDArray[np.int32],
    det_t_max_c: float,
    det_t_min_c: float,
) -> dict[str, float]:
    """Compute daily Tmax/Tmin P10/P90 and daily precip probability (>= 0.2 mm/day)."""
    idx = day_hour_indices
    if idx.size == 0:
        return {
            "tMaxP10C": det_t_max_c,
            "tMaxP90C": det_t_max_c,
            "tMinP10C": det_t_min_c,
            "tMinP90C": det_t_min_c,
            "precipProbPct": 0.0,
        }

    t_sub = ens.member_temp_c[idx, :]      # (nh, nm)
    p_sub = ens.member_precip_mm[idx, :]   # (nh, nm)

    # Require a member to have at least half the day's hours valid to vote on daily extremes
    min_valid = max(1, idx.size // 2)
    valid_member = np.sum(np.isfinite(t_sub), axis=0) >= min_valid

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tmax_m = np.where(valid_member, np.nanmax(t_sub, axis=0), np.nan)
        tmin_m = np.where(valid_member, np.nanmin(t_sub, axis=0), np.nan)
        ptot_m = np.where(valid_member, np.nansum(np.where(np.isfinite(p_sub), p_sub, 0.0), axis=0), np.nan)

    valid_tmax = tmax_m[np.isfinite(tmax_m)]
    valid_tmin = tmin_m[np.isfinite(tmin_m)]
    valid_ptot = ptot_m[np.isfinite(ptot_m)]

    if valid_tmax.size == 0:
        return {
            "tMaxP10C": det_t_max_c,
            "tMaxP90C": det_t_max_c,
            "tMinP10C": det_t_min_c,
            "tMinP90C": det_t_min_c,
            "precipProbPct": 0.0,
        }

    tmax_p10, tmax_p90 = float(np.percentile(valid_tmax, 10)), float(np.percentile(valid_tmax, 90))
    tmin_p10, tmin_p90 = float(np.percentile(valid_tmin, 10)), float(np.percentile(valid_tmin, 90))
    p_prob = 100.0 * float(np.mean(valid_ptot >= DAILY_PRECIP_PROB_THRESHOLD_MM))

    return {
        "tMaxP10C": min(tmax_p10, tmax_p90),
        "tMaxP90C": max(tmax_p10, tmax_p90),
        "tMinP10C": min(tmin_p10, tmin_p90),
        "tMinP90C": max(tmin_p10, tmin_p90),
        "precipProbPct": float(np.clip(p_prob, 0.0, 100.0)),
    }


def brier_score(forecast_probs: NDArray[np.float64], observed_binary: NDArray[np.bool_]) -> float:
    """Mean squared probability error (0 = perfect, 0.25 = uninformative 50/50)."""
    p = np.clip(np.asarray(forecast_probs, dtype=np.float64), 0.0, 1.0)
    o = np.asarray(observed_binary, dtype=np.float64)
    return float(np.mean((p - o) ** 2))


def reliability_diagram(
    forecast_probs: NDArray[np.float64],
    observed_binary: NDArray[np.bool_],
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Compute binned reliability statistics for Phase 5 probability calibration."""
    p = np.clip(np.asarray(forecast_probs, dtype=np.float64), 0.0, 1.0)
    o = np.asarray(observed_binary, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        rows.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": cnt,
                "mean_forecast": round(float(np.mean(p[mask])), 4) if cnt > 0 else float("nan"),
                "observed_freq": round(float(np.mean(o[mask])), 4) if cnt > 0 else float("nan"),
            }
        )
    return rows
