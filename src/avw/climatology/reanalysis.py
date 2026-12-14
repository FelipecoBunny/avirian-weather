"""Year-chunked ERA5 reanalysis backtest using the exact Phase 3 physics modules.

Plain-language summary:
Runs Avirian's mesoscale physics (Modules A-J) over 20 years of historical ERA5
hourly data (2005-2024) fetched from Open-Meteo's `/v1/archive` endpoint:
  - Fetches one year at a time and caches raw ERA5 payloads permanently on disk.
  - Carries Module H's two-layer soil and snowpack state seamlessly across year
    boundaries so winter snow and deep-soil temperatures evolve naturally.
  - Produces 366-day Schema 1 climatology JSON files (`data/climatology/<id>.json`)
    using a circular +/-7-day smoothing window for smooth daily P10/P90 curves.
  - Enforces that every parameter in `config/calibration.yml` stays strictly
    inside its declared structural window.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from jsonschema import Draft202012Validator
from numpy.typing import NDArray

from avw.drivers.base import DriverProvider, SamplePoint
from avw.io.publisher import dump_canonical_json_bytes
from avw.physics.constants import (
    T_FREEZE,
    mixing_ratio_from_vapor_pressure,
    saturation_vapor_pressure,
)
from avw.physics.foehn import FoehnParams, UpwindBarrierProfile, compute_foehn_parcel, compute_upwind_barrier_profile
from avw.physics.humidity import compute_humidity_cloud_fog
from avw.physics.orographic import (
    LTOPParams,
    LTOPTransferTable,
    apply_transfer_table_point,
    build_or_load_transfer_table,
    prepare_ltop_grid,
    compute_uplift_sensitivity_cw_array,
)
from avw.physics.precip_vis import run_precip_phase_and_visibility
from avw.physics.pressure_apparent import compute_pressure_and_apparent, station_pressure_hypsometric
from avw.physics.radiation_uv import compute_radiation_and_uv
from avw.physics.soil_snow import SoilSnowParams, SoilSnowState, make_initial_state, run_soil_snow_series
from avw.physics.temperature import SEBParams, simulate_temperature_series
from avw.physics.upstream import reconstruct_upstream_from_surface
from avw.physics.wind import WindParams, downscale_wind_point, extract_point_terrain


@dataclass
class PointDailyBacktest:
    """20-year local-day summary series and hourly snow/wind diagnostics for one point."""

    point_id: str
    lat: float
    lon: float
    elevation_m: float
    utc_offset_seconds: int
    years: tuple[int, int]
    # Daily arrays aligned by `dates` (YYYY-MM-DD strings)
    dates: list[str]
    year_num: NDArray[np.int32]
    month_num: NDArray[np.int32]
    doy_num: NDArray[np.int32]        # 1..366
    t_max_c: NDArray[np.float64]
    t_min_c: NDArray[np.float64]
    foehn_max: NDArray[np.float64]
    precip_mm: NDArray[np.float64]
    snowfall_cm: NDArray[np.float64]
    snow_we_mm: NDArray[np.float64]
    snow_lying_0900: NDArray[np.bool_]   # snow_depth_cm >= 1.0 at 09:00 local
    sunshine_hours: NDArray[np.float64]
    wind_mean_ms: NDArray[np.float64]
    driver_wind_mean_ms: NDArray[np.float64]
    gust_max_ms: NDArray[np.float64]
    # Contiguous snow-cover episode durations (hours with snow_depth_cm >= 0.5)
    snow_episode_hours: list[int]


def check_calibration_bounds(calibration_params: dict[str, Any]) -> None:
    """Verify every structural parameter in calibration.yml stays inside [min, max]."""
    violations: list[str] = []
    for name, spec in sorted(calibration_params.items()):
        val = float(spec["value"])
        lo = float(spec["min"])
        hi = float(spec["max"])
        if not (lo - 1e-9 <= val <= hi + 1e-9):
            violations.append(f"{name}={val} outside allowed window [{lo}, {hi}]")
    if violations:
        raise ValueError("Calibration parameter bound violation(s): " + "; ".join(violations))


def _extract_snow_episodes(snow_depth_cm: NDArray[np.float64], threshold_cm: float = 0.5) -> list[int]:
    """Return list of durations (in hours) of contiguous snow-cover episodes."""
    episodes: list[int] = []
    run_len = 0
    for val in (snow_depth_cm >= threshold_cm).tolist():
        if val:
            run_len += 1
        elif run_len > 0:
            episodes.append(run_len)
            run_len = 0
    if run_len > 0:
        episodes.append(run_len)
    return episodes


def _run_reanalysis_physics_chunk(
    point_id: str,
    lat_deg: float,
    lon_deg: float,
    point_terrain: dict[str, float | np.ndarray],
    barrier_profile: UpwindBarrierProfile,
    transfer_table: LTOPTransferTable,
    era5_point_ds: xr.Dataset,
    soil_state_in: SoilSnowState | None,
    h_ref_m: float,
    seb_params: SEBParams,
    foehn_params: FoehnParams,
    wind_params: WindParams,
    soil_params: SoilSnowParams,
) -> tuple[dict[str, NDArray[np.float64]], SoilSnowState]:
    """Run Phase 3 Modules A-J on one hourly ERA5 chunk (e.g. one calendar year)."""
    ts = era5_point_ds["time_unix"].to_numpy().astype(np.int64)
    nt = ts.size
    elev = float(point_terrain["dem_m"])

    def _arr(name: str, default: float) -> NDArray[np.float64]:
        if name not in era5_point_ds:
            return np.full(nt, default, dtype=np.float64)
        raw = era5_point_ds[name].to_numpy().astype(np.float64)
        # Forward/backward fill tiny gaps if ERA5 ever has a single missing hour
        if np.any(~np.isfinite(raw)):
            s = pd.Series(raw).ffill().bfill().fillna(default)
            return s.to_numpy(dtype=np.float64)
        return raw

    t2 = _arr("temp_2m", 283.15)
    rh = np.clip(_arr("rh_2m", 0.80), 0.05, 1.0)
    mslp = _arr("pressure_msl", 101325.0)
    u10 = _arr("u10", 5.0)
    v10 = _arr("v10", 0.0)
    drv_wspd = np.hypot(u10, v10)
    gust_drv = _arr("wind_gust_10m", 7.0)
    cld = np.clip(_arr("cloud_total", 0.55), 0.0, 1.0)
    cl = np.clip(_arr("cloud_low", 0.40), 0.0, 1.0)
    cm = np.clip(_arr("cloud_mid", 0.30), 0.0, 1.0)
    ch = np.clip(_arr("cloud_high", 0.25), 0.0, 1.0)
    p_amb = np.maximum(0.0, _arr("precip", 0.0))
    sw_drv = np.maximum(0.0, _arr("shortwave_rad", 0.0))

    # Module A reconstructed cleanly from ERA5 surface fields
    upstream = reconstruct_upstream_from_surface(
        time_unix=ts,
        temp_2m_k=t2,
        rh_2m=rh,
        pressure_msl_pa=mslp,
        u10_ms=u10,
        v10_ms=v10,
        freezing_level_m=None,
        h_ref_m=h_ref_m,
    )

    # Module B via cached LTOP transfer table
    c_w = compute_uplift_sensitivity_cw_array(
    upstream.rho_v0, upstream.gamma_m, upstream.lapse_rate_km, upstream.layer_rh, p_amb
)
    p_tot, p_oro = apply_transfer_table_point(
        transfer_table,
        point_id,
        upstream.wind_dir_deg,
        upstream.wind_speed,
        upstream.n_moist,
        c_w,
        p_amb,
    )

    # Module C: Wind & gusts
    w_out = downscale_wind_point(
        driver_u10_ms=u10,
        driver_v10_ms=v10,
        driver_gust_ms=gust_drv,
        shortwave_wm2=sw_drv,
        cloud_total=cld,
        froude=upstream.froude,
        point_terrain=point_terrain,
        lat_deg=lat_deg,
        params=wind_params,
    )

    fetch16 = np.asarray(point_terrain["upwind_fetch_km"], dtype=np.float64)
    pos = np.mod(w_out.wind_dir_deg, 360.0) / 22.5
    s0 = np.floor(pos).astype(np.int32) % 16
    s1 = (s0 + 1) % 16
    ws = pos - np.floor(pos)
    fetch_km = (1.0 - ws) * fetch16[s0] + ws * fetch16[s1]

    p_sfc = station_pressure_hypsometric(mslp, elev, t2, rh)
    e_up = rh * saturation_vapor_pressure(t2)
    q_up = mixing_ratio_from_vapor_pressure(e_up, mslp)

    if soil_state_in is None:
        t_init = float(np.mean(t2[: min(48, nt)])) - 0.0062 * max(0.0, elev - 2.0)
        soil_state = make_initial_state(t_init, float(point_terrain["soil_moisture_init"]))
    else:
        soil_state = soil_state_in

    rad_pre = compute_radiation_and_uv(ts, lat_deg, lon_deg, elev, cld, cl, cm, ch)

    def _pass(snow_d: NDArray[np.float64] | None, sm_in: NDArray[np.float64] | None, t_deep_in: NDArray[np.float64] | None):
        t_o = simulate_temperature_series(
            time_unix=ts,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            point_terrain=point_terrain,
            temp_2m_up_k=t2,
            rh_ref=rh,
            pressure_sfc_pa=p_sfc,
            wind_10m_ms=w_out.wind_speed_ms,
            wind_dir_deg=w_out.wind_dir_deg,
            cloud_total=cld,
            driver_shortwave_wm2=sw_drv,
            cloud_low=cl,
            cloud_mid=cm,
            cloud_high=ch,
            fallback_lapse_km=upstream.lapse_rate_km,
            snow_depth_m=snow_d,
            soil_moisture=sm_in,
            deep_soil_temp_k=t_deep_in,
            params=seb_params,
        )
        f_o = compute_foehn_parcel(
            t2, rh, mslp, t_o.temp_k, p_sfc,
            upstream.wind_speed, upstream.wind_dir_deg, upstream.froude,
            barrier_profile, p_oro_city_mmh=p_oro, ambient_precip_mmh=p_amb,
            params=foehn_params,
        )
        h_o = compute_humidity_cloud_fog(
            f_o.temp_k, p_sfc, q_up, f_o.delta_q_kgkg, f_o.foehn_index,
            p_oro, p_tot, t_o.latent_flux_wm2, t_o.net_radiation_wm2, rad_pre.ghi_wm2,
            w_out.wind_speed_ms, fetch_km, float(point_terrain["tpi_15km"]),
            cld, cl, cm, ch,
        )
        g_o = run_precip_phase_and_visibility(
            p_tot, f_o.temp_k, h_o.rh, p_sfc, upstream.freezing_level_m,
            elev, w_out.wind_speed_ms, h_o.fog_lwc_gm3,
        )
        s_o = run_soil_snow_series(
            initial_state=soil_state,
            temp_air_k=f_o.temp_k,
            rh=h_o.rh,
            pressure_sfc_pa=p_sfc,
            wind_10m_ms=w_out.wind_speed_ms,
            shortwave_wm2=rad_pre.ghi_wm2,
            cloud_total=h_o.cloud_total,
            rain_mm=g_o.rain_mm,
            snow_we_mm=g_o.snow_we_mm,
            slr=g_o.slr,
            albedo_bare=float(point_terrain["albedo"]),
            z0_bare_m=float(point_terrain["z0_m"]),
            sky_view_factor=float(point_terrain["sky_view_factor"]),
            params=soil_params,
        )
        return t_o, f_o, h_o, g_o, s_o

    # Pass 1 (with evolving deep soil inside SEB), then two-way snow & soil-moisture pass
    t_out, f_out, h_out, g_out, s_out = _pass(None, None, None)
    if float(np.max(s_out.snow_depth_m)) > 0.005:
        t_out, f_out, h_out, g_out, s_out = _pass(s_out.snow_depth_m, s_out.soil_moisture, s_out.t_soil_deep_k)

    # Final Module J radiation & sunshine using downscaled cloud layers and snow depth
    rad_out = compute_radiation_and_uv(
        ts, lat_deg, lon_deg, elev,
        h_out.cloud_total, h_out.cloud_low, h_out.cloud_mid, h_out.cloud_high,
        snow_depth_m=s_out.snow_depth_m,
    )
    _ = compute_pressure_and_apparent(mslp, elev, f_out.temp_k, h_out.rh, w_out.wind_speed_ms)

    hourly = {
        "time_unix": ts.astype(np.float64),
        "temp_c": f_out.temp_k - T_FREEZE,
        "foehn_index": f_out.foehn_index,
        "precip_mm": p_tot,
        "snowfall_cm": g_out.snowfall_cm,
        "snow_we_mm": g_out.snow_we_mm,
        "snow_depth_cm": s_out.snow_depth_cm,
        "sunshine_frac": rad_out.sunshine_frac,
        "wind_ms": w_out.wind_speed_ms,
        "driver_wind_ms": drv_wspd,
        "gust_ms": w_out.gust_ms,
    }
    return hourly, s_out.final_state


def _aggregate_local_daily(
    point_id: str,
    lat: float,
    lon: float,
    elevation_m: float,
    utc_offset_seconds: int,
    start_year: int,
    end_year: int,
    hourly: dict[str, NDArray[np.float64]],
) -> PointDailyBacktest:
    """Aggregate multi-year hourly series into local-day backtest arrays."""
    ts = hourly["time_unix"].astype(np.int64)
    local_ts = ts + int(utc_offset_seconds)
    # Vectorized local calendar breakdown via numpy datetime64
    dt_sec = local_ts.astype("datetime64[s]")
    dt_day = dt_sec.astype("datetime64[D]")
    dt_yr = dt_day.astype("datetime64[Y]")
    dt_mo = dt_day.astype("datetime64[M]")

    years_h = dt_yr.astype(np.int64) + 1970
    months_h = (dt_mo.astype(np.int64) % 12) + 1
    doys_h = (dt_day - dt_yr.astype("datetime64[D]")).astype(np.int64) + 1
    hours_local = ((local_ts % 86400) // 3600).astype(np.int32)

    # Group contiguous runs by local day integer
    day_int = dt_day.astype(np.int64)
    unique_days, starts, counts = np.unique(day_int, return_index=True, return_counts=True)

    dates: list[str] = []
    yr_l, mo_l, doy_l = [], [], []
    tmax_l, tmin_l, foehn_l = [], [], []
    p_l, sc_l, swe_l, lying_l = [], [], [], []
    sun_l, w_l, dw_l, g_l = [], [], [], []

    temp_c = hourly["temp_c"]
    foehn = hourly["foehn_index"]
    precip = hourly["precip_mm"]
    snow_cm = hourly["snowfall_cm"]
    snow_we = hourly["snow_we_mm"]
    snow_depth = hourly["snow_depth_cm"]
    sun = hourly["sunshine_frac"]
    wind = hourly["wind_ms"]
    dwind = hourly["driver_wind_ms"]
    gust = hourly["gust_ms"]

    for d_val, s_idx, cnt in zip(unique_days.tolist(), starts.tolist(), counts.tolist()):
        if cnt < 20:
            continue  # drop partial boundary day (e.g. Dec 31 prior to start_year)
        yr = int(years_h[s_idx])
        if yr < start_year or yr > end_year:
            continue
        e_idx = s_idx + cnt
        sl = slice(s_idx, e_idx)

        dates.append(str(np.datetime64(d_val, "D")))
        yr_l.append(yr)
        mo_l.append(int(months_h[s_idx]))
        doy_l.append(int(doys_h[s_idx]))
        tmax_l.append(float(np.max(temp_c[sl])))
        tmin_l.append(float(np.min(temp_c[sl])))
        foehn_l.append(float(np.max(foehn[sl])))
        p_l.append(float(np.sum(precip[sl])))
        sc_l.append(float(np.sum(snow_cm[sl])))
        swe_l.append(float(np.sum(snow_we[sl])))

        # Snow lying >= 1 cm at 09:00 local time
        h9 = np.flatnonzero(hours_local[sl] == 9)
        lying = bool(h9.size > 0 and float(snow_depth[s_idx + int(h9[0])]) >= 1.0)
        lying_l.append(lying)

        sun_l.append(float(np.sum(sun[sl])))
        w_l.append(float(np.mean(wind[sl])))
        dw_l.append(float(np.mean(dwind[sl])))
        g_l.append(float(np.max(gust[sl])))

    episodes = _extract_snow_episodes(snow_depth, threshold_cm=0.5)

    return PointDailyBacktest(
        point_id=point_id,
        lat=lat,
        lon=lon,
        elevation_m=elevation_m,
        utc_offset_seconds=utc_offset_seconds,
        years=(start_year, end_year),
        dates=dates,
        year_num=np.array(yr_l, dtype=np.int32),
        month_num=np.array(mo_l, dtype=np.int32),
        doy_num=np.array(doy_l, dtype=np.int32),
        t_max_c=np.array(tmax_l, dtype=np.float64),
        t_min_c=np.array(tmin_l, dtype=np.float64),
        foehn_max=np.array(foehn_l, dtype=np.float64),
        precip_mm=np.array(p_l, dtype=np.float64),
        snowfall_cm=np.array(sc_l, dtype=np.float64),
        snow_we_mm=np.array(swe_l, dtype=np.float64),
        snow_lying_0900=np.array(lying_l, dtype=bool),
        sunshine_hours=np.array(sun_l, dtype=np.float64),
        wind_mean_ms=np.array(w_l, dtype=np.float64),
        driver_wind_mean_ms=np.array(dw_l, dtype=np.float64),
        gust_max_ms=np.array(g_l, dtype=np.float64),
        snow_episode_hours=episodes,
    )


def run_reanalysis_backtest(
    provider: DriverProvider,
    terrain: dict[str, np.ndarray],
    terrain_sha256: str,
    frame,
    cities_cfg: list[dict[str, Any]],
    calibration_params: dict[str, Any],
    start_year: int = 2005,
    end_year: int = 2024,
    cache_dir: str | Path = ".cache/physics",
    pace_seconds_on_miss: float = 9.0,
    include_windward_test: bool = True,
) -> dict[str, PointDailyBacktest]:
    """Run year-chunked ERA5 reanalysis backtest for all cities + windward test point."""
    check_calibration_bounds(calibration_params)

    h_ref_m = float(calibration_params["coastal_range_crest_height_m"]["value"])
    seb_params = SEBParams(
        thermal_inertia_scale=float(calibration_params["thermal_inertia_scale"]["value"]),
        fetch_time_scale_s=float(calibration_params["fetch_time_scale_s"]["value"]),
    )
    foehn_params = FoehnParams(
        foehn_mixing_efficiency=float(calibration_params["foehn_mixing_efficiency"]["value"]),
    )
    ltop_params = LTOPParams()
    wind_params = WindParams()
    soil_params = SoilSnowParams()

    land_mask = terrain["land_mask"].astype(bool)
    dem_m = terrain["dem_m"]
    lat_2d, lon_2d = terrain["lat"], terrain["lon"]

    # Build point list: every configured city + windward-coast test point due west of Valia
    point_meta: dict[str, dict[str, Any]] = {}
    sample_points: list[SamplePoint] = []
    city_indices: dict[str, tuple[int, int]] = {}

    for c in cities_cfg:
        cid = str(c["id"])
        u, v = c["mapUV"]
        iy, ix = frame.uv_to_index(float(u), float(v))
        lat_c, lon_c = float(lat_2d[iy, ix]), float(lon_2d[iy, ix])
        city_indices[cid] = (iy, ix)
        point_meta[cid] = {
            "iy": iy,
            "ix": ix,
            "lat": lat_c,
            "lon": lon_c,
            "utc_offset": int(c["utcOffsetSeconds"]),
            "pt_terrain": extract_point_terrain(terrain, iy, ix),
            "barrier": compute_upwind_barrier_profile(dem_m, land_mask, iy, ix, grid_spacing_km=frame.grid_spacing_km),
        }
        sample_points.append(SamplePoint(cid, round(lat_c, 5), round(lon_c, 5), "city"))

    if include_windward_test and "valia" in point_meta:
        viy = int(point_meta["valia"]["iy"])
        wc_cols = np.flatnonzero(terrain["west_coast_mask"][viy])
        if wc_cols.size > 0:
            w_iy = viy
            w_ix = int(wc_cols[0]) + 15  # 15 km inland on Lila's windward slope
            w_lat, w_lon = float(lat_2d[w_iy, w_ix]), float(lon_2d[w_iy, w_ix])
            city_indices["windward_test"] = (w_iy, w_ix)
            point_meta["windward_test"] = {
                "iy": w_iy,
                "ix": w_ix,
                "lat": w_lat,
                "lon": w_lon,
                "utc_offset": int(point_meta["valia"]["utc_offset"]),
                "pt_terrain": extract_point_terrain(terrain, w_iy, w_ix),
                "barrier": compute_upwind_barrier_profile(dem_m, land_mask, w_iy, w_ix, grid_spacing_km=frame.grid_spacing_km),
            }
            sample_points.append(SamplePoint("windward_test", round(w_lat, 5), round(w_lon, 5), "city"))

    prep = prepare_ltop_grid(dem_m, grid_spacing_km=frame.grid_spacing_km, params=ltop_params)
    transfer_table = build_or_load_transfer_table(
        prep, city_indices, terrain_sha256=terrain_sha256, h_ref_m=h_ref_m, cache_dir=cache_dir, params=ltop_params
    )

    # Accumulate hourly arrays across year chunks while carrying SoilSnowState year-to-year
    accum: dict[str, dict[str, list[NDArray[np.float64]]]] = {pid: {} for pid in point_meta}
    soil_states: dict[str, SoilSnowState | None] = {pid: None for pid in point_meta}

    for yr in range(start_year, end_year + 1):
        prev_misses = getattr(getattr(provider, "http", None), "stats", None)
        misses_before = prev_misses.cache_misses if prev_misses is not None else 0

        era5_yr, _ = provider.fetch_reanalysis(f"{yr}-01-01", f"{yr}-12-31", sample_points)

        misses_after = prev_misses.cache_misses if prev_misses is not None else 0
        was_uncached = misses_after > misses_before
        print(
            f"[avw.climatology] Year {yr} ({'fetched' if was_uncached else 'cached'})",
            file=sys.stderr,
            flush=True,
        )

        for pid, meta in point_meta.items():
            yr_hourly, next_state = _run_reanalysis_physics_chunk(
                point_id=pid,
                lat_deg=float(meta["lat"]),
                lon_deg=float(meta["lon"]),
                point_terrain=meta["pt_terrain"],
                barrier_profile=meta["barrier"],
                transfer_table=transfer_table,
                era5_point_ds=era5_yr.sel(point=pid),
                soil_state_in=soil_states[pid],
                h_ref_m=h_ref_m,
                seb_params=seb_params,
                foehn_params=foehn_params,
                wind_params=wind_params,
                soil_params=soil_params,
            )
            soil_states[pid] = next_state
            for k, arr in yr_hourly.items():
                accum[pid].setdefault(k, []).append(arr)

        # Polite pacing on uncached ERA5 downloads to avoid HTTP 429 on 600 calls/min tier
        if was_uncached and yr < end_year and pace_seconds_on_miss > 0.0:
            time.sleep(pace_seconds_on_miss)

    results: dict[str, PointDailyBacktest] = {}
    for pid, meta in point_meta.items():
        merged = {k: np.concatenate(chunks, axis=0) for k, chunks in accum[pid].items()}
        results[pid] = _aggregate_local_daily(
            point_id=pid,
            lat=float(meta["lat"]),
            lon=float(meta["lon"]),
            elevation_m=float(meta["pt_terrain"]["dem_m"]),
            utc_offset_seconds=int(meta["utc_offset"]),
            start_year=start_year,
            end_year=end_year,
            hourly=merged,
        )

    return results


def build_daily_climatology_json(
    bt: PointDailyBacktest,
    half_window_days: int = 7,
) -> dict[str, Any]:
    """Build Schema 1 366-entry daily climatology dictionary using a circular +/-7d window."""
    doys = bt.doy_num
    daily_entries: list[dict[str, Any]] = []

    for doy in range(1, 367):
        # Circular distance on the 366-day annual ring
        diff = np.abs(doys - doy)
        circ_dist = np.minimum(diff, 366 - diff)
        mask = circ_dist <= half_window_days

        tmax_w = bt.t_max_c[mask]
        tmin_w = bt.t_min_c[mask]
        p_w = bt.precip_mm[mask]
        snow_w = (bt.snowfall_cm[mask] >= 0.1) | (bt.snow_we_mm[mask] >= 0.2)

        tmax_p10 = round(float(np.percentile(tmax_w, 10)), 1)
        tmax_p90 = round(float(np.percentile(tmax_w, 90)), 1)
        tmin_p10 = round(float(np.percentile(tmin_w, 10)), 1)
        tmin_p90 = round(float(np.percentile(tmin_w, 90)), 1)

        daily_entries.append(
            {
                "doy": doy,
                "tMaxMeanC": round(float(np.mean(tmax_w)), 1),
                "tMaxP10C": min(tmax_p10, tmax_p90),
                "tMaxP90C": max(tmax_p10, tmax_p90),
                "tMinMeanC": round(float(np.mean(tmin_w)), 1),
                "tMinP10C": min(tmin_p10, tmin_p90),
                "tMinP90C": max(tmin_p10, tmin_p90),
                "precipMeanMm": round(max(0.0, float(np.mean(p_w))), 2),
                "snowDayProbPct": int(min(100, max(0, round(100.0 * float(np.mean(snow_w)))))),
            }
        )

    return {
        "schema": 1,
        "cityId": bt.point_id,
        "years": [int(bt.years[0]), int(bt.years[1])],
        "daily": daily_entries,
    }


def write_and_validate_climatology(
    clim_obj: dict[str, Any],
    output_path: str | Path,
    schema_path: str | Path = "schemas/climatology.schema.json",
) -> Path:
    """Validate a climatology JSON against Schema 1 and write it deterministically."""
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    errs = list(validator.iter_errors(clim_obj))
    if errs:
        msgs = "; ".join(f"{'.'.join(str(p) for p in e.path)}: {e.message}" for e in errs[:5])
        raise ValueError(f"Climatology schema validation failed: {msgs}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(dump_canonical_json_bytes(clim_obj))
    return out
