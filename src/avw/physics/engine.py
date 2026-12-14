"""Unified Phase 3 Physics Engine (Modules A-M) for all configured Avirian cities.

Orchestrates:
  - Module A: Upstream synoptic state from the 400 km upwind probe
  - Module B: Hourly 2-D Smith & Barstad LTOP on the 1 km DEM + cached city transfer table
  - Module H: Stateless 21-day soil/snow spin-up per city
  - Modules C-J: Deterministic hourly city physics (with two-way snow-cover feedback)
  - Module K: Pristine marine air quality + revised EEA EAQI
  - Module L: Vectorized all-member ensemble physics (C-I) + P10/P90 & precip probability
  - Module M: Deterministic ConditionCode priority classification
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from avw.airquality.model import AirQualityOutput, compute_air_quality
from avw.drivers.base import DriverBundle
from avw.geo import GeoFrame
from avw.physics.condition import classify_hourly_condition
from avw.physics.constants import (
    T_FREEZE,
    mixing_ratio_from_vapor_pressure,
    saturation_vapor_pressure,
)
from avw.physics.foehn import FoehnParams, compute_foehn_parcel, compute_upwind_barrier_profile
from avw.physics.humidity import compute_humidity_cloud_fog
from avw.physics.orographic import (
    LTOPParams,
    build_or_load_transfer_table,
    prepare_ltop_grid,
    run_orographic_precip_hourly,
)
from avw.physics.precip_vis import run_precip_phase_and_visibility
from avw.physics.pressure_apparent import compute_pressure_and_apparent, station_pressure_hypsometric
from avw.physics.radiation_uv import compute_radiation_and_uv
from avw.physics.soil_snow import SoilSnowParams, run_soil_snow_series, spinup_soil_snow_from_history
from avw.physics.temperature import SEBParams, simulate_temperature_series
from avw.physics.uncertainty import EnsembleCityOutput, run_city_ensemble_physics
from avw.physics.upstream import UpstreamState, compute_upstream_state
from avw.physics.wind import WindParams, downscale_wind_point, extract_point_terrain


@dataclass(frozen=True)
class CitySimulation:
    """Complete Phase 3 hourly physics output for one city (ready for Phase 4 packaging)."""

    city_cfg: dict[str, Any]
    lat: float
    lon: float
    elevation_m: float
    iy: int
    ix: int
    time_unix: NDArray[np.int64]
    # Core hourly physical fields
    temp_c: NDArray[np.float64]
    apparent_c: NDArray[np.float64]
    dew_c: NDArray[np.float64]
    rh_pct: NDArray[np.float64]
    msl_hpa: NDArray[np.float64]
    station_hpa: NDArray[np.float64]
    msl_trend_3h_hpa: NDArray[np.float64]
    wind_ms: NDArray[np.float64]
    gust_ms: NDArray[np.float64]
    wind_dir_deg: NDArray[np.float64]
    cloud_pct: NDArray[np.float64]
    cloud_low_pct: NDArray[np.float64]
    cloud_mid_pct: NDArray[np.float64]
    cloud_high_pct: NDArray[np.float64]
    precip_mm: NDArray[np.float64]
    rain_mm: NDArray[np.float64]
    snow_we_mm: NDArray[np.float64]
    snowfall_cm: NDArray[np.float64]
    precip_type: NDArray[np.object_]
    snow_depth_cm: NDArray[np.float64]
    visibility_m: NDArray[np.float64]
    uv_index: NDArray[np.float64]
    ghi_wm2: NDArray[np.float64]
    sunshine_frac: NDArray[np.float64]
    freezing_level_m: NDArray[np.float64]
    cape_jkg: NDArray[np.float64]
    foehn_index: NDArray[np.float64]
    condition: NDArray[np.object_]
    is_day: NDArray[np.bool_]
    # Module K & Module L outputs
    air_quality: AirQualityOutput
    ensemble: EnsembleCityOutput


@dataclass(frozen=True)
class SimulationResult:
    """Outputs of a complete Phase 3 run across Avirian."""

    issued_at_utc: int
    upstream: UpstreamState
    cities: dict[str, CitySimulation]
    compute_seconds: float


def run_phase3_simulation(
    terrain: dict[str, np.ndarray],
    terrain_sha256: str,
    frame: GeoFrame,
    driver_bundle: DriverBundle,
    cities_cfg: list[dict[str, Any]],
    calibration_params: dict[str, Any],
    cache_dir: str = ".cache/physics",
) -> SimulationResult:
    """Execute full Phase 3 physics (Modules A-M) deterministically for all cities."""
    t_start = time.perf_counter()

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
    lat_2d = terrain["lat"]
    lon_2d = terrain["lon"]

    # Module A: Upstream synoptic state from the 400 km upwind probe
    upstream = compute_upstream_state(driver_bundle.upwind_probe_ds, h_ref_m=h_ref_m)
    time_unix = upstream.time_unix

    # Module B: Prepare 1 km FFT grid, run full 2-D hourly LTOP, and load/build city transfer table
    prep = prepare_ltop_grid(dem_m, grid_spacing_km=frame.grid_spacing_km, params=ltop_params)
    city_indices: dict[str, tuple[int, int]] = {}
    for city in cities_cfg:
        u, v = city["mapUV"]
        city_indices[str(city["id"])] = frame.uv_to_index(float(u), float(v))

    transfer_table = build_or_load_transfer_table(
        prep, city_indices, terrain_sha256=terrain_sha256, h_ref_m=h_ref_m, cache_dir=cache_dir, params=ltop_params
    )

    # Synoptic baseline precipitation averaged over the island centre of the 5x5 grid
    grid_p = driver_bundle.grid_ds["precip"].to_numpy().astype(np.float64)
    ny_g, nx_g = grid_p.shape[1], grid_p.shape[2]
    amb_island = np.nan_to_num(grid_p[:, ny_g // 2, nx_g // 2], nan=0.0)
    p2d_mmh = run_orographic_precip_hourly(prep, land_mask, upstream, amb_island, params=ltop_params)

    # Shared upwind probe surface & sounding arrays
    probe_ds = driver_bundle.upwind_probe_ds
    t_up_sfc = probe_ds["temp_2m"].to_numpy().astype(np.float64)
    rh_up_sfc = np.clip(probe_ds["rh_2m"].to_numpy().astype(np.float64), 0.05, 1.0)
    p_up_sfc = probe_ds["pressure_msl"].to_numpy().astype(np.float64)
    pl_z = probe_ds["pl_geopotential_m"].to_numpy().astype(np.float64)
    pl_t = probe_ds["pl_temp"].to_numpy().astype(np.float64)
    e_up = rh_up_sfc * saturation_vapor_pressure(t_up_sfc)
    q_up = mixing_ratio_from_vapor_pressure(e_up, p_up_sfc)

    city_sims: dict[str, CitySimulation] = {}

    for city in cities_cfg:
        cid = str(city["id"])
        iy, ix = city_indices[cid]
        lat_deg = float(lat_2d[iy, ix])
        lon_deg = float(lon_2d[iy, ix])
        pt = extract_point_terrain(terrain, iy, ix)
        elev = float(pt["dem_m"])
        barrier = compute_upwind_barrier_profile(dem_m, land_mask, iy, ix, grid_spacing_km=frame.grid_spacing_km)

        drv = driver_bundle.cities_ds.sel(city=cid)
        amb_city = np.maximum(0.0, np.nan_to_num(drv["precip"].to_numpy().astype(np.float64), nan=0.0))
        # Deterministic city precip comes directly from the full 2-D LTOP grid;
        # signed orographic anomaly is (p_2d - ambient_synoptic) for foehn & cloud physics.
        p_tot = np.maximum(0.0, p2d_mmh[:, iy, ix].astype(np.float64))
        p_oro = p_tot - amb_island

        u10_drv = drv["u10"].to_numpy().astype(np.float64)
        v10_drv = drv["v10"].to_numpy().astype(np.float64)
        gust_drv = drv["wind_gust_10m"].to_numpy().astype(np.float64)
        sw_drv = np.maximum(0.0, np.nan_to_num(drv["shortwave_rad"].to_numpy().astype(np.float64), nan=0.0))
        cld_drv = np.clip(np.nan_to_num(drv["cloud_total"].to_numpy().astype(np.float64), nan=0.5), 0.0, 1.0)
        cl_drv = np.clip(np.nan_to_num(drv["cloud_low"].to_numpy().astype(np.float64), nan=cld_drv * 0.6), 0.0, 1.0)
        cm_drv = np.clip(np.nan_to_num(drv["cloud_mid"].to_numpy().astype(np.float64), nan=cld_drv * 0.4), 0.0, 1.0)
        ch_drv = np.clip(np.nan_to_num(drv["cloud_high"].to_numpy().astype(np.float64), nan=cld_drv * 0.3), 0.0, 1.0)
        mslp = drv["pressure_msl"].to_numpy().astype(np.float64)
        pbl_drv = drv["pbl_height_m"].to_numpy().astype(np.float64) if "pbl_height_m" in drv else None
        cape_drv = np.maximum(0.0, np.nan_to_num(drv["cape"].to_numpy().astype(np.float64), nan=0.0))
        showers_drv = np.maximum(0.0, np.nan_to_num(drv["showers"].to_numpy().astype(np.float64), nan=0.0)) if "showers" in drv else None

        # Module C: Wind & gusts
        w_out = downscale_wind_point(
            driver_u10_ms=u10_drv,
            driver_v10_ms=v10_drv,
            driver_gust_ms=gust_drv,
            shortwave_wm2=sw_drv,
            cloud_total=cld_drv,
            froude=upstream.froude,
            point_terrain=pt,
            pbl_height_m=pbl_drv,
            cape_jkg=cape_drv,
            lat_deg=lat_deg,
            params=wind_params,
        )

        # Upwind land fetch for this city's wind direction
        fetch16 = np.asarray(pt["upwind_fetch_km"], dtype=np.float64)
        pos = np.mod(w_out.wind_dir_deg, 360.0) / 22.5
        s0 = np.floor(pos).astype(np.int32) % 16
        s1 = (s0 + 1) % 16
        ws = pos - np.floor(pos)
        fetch_km = (1.0 - ws) * fetch16[s0] + ws * fetch16[s1]

        # Module H spin-up: 21-day stateless history prior to -48 h
        spin_ds = driver_bundle.spinup_cities_ds.sel(city=cid)
        # Scale spin-up precip by mean rain-shadow ratio if synoptic baseline > 1 mm
        p_scale = float(np.clip(np.sum(p_tot) / max(np.sum(amb_city), 1.0), 0.4, 2.2)) if np.sum(amb_city) > 1.0 else 0.85
        spin_state = spinup_soil_snow_from_history(
            spinup_time_unix=spin_ds["time_unix"].to_numpy().astype(np.int64),
            stop_before_unix=int(time_unix[0]),
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            point_terrain=pt,
            temp_2m_k=spin_ds["temp_2m"].to_numpy().astype(np.float64),
            rh_2m=spin_ds["rh_2m"].to_numpy().astype(np.float64),
            pressure_msl_pa=spin_ds["pressure_msl"].to_numpy().astype(np.float64),
            wind_speed_10m_ms=spin_ds["wind_speed_10m"].to_numpy().astype(np.float64),
            cloud_total=spin_ds["cloud_total"].to_numpy().astype(np.float64),
            precip_mmh=spin_ds["precip"].to_numpy().astype(np.float64),
            shortwave_wm2=spin_ds["shortwave_rad"].to_numpy().astype(np.float64),
            precip_scale_factor=p_scale,
            params=soil_params,
        )

        p_sfc_init = station_pressure_hypsometric(mslp, elev, t_up_sfc, rh_up_sfc)
        rad_pre = compute_radiation_and_uv(time_unix, lat_deg, lon_deg, elev, cld_drv, cl_drv, cm_drv, ch_drv)

        def _run_defgh(
            snow_d_in: NDArray[np.float64] | None,
            soil_m_in: NDArray[np.float64] | None,
            t_deep_in: NDArray[np.float64],
        ):
            t_o = simulate_temperature_series(
                time_unix=time_unix,
                lat_deg=lat_deg,
                lon_deg=lon_deg,
                point_terrain=pt,
                temp_2m_up_k=t_up_sfc,
                rh_ref=rh_up_sfc,
                pressure_sfc_pa=p_sfc_init,
                wind_10m_ms=w_out.wind_speed_ms,
                wind_dir_deg=w_out.wind_dir_deg,
                cloud_total=cld_drv,
                driver_shortwave_wm2=sw_drv,
                cloud_low=cl_drv,
                cloud_mid=cm_drv,
                cloud_high=ch_drv,
                pl_geopotential_m=pl_z,
                pl_temp_k=pl_t,
                fallback_lapse_km=upstream.lapse_rate_km,
                snow_depth_m=snow_d_in,
                soil_moisture=soil_m_in,
                deep_soil_temp_k=t_deep_in,
                params=seb_params,
            )
            f_o = compute_foehn_parcel(
                t_up_sfc, rh_up_sfc, p_up_sfc, t_o.temp_k, p_sfc_init,
                upstream.wind_speed, upstream.wind_dir_deg, upstream.froude, barrier,
                p_oro_city_mmh=p_oro, ambient_precip_mmh=amb_city, params=foehn_params,
            )
            h_o = compute_humidity_cloud_fog(
                f_o.temp_k, p_sfc_init, q_up, f_o.delta_q_kgkg, f_o.foehn_index,
                p_oro, p_tot, t_o.latent_flux_wm2, t_o.net_radiation_wm2, rad_pre.ghi_wm2,
                w_out.wind_speed_ms, fetch_km, float(pt["tpi_15km"]),
                cld_drv, cl_drv, cm_drv, ch_drv, pbl_drv,
            )
            g_o = run_precip_phase_and_visibility(
                p_tot, f_o.temp_k, h_o.rh, p_sfc_init, upstream.freezing_level_m,
                elev, w_out.wind_speed_ms, h_o.fog_lwc_gm3, pl_z, pl_t,
            )
            s_o = run_soil_snow_series(
                initial_state=spin_state,
                temp_air_k=f_o.temp_k,
                rh=h_o.rh,
                pressure_sfc_pa=p_sfc_init,
                wind_10m_ms=w_out.wind_speed_ms,
                shortwave_wm2=rad_pre.ghi_wm2,
                cloud_total=h_o.cloud_total,
                rain_mm=g_o.rain_mm,
                snow_we_mm=g_o.snow_we_mm,
                slr=g_o.slr,
                albedo_bare=float(pt["albedo"]),
                z0_bare_m=float(pt["z0_m"]),
                sky_view_factor=float(pt["sky_view_factor"]),
                params=soil_params,
            )
            return t_o, f_o, h_o, g_o, s_o

        init_snow_m = float(spin_state.swe_mm) / max(float(spin_state.snow_density_kgm3), 60.0)
        t_deep_pass1 = np.full(time_unix.size, float(spin_state.t_soil_deep_k), dtype=np.float64)
        snow_pass1 = np.full(time_unix.size, init_snow_m, dtype=np.float64)
        soil_m_pass1 = np.full(time_unix.size, float(spin_state.soil_moisture), dtype=np.float64)

        t_out, f_out, h_out, g_out, soil_out = _run_defgh(snow_pass1, soil_m_pass1, t_deep_pass1)

        # Two-way coupling pass when snowpack is present (> 0.5 cm) so snow albedo/insulation
        # feeds back directly into Module D temperature & SEB
        if float(np.max(soil_out.snow_depth_m)) > 0.005:
            t_out, f_out, h_out, g_out, soil_out = _run_defgh(
                soil_out.snow_depth_m, soil_out.soil_moisture, soil_out.t_soil_deep_k
            )

        # Module I: Final station pressure, 3 h MSLP tendency, apparent temperature
        pi_out = compute_pressure_and_apparent(mslp, elev, f_out.temp_k, h_out.rh, w_out.wind_speed_ms)

        # Module J: Final solar radiation & UV index using downscaled clouds and snow depth
        rad_out = compute_radiation_and_uv(
            time_unix, lat_deg, lon_deg, elev,
            h_out.cloud_total, h_out.cloud_low, h_out.cloud_mid, h_out.cloud_high,
            snow_depth_m=soil_out.snow_depth_m,
        )

        # Module K: Air quality & EEA EAQI
        aq_out = compute_air_quality(
            city_id=cid,
            time_unix=time_unix,
            wind_10m_ms=w_out.wind_speed_ms,
            precip_mmh=p_tot,
            shortwave_wm2=rad_out.ghi_wm2,
            dist_to_coast_km=float(pt["dist_to_coast_km"]),
            is_urban=(float(city.get("urbanRadiusKm", 0.0)) > 0.0),
        )

        # Module M: Deterministic ConditionCode priority table
        cond_codes = classify_hourly_condition(
            cloud_total=h_out.cloud_total,
            precip_mmh=p_tot,
            precip_type=g_out.precip_type,
            snow_we_mmh=g_out.snow_we_mm,
            snowfall_cmh=g_out.snowfall_cm,
            visibility_m=g_out.visibility_m,
            wind_10m_ms=w_out.wind_speed_ms,
            gust_10m_ms=w_out.gust_ms,
            cape_jkg=cape_drv,
            showers_mmh=showers_drv,
        )

        # Module L: All-member ensemble physics & uncertainty
        spread_dict: dict[str, NDArray[np.float64]] = {}
        for sk in ("temp_2m_model_spread", "wind_gust_10m_model_spread", "precip_model_spread"):
            if sk in drv:
                spread_dict[sk] = drv[sk].to_numpy().astype(np.float64)

        ens_out = run_city_ensemble_physics(
            city_id=cid,
            lat_deg=lat_deg,
            lon_deg=lon_deg,
            point_terrain=pt,
            barrier_profile=barrier,
            transfer_table=transfer_table,
            ensemble_city_ds=driver_bundle.ensemble_cities_ds.sel(city=cid),
            det_upstream=upstream,
            det_temp_c=f_out.temp_k - T_FREEZE,
            det_gust_ms=w_out.gust_ms,
            det_precip_mm=p_tot,
            spinup_state=spin_state,
            det_model_spread=spread_dict,
            h_ref_m=h_ref_m,
            wind_params=wind_params,
            seb_params=seb_params,
            foehn_params=foehn_params,
            soil_params=soil_params,
        )

        city_sims[cid] = CitySimulation(
            city_cfg=city,
            lat=lat_deg,
            lon=lon_deg,
            elevation_m=elev,
            iy=iy,
            ix=ix,
            time_unix=time_unix,
            temp_c=f_out.temp_k - T_FREEZE,
            apparent_c=pi_out.apparent_temp_k - T_FREEZE,
            dew_c=h_out.dew_point_k - T_FREEZE,
            rh_pct=h_out.rh * 100.0,
            msl_hpa=pi_out.msl_pa / 100.0,
            station_hpa=pi_out.station_pa / 100.0,
            msl_trend_3h_hpa=pi_out.msl_trend_3h_pa / 100.0,
            wind_ms=w_out.wind_speed_ms,
            gust_ms=w_out.gust_ms,
            wind_dir_deg=w_out.wind_dir_deg,
            cloud_pct=h_out.cloud_total * 100.0,
            cloud_low_pct=h_out.cloud_low * 100.0,
            cloud_mid_pct=h_out.cloud_mid * 100.0,
            cloud_high_pct=h_out.cloud_high * 100.0,
            precip_mm=p_tot,
            rain_mm=g_out.rain_mm,
            snow_we_mm=g_out.snow_we_mm,
            snowfall_cm=g_out.snowfall_cm,
            precip_type=g_out.precip_type,
            snow_depth_cm=soil_out.snow_depth_cm,
            visibility_m=g_out.visibility_m,
            uv_index=rad_out.uv_index,
            ghi_wm2=rad_out.ghi_wm2,
            sunshine_frac=rad_out.sunshine_frac,
            freezing_level_m=upstream.freezing_level_m,
            cape_jkg=cape_drv,
            foehn_index=f_out.foehn_index,
            condition=cond_codes,
            is_day=rad_out.solar.is_day,
            air_quality=aq_out,
            ensemble=ens_out,
        )

    return SimulationResult(
        issued_at_utc=driver_bundle.issued_at_utc,
        upstream=upstream,
        cities=city_sims,
        compute_seconds=round(time.perf_counter() - t_start, 2),
    )
