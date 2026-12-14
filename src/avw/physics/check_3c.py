"""CLI diagnostic check for Phase 3C (Modules H, I, J) wired with A-G on live data.

Runs the full stateless 21-day soil/snow spin-up from Open-Meteo archived history,
feeds deep soil temperature & snow depth into Module D, and reports Module H, I,
and J diagnostics for Valia.

Run from the repository root:
    python -m avw.physics.check_3c
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from avw.drivers.open_meteo import OpenMeteoConfig, OpenMeteoProvider
from avw.drivers.sampling import build_city_points
from avw.geo import GeoFrame
from avw.physics.constants import T_FREEZE, mixing_ratio_from_vapor_pressure, saturation_vapor_pressure
from avw.physics.foehn import FoehnParams, compute_foehn_parcel, compute_upwind_barrier_profile
from avw.physics.humidity import compute_humidity_cloud_fog
from avw.physics.orographic import (
    LTOPParams,
    apply_transfer_table_point,
    build_or_load_transfer_table,
    compute_uplift_sensitivity_cw,
    prepare_ltop_grid,
)
from avw.physics.precip_vis import run_precip_phase_and_visibility
from avw.physics.pressure_apparent import compute_pressure_and_apparent
from avw.physics.radiation_uv import compute_radiation_and_uv
from avw.physics.soil_snow import run_soil_snow_series, spinup_soil_snow_from_history
from avw.physics.temperature import SEBParams, simulate_temperature_series
from avw.physics.upstream import compute_upstream_state
from avw.physics.wind import downscale_wind_point, extract_point_terrain
from avw.terrain.io import load_verified_terrain


def main() -> None:
    site_cfg = yaml.safe_load(Path("config/site.yml").read_text(encoding="utf-8"))
    cities_cfg = yaml.safe_load(Path("config/cities.yml").read_text(encoding="utf-8"))
    calib_cfg = yaml.safe_load(Path("config/calibration.yml").read_text(encoding="utf-8"))

    terrain = load_verified_terrain("config/site.yml")
    terrain_sha = str(site_cfg["terrain"]["sha256"])
    pcal = calib_cfg["parameters"]
    h_ref_m = float(pcal["coastal_range_crest_height_m"]["value"])

    land_mask = terrain["land_mask"].astype(bool)
    lat_2d, lon_2d = terrain["lat"], terrain["lon"]
    land_bbox = {
        "lat_south": float(lat_2d[land_mask].min()),
        "lat_north": float(lat_2d[land_mask].max()),
        "lon_west": float(lon_2d[land_mask].min()),
        "lon_east": float(lon_2d[land_mask].max()),
    }

    mcfg = site_cfg["map"]
    with Image.open(mcfg["borders_image"]) as im:
        w_px, h_px = im.size
    center_lat = float(pcal["map_center_lat"]["value"])
    center_lon = float(mcfg["center_lon"])
    frame = GeoFrame.from_image_size(
        w_px, h_px, float(mcfg["map_width_km"]), center_lat, center_lon, float(mcfg["grid_spacing_km"])
    )
    city_points = build_city_points(frame, cities_cfg["cities"])

    valia_cfg = cities_cfg["cities"][0]
    viy, vix = frame.uv_to_index(*valia_cfg["mapUV"])
    valia_lat = float(lat_2d[viy, vix])
    valia_lon = float(lon_2d[viy, vix])
    pt = extract_point_terrain(terrain, viy, vix)
    elev = float(pt["dem_m"])

    om_cfg = OpenMeteoConfig.from_site_dict(site_cfg["drivers"])
    provider = OpenMeteoProvider(om_cfg)
    try:
        bundle = provider.fetch_live(datetime.now(timezone.utc), land_bbox, center_lat, center_lon, city_points)
    finally:
        provider.close()

    # Modules A, B, C
    upstream = compute_upstream_state(bundle.upwind_probe_ds, h_ref_m=h_ref_m)
    ltop_params = LTOPParams()
    prep = prepare_ltop_grid(terrain["dem_m"], grid_spacing_km=frame.grid_spacing_km, params=ltop_params)
    table = build_or_load_transfer_table(prep, {"valia": (viy, vix)}, terrain_sha, h_ref_m=h_ref_m, params=ltop_params)

    valia_drv = bundle.cities_ds.sel(city="valia")
    amb_p = np.nan_to_num(valia_drv["precip"].to_numpy().astype(np.float64), nan=0.0)
    c_w = np.array(
        [
            compute_uplift_sensitivity_cw(
                float(upstream.rho_v0[t]),
                float(upstream.gamma_m[t]),
                float(upstream.lapse_rate_km[t]),
                float(upstream.layer_rh[t]),
                float(amb_p[t]),
            )
            for t in range(upstream.time_unix.size)
        ]
    )
    p_tot, p_oro = apply_transfer_table_point(
        table, "valia", upstream.wind_dir_deg, upstream.wind_speed, upstream.n_moist, c_w, amb_p
    )
    w_out = downscale_wind_point(
        driver_u10_ms=valia_drv["u10"].to_numpy().astype(np.float64),
        driver_v10_ms=valia_drv["v10"].to_numpy().astype(np.float64),
        driver_gust_ms=valia_drv["wind_gust_10m"].to_numpy().astype(np.float64),
        shortwave_wm2=valia_drv["shortwave_rad"].to_numpy().astype(np.float64),
        cloud_total=valia_drv["cloud_total"].to_numpy().astype(np.float64),
        froude=upstream.froude,
        point_terrain=pt,
        pbl_height_m=valia_drv["pbl_height_m"].to_numpy().astype(np.float64),
        cape_jkg=valia_drv["cape"].to_numpy().astype(np.float64),
        lat_deg=valia_lat,
    )

    # Module H: Stateless 21-day spin-up before -48 h
    spin_ds = bundle.spinup_cities_ds.sel(city="valia")
    spin_state = spinup_soil_snow_from_history(
        spinup_time_unix=spin_ds["time_unix"].to_numpy().astype(np.int64),
        stop_before_unix=int(upstream.time_unix[0]),
        lat_deg=valia_lat,
        lon_deg=valia_lon,
        point_terrain=pt,
        temp_2m_k=spin_ds["temp_2m"].to_numpy().astype(np.float64),
        rh_2m=spin_ds["rh_2m"].to_numpy().astype(np.float64),
        pressure_msl_pa=spin_ds["pressure_msl"].to_numpy().astype(np.float64),
        wind_speed_10m_ms=spin_ds["wind_speed_10m"].to_numpy().astype(np.float64),
        cloud_total=spin_ds["cloud_total"].to_numpy().astype(np.float64),
        precip_mmh=spin_ds["precip"].to_numpy().astype(np.float64),
        shortwave_wm2=spin_ds["shortwave_rad"].to_numpy().astype(np.float64),
    )

    # Modules D, E, F, G (using deep soil temperature from spin-up)
    mslp = valia_drv["pressure_msl"].to_numpy().astype(np.float64)
    t_up_sfc = bundle.upwind_probe_ds["temp_2m"].to_numpy().astype(np.float64)
    rh_up_sfc = bundle.upwind_probe_ds["rh_2m"].to_numpy().astype(np.float64)
    p_up_sfc = bundle.upwind_probe_ds["pressure_msl"].to_numpy().astype(np.float64)

    # Initial hypsometric station pressure using upwind T
    pi_init = compute_pressure_and_apparent(mslp, elev, t_up_sfc, rh_up_sfc, w_out.wind_speed_ms)
    seb_params = SEBParams(
        thermal_inertia_scale=float(pcal["thermal_inertia_scale"]["value"]),
        fetch_time_scale_s=float(pcal["fetch_time_scale_s"]["value"]),
    )
    t_out = simulate_temperature_series(
        time_unix=upstream.time_unix,
        lat_deg=valia_lat,
        lon_deg=valia_lon,
        point_terrain=pt,
        temp_2m_up_k=t_up_sfc,
        rh_ref=rh_up_sfc,
        pressure_sfc_pa=pi_init.station_pa,
        wind_10m_ms=w_out.wind_speed_ms,
        wind_dir_deg=w_out.wind_dir_deg,
        cloud_total=valia_drv["cloud_total"].to_numpy().astype(np.float64),
        driver_shortwave_wm2=valia_drv["shortwave_rad"].to_numpy().astype(np.float64),
        cloud_low=valia_drv["cloud_low"].to_numpy().astype(np.float64),
        cloud_mid=valia_drv["cloud_mid"].to_numpy().astype(np.float64),
        cloud_high=valia_drv["cloud_high"].to_numpy().astype(np.float64),
        pl_geopotential_m=bundle.upwind_probe_ds["pl_geopotential_m"].to_numpy().astype(np.float64),
        pl_temp_k=bundle.upwind_probe_ds["pl_temp"].to_numpy().astype(np.float64),
        fallback_lapse_km=upstream.lapse_rate_km,
        deep_soil_temp_k=np.full(upstream.time_unix.size, float(spin_state.t_soil_deep_k)),
        params=seb_params,
    )

    barrier = compute_upwind_barrier_profile(terrain["dem_m"], land_mask, viy, vix)
    f_out = compute_foehn_parcel(
        t_up_sfc, rh_up_sfc, p_up_sfc, t_out.temp_k, pi_init.station_pa,
        upstream.wind_speed, upstream.wind_dir_deg, upstream.froude, barrier,
        p_oro_city_mmh=p_oro, ambient_precip_mmh=amb_p,
        params=FoehnParams(float(pcal["foehn_mixing_efficiency"]["value"])),
    )

    e_up = rh_up_sfc * saturation_vapor_pressure(t_up_sfc)
    q_up = mixing_ratio_from_vapor_pressure(e_up, p_up_sfc)
    fetch16 = np.asarray(pt["upwind_fetch_km"], dtype=np.float64)
    pos = np.mod(w_out.wind_dir_deg, 360.0) / 22.5
    s0 = np.floor(pos).astype(np.int32) % 16
    s1 = (s0 + 1) % 16
    fetch_km = (1.0 - (pos - np.floor(pos))) * fetch16[s0] + (pos - np.floor(pos)) * fetch16[s1]

    # Preliminary Module J radiation (snow_depth=0) -> Module F -> Module G -> Module H -> final Module J & I
    rad_pre = compute_radiation_and_uv(
        upstream.time_unix, valia_lat, valia_lon, elev,
        valia_drv["cloud_total"].to_numpy().astype(np.float64),
        valia_drv["cloud_low"].to_numpy().astype(np.float64),
        valia_drv["cloud_mid"].to_numpy().astype(np.float64),
        valia_drv["cloud_high"].to_numpy().astype(np.float64),
    )
    h_out = compute_humidity_cloud_fog(
        f_out.temp_k, pi_init.station_pa, q_up, f_out.delta_q_kgkg, f_out.foehn_index,
        p_oro, p_tot, t_out.latent_flux_wm2, t_out.net_radiation_wm2, rad_pre.ghi_wm2,
        w_out.wind_speed_ms, fetch_km, float(pt["tpi_15km"]),
        valia_drv["cloud_total"].to_numpy().astype(np.float64),
        valia_drv["cloud_low"].to_numpy().astype(np.float64),
        valia_drv["cloud_mid"].to_numpy().astype(np.float64),
        valia_drv["cloud_high"].to_numpy().astype(np.float64),
        valia_drv["pbl_height_m"].to_numpy().astype(np.float64),
    )
    g_out = run_precip_phase_and_visibility(
        p_tot, f_out.temp_k, h_out.rh, pi_init.station_pa, upstream.freezing_level_m,
        elev, w_out.wind_speed_ms, h_out.fog_lwc_gm3,
        bundle.upwind_probe_ds["pl_geopotential_m"].to_numpy().astype(np.float64),
        bundle.upwind_probe_ds["pl_temp"].to_numpy().astype(np.float64),
    )

    # Module H over -48 h .. +240 h starting from spin-up state
    soil_out = run_soil_snow_series(
        initial_state=spin_state,
        temp_air_k=f_out.temp_k,
        rh=h_out.rh,
        pressure_sfc_pa=pi_init.station_pa,
        wind_10m_ms=w_out.wind_speed_ms,
        shortwave_wm2=rad_pre.ghi_wm2,
        cloud_total=h_out.cloud_total,
        rain_mm=g_out.rain_mm,
        snow_we_mm=g_out.snow_we_mm,
        slr=g_out.slr,
        albedo_bare=float(pt["albedo"]),
        z0_bare_m=float(pt["z0_m"]),
        sky_view_factor=float(pt["sky_view_factor"]),
    )

    # Final Module I (using final downscaled temp & RH) and Module J (using final clouds & snow depth)
    pi_out = compute_pressure_and_apparent(mslp, elev, f_out.temp_k, h_out.rh, w_out.wind_speed_ms)
    rad_out = compute_radiation_and_uv(
        upstream.time_unix, valia_lat, valia_lon, elev,
        h_out.cloud_total, h_out.cloud_low, h_out.cloud_mid, h_out.cloud_high,
        snow_depth_m=soil_out.snow_depth_m,
    )

    idx0 = om_cfg.history_hours
    print("=== Module H: Stateless 21-Day Spin-up & Soil/Snow State (Valia) ===")
    print(
        f"  End of spin-up (-48 h): T_soil_top={float(spin_state.t_soil_top_k) - T_FREEZE:.1f} °C, "
        f"T_soil_deep={float(spin_state.t_soil_deep_k) - T_FREEZE:.1f} °C, "
        f"soil_moisture={100*float(spin_state.soil_moisture):.0f}%, SWE={float(spin_state.swe_mm):.2f} mm"
    )
    print(
        f"  12-day range: T_soil_top={np.min(soil_out.t_soil_top_k)-T_FREEZE:.1f}..{np.max(soil_out.t_soil_top_k)-T_FREEZE:.1f} °C, "
        f"T_soil_deep={np.min(soil_out.t_soil_deep_k)-T_FREEZE:.1f}..{np.max(soil_out.t_soil_deep_k)-T_FREEZE:.1f} °C, "
        f"max snow depth={np.max(soil_out.snow_depth_cm):.1f} cm"
    )

    print("\n=== Module I: Station Pressure & Apparent Temperature (Valia) ===")
    print(
        f"  Issue hour: MSLP={pi_out.msl_pa[idx0]/100:.1f} hPa, station={pi_out.station_pa[idx0]/100:.1f} hPa "
        f"(delta={(pi_out.station_pa[idx0]-pi_out.msl_pa[idx0])/100:.1f} hPa), "
        f"3h trend={pi_out.msl_trend_3h_pa[idx0]/100:+.1f} hPa"
    )
    print(
        f"  Apparent temp (12d): min={np.min(pi_out.apparent_temp_k)-T_FREEZE:.1f} °C, "
        f"max={np.max(pi_out.apparent_temp_k)-T_FREEZE:.1f} °C "
        f"(issue hour T={f_out.temp_k[idx0]-T_FREEZE:.1f} °C -> feels like {pi_out.apparent_temp_k[idx0]-T_FREEZE:.1f} °C)"
    )

    print("\n=== Module J: Solar Radiation & UV Index (Valia) ===")
    print(
        f"  12-day peaks: clear-sky GHI={np.max(rad_out.ghi_clear_wm2):.0f} W/m², "
        f"cloud-mod GHI={np.max(rad_out.ghi_wm2):.0f} W/m², "
        f"clear-sky UV={np.max(rad_out.uv_clear):.1f}, actual UV={np.max(rad_out.uv_index):.1f}"
    )
    print(
        f"  Ozone climatology (45°S): {np.mean(rad_out.ozone_du):.1f} DU | "
        f"total bright sunshine (12d): {np.sum(rad_out.sunshine_frac):.1f} h | "
        f"night UV strictly 0: {bool(np.all(rad_out.uv_index[~rad_out.solar.is_day] == 0.0))}"
    )


if __name__ == "__main__":
    main()
