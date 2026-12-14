"""CLI diagnostic check for Phase 3B (Modules D, E, F, G) on cached live drivers.

Compares Valia (leeward inland basin) against a windward west-coast point across
the 12-day live window so you can see the emergent diurnal range, foehn warming,
cloud clearing, fog, precipitation phase, and visibility side by side.

Run from the repository root:
    python -m avw.physics.check_3b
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
from avw.physics.constants import G, R_D, T_FREEZE, mixing_ratio_from_vapor_pressure, saturation_vapor_pressure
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
from avw.physics.temperature import SEBParams, estimate_shortwave_surface, simulate_temperature_series
from avw.physics.upstream import compute_upstream_state
from avw.physics.wind import downscale_wind_point, extract_point_terrain
from avw.terrain.io import load_verified_terrain


def _run_point_dg(
    label: str,
    iy: int,
    ix: int,
    lat_deg: float,
    lon_deg: float,
    terrain: dict[str, np.ndarray],
    table,
    upstream,
    probe_ds,
    drv_ds,
    seb_params: SEBParams,
    foehn_params: FoehnParams,
) -> None:
    pt = extract_point_terrain(terrain, iy, ix)
    elev = float(pt["dem_m"])
    time_unix = upstream.time_unix

    # Module B via cached transfer table
    amb_p = np.nan_to_num(drv_ds["precip"].to_numpy().astype(np.float64), nan=0.0)
    c_w = np.array(
        [
            compute_uplift_sensitivity_cw(
                float(upstream.rho_v0[t]),
                float(upstream.gamma_m[t]),
                float(upstream.lapse_rate_km[t]),
                float(upstream.layer_rh[t]),
                float(amb_p[t]),
            )
            for t in range(time_unix.size)
        ]
    )
    p_tot, p_oro = apply_transfer_table_point(
        table, label, upstream.wind_dir_deg, upstream.wind_speed, upstream.n_moist, c_w, amb_p
    )

    # Module C wind
    w_out = downscale_wind_point(
        driver_u10_ms=drv_ds["u10"].to_numpy().astype(np.float64),
        driver_v10_ms=drv_ds["v10"].to_numpy().astype(np.float64),
        driver_gust_ms=drv_ds["wind_gust_10m"].to_numpy().astype(np.float64),
        shortwave_wm2=drv_ds["shortwave_rad"].to_numpy().astype(np.float64),
        cloud_total=drv_ds["cloud_total"].to_numpy().astype(np.float64),
        froude=upstream.froude,
        point_terrain=pt,
        pbl_height_m=drv_ds["pbl_height_m"].to_numpy().astype(np.float64),
        cape_jkg=drv_ds["cape"].to_numpy().astype(np.float64),
        lat_deg=lat_deg,
    )

    # Station pressure from MSLP (hypsometric approximation)
    mslp = drv_ds["pressure_msl"].to_numpy().astype(np.float64)
    t_up_sfc = probe_ds["temp_2m"].to_numpy().astype(np.float64)
    rh_up_sfc = probe_ds["rh_2m"].to_numpy().astype(np.float64)
    p_up_sfc = probe_ds["pressure_msl"].to_numpy().astype(np.float64)
    p_sfc = mslp * np.exp(-G * elev / (R_D * np.maximum(t_up_sfc, 220.0)))

    # Module D: Temperature & SEB
    t_out = simulate_temperature_series(
        time_unix=time_unix,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        point_terrain=pt,
        temp_2m_up_k=t_up_sfc,
        rh_ref=rh_up_sfc,
        pressure_sfc_pa=p_sfc,
        wind_10m_ms=w_out.wind_speed_ms,
        wind_dir_deg=w_out.wind_dir_deg,
        cloud_total=drv_ds["cloud_total"].to_numpy().astype(np.float64),
        driver_shortwave_wm2=drv_ds["shortwave_rad"].to_numpy().astype(np.float64),
        cloud_low=drv_ds["cloud_low"].to_numpy().astype(np.float64),
        cloud_mid=drv_ds["cloud_mid"].to_numpy().astype(np.float64),
        cloud_high=drv_ds["cloud_high"].to_numpy().astype(np.float64),
        pl_geopotential_m=probe_ds["pl_geopotential_m"].to_numpy().astype(np.float64),
        pl_temp_k=probe_ds["pl_temp"].to_numpy().astype(np.float64),
        fallback_lapse_km=upstream.lapse_rate_km,
        params=seb_params,
    )

    # Module E: Foehn parcel model
    barrier = compute_upwind_barrier_profile(terrain["dem_m"], terrain["land_mask"].astype(bool), iy, ix)
    f_out = compute_foehn_parcel(
        t_up_sfc_k=t_up_sfc,
        rh_up_sfc=rh_up_sfc,
        p_up_sfc_pa=p_up_sfc,
        t_city_base_k=t_out.temp_k,
        p_city_pa=p_sfc,
        wind_speed_ms=upstream.wind_speed,
        wind_dir_deg=upstream.wind_dir_deg,
        froude=upstream.froude,
        barrier_profile=barrier,
        p_oro_city_mmh=p_oro,
        ambient_precip_mmh=amb_p,
        params=foehn_params,
    )

    # Module F: Humidity, clouds & radiation fog
    e_up = rh_up_sfc * saturation_vapor_pressure(t_up_sfc)
    q_up = mixing_ratio_from_vapor_pressure(e_up, p_up_sfc)
    fetch16 = np.asarray(pt["upwind_fetch_km"], dtype=np.float64)
    pos = np.mod(w_out.wind_dir_deg, 360.0) / 22.5
    s0 = np.floor(pos).astype(np.int32) % 16
    s1 = (s0 + 1) % 16
    ws = pos - np.floor(pos)
    fetch_km = (1.0 - ws) * fetch16[s0] + ws * fetch16[s1]

    from avw.physics.constants import solar_zenith_cos

    sw_est = estimate_shortwave_surface(
        solar_zenith_cos(time_unix, lat_deg, lon_deg),
        drv_ds["cloud_total"].to_numpy().astype(np.float64),
        elev,
        drv_ds["shortwave_rad"].to_numpy().astype(np.float64),
    )
    h_out = compute_humidity_cloud_fog(
        temp_k=f_out.temp_k,
        pressure_sfc_pa=p_sfc,
        q_up_kgkg=q_up,
        delta_q_foehn_kgkg=f_out.delta_q_kgkg,
        foehn_index=f_out.foehn_index,
        p_oro_mmh=p_oro,
        precip_total_mmh=p_tot,
        latent_flux_wm2=t_out.latent_flux_wm2,
        net_radiation_wm2=t_out.net_radiation_wm2,
        shortwave_wm2=sw_est,
        wind_10m_ms=w_out.wind_speed_ms,
        fetch_km=fetch_km,
        tpi_15km=float(pt["tpi_15km"]),
        drv_cloud_total=drv_ds["cloud_total"].to_numpy().astype(np.float64),
        drv_cloud_low=drv_ds["cloud_low"].to_numpy().astype(np.float64),
        drv_cloud_mid=drv_ds["cloud_mid"].to_numpy().astype(np.float64),
        drv_cloud_high=drv_ds["cloud_high"].to_numpy().astype(np.float64),
        pbl_height_m=drv_ds["pbl_height_m"].to_numpy().astype(np.float64),
    )

    # Module G: Precip phase, snow, visibility
    g_out = run_precip_phase_and_visibility(
        precip_mmh=p_tot,
        temp_k=f_out.temp_k,
        rh=h_out.rh,
        pressure_sfc_pa=p_sfc,
        freezing_level_m=upstream.freezing_level_m,
        elevation_m=elev,
        wind_10m_ms=w_out.wind_speed_ms,
        fog_lwc_gm3=h_out.fog_lwc_gm3,
        pl_geopotential_m=probe_ds["pl_geopotential_m"].to_numpy().astype(np.float64),
        pl_temp_k=probe_ds["pl_temp"].to_numpy().astype(np.float64),
    )

    t_c = f_out.temp_k - T_FREEZE
    td_c = h_out.dew_point_k - T_FREEZE
    drv_tc = drv_ds["temp_2m"].to_numpy().astype(np.float64) - T_FREEZE
    # Mean daily diurnal range over full 24-hour blocks
    n_days = time_unix.size // 24
    day_ranges = [float(np.max(t_c[d * 24 : (d + 1) * 24]) - np.min(t_c[d * 24 : (d + 1) * 24])) for d in range(n_days)]
    drv_ranges = [float(np.max(drv_tc[d * 24 : (d + 1) * 24]) - np.min(drv_tc[d * 24 : (d + 1) * 24])) for d in range(n_days)]

    print(f"\n=== {label.upper()} (elev={elev:.1f} m, west crest={barrier.crest_height_m[12]:.0f} m) ===")
    print(
        f"  Temp (12d): min={np.min(t_c):.1f} °C, mean={np.mean(t_c):.1f} °C, max={np.max(t_c):.1f} °C | "
        f"mean diurnal range={np.mean(day_ranges):.1f} °C (raw ocean driver: {np.mean(drv_ranges):.1f} °C)"
    )
    print(
        f"  Cold-air pooling: min={np.min(t_out.pooling_delta_k):.2f} °C | "
        f"Foehn: max index={np.max(f_out.foehn_index):.2f}, max warming=+{np.max(f_out.delta_temp_k):.2f} °C"
    )
    print(
        f"  Humidity & Clouds: mean RH={100*np.mean(h_out.rh):.0f}%, dew<=T invariant={bool(np.all(td_c <= t_c + 1e-9))}, "
        f"mean cloud={100*np.mean(h_out.cloud_total):.0f}% (low {100*np.mean(h_out.cloud_low):.0f}%)"
    )
    print(
        f"  Fog & Visibility: fog hours (LWC>0.02)={int(np.sum(h_out.fog_lwc_gm3 > 0.02))}, "
        f"vis min/median/max={np.min(g_out.visibility_m)/1000:.2f} / {np.median(g_out.visibility_m)/1000:.1f} / {np.max(g_out.visibility_m)/1000:.1f} km"
    )
    types, counts = np.unique(g_out.precip_type, return_counts=True)
    type_str = ", ".join(f"{k}:{int(v)}h" for k, v in zip(types, counts))
    print(
        f"  Precip Phase: rain={np.sum(g_out.rain_mm):.1f} mm, snowSWE={np.sum(g_out.snow_we_mm):.1f} mm "
        f"({np.sum(g_out.snowfall_cm):.1f} cm) | types=[{type_str}]"
    )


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
    wc_cols = np.flatnonzero(terrain["west_coast_mask"][viy])
    w_iy, w_ix = viy, int(wc_cols[0]) + 15

    om_cfg = OpenMeteoConfig.from_site_dict(site_cfg["drivers"])
    provider = OpenMeteoProvider(om_cfg)
    try:
        bundle = provider.fetch_live(datetime.now(timezone.utc), land_bbox, center_lat, center_lon, city_points)
    finally:
        provider.close()

    upstream = compute_upstream_state(bundle.upwind_probe_ds, h_ref_m=h_ref_m)
    ltop_params = LTOPParams()
    prep = prepare_ltop_grid(terrain["dem_m"], grid_spacing_km=frame.grid_spacing_km, params=ltop_params)
    table = build_or_load_transfer_table(
        prep, {"valia": (viy, vix), "windward_test": (w_iy, w_ix)}, terrain_sha, h_ref_m=h_ref_m, params=ltop_params
    )

    seb_params = SEBParams(
        thermal_inertia_scale=float(pcal["thermal_inertia_scale"]["value"]),
        fetch_time_scale_s=float(pcal["fetch_time_scale_s"]["value"]),
    )
    foehn_params = FoehnParams(
        foehn_mixing_efficiency=float(pcal["foehn_mixing_efficiency"]["value"]),
    )

    valia_drv = bundle.cities_ds.sel(city="valia")
    _run_point_dg(
        "valia", viy, vix, float(lat_2d[viy, vix]), float(lon_2d[viy, vix]),
        terrain, table, upstream, bundle.upwind_probe_ds, valia_drv, seb_params, foehn_params
    )
    _run_point_dg(
        "windward_test", w_iy, w_ix, float(lat_2d[w_iy, w_ix]), float(lon_2d[w_iy, w_ix]),
        terrain, table, upstream, bundle.upwind_probe_ds, valia_drv, seb_params, foehn_params
    )


if __name__ == "__main__":
    main()
