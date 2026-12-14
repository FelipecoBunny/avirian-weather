"""CLI diagnostic check for Phase 3A (Modules A, B, and C) on live cached drivers.

Run from the repository root:
    python -m avw.physics.check_3a
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from avw.drivers.open_meteo import OpenMeteoConfig, OpenMeteoProvider
from avw.drivers.sampling import build_city_points
from avw.geo import GeoFrame
from avw.physics.orographic import (
    LTOPParams,
    apply_transfer_table_point,
    build_or_load_transfer_table,
    compute_uplift_sensitivity_cw,
    prepare_ltop_grid,
    run_orographic_precip_hourly,
)
from avw.physics.upstream import compute_upstream_state
from avw.physics.wind import downscale_wind_2d, downscale_wind_point, extract_point_terrain
from avw.terrain.io import load_verified_terrain


def main() -> None:
    t0 = time.perf_counter()
    site_cfg = yaml.safe_load(Path("config/site.yml").read_text(encoding="utf-8"))
    cities_cfg = yaml.safe_load(Path("config/cities.yml").read_text(encoding="utf-8"))
    calib_cfg = yaml.safe_load(Path("config/calibration.yml").read_text(encoding="utf-8"))

    terrain = load_verified_terrain("config/site.yml")
    terrain_sha = str(site_cfg["terrain"]["sha256"])
    h_ref_m = float(calib_cfg["parameters"]["coastal_range_crest_height_m"]["value"])

    land_mask = terrain["land_mask"].astype(bool)
    lat_2d = terrain["lat"]
    lon_2d = terrain["lon"]
    land_bbox = {
        "lat_south": float(lat_2d[land_mask].min()),
        "lat_north": float(lat_2d[land_mask].max()),
        "lon_west": float(lon_2d[land_mask].min()),
        "lon_east": float(lon_2d[land_mask].max()),
    }

    mcfg = site_cfg["map"]
    with Image.open(mcfg["borders_image"]) as im:
        w_px, h_px = im.size
    center_lat = float(calib_cfg["parameters"]["map_center_lat"]["value"])
    center_lon = float(mcfg["center_lon"])
    frame = GeoFrame.from_image_size(
        w_px, h_px, float(mcfg["map_width_km"]), center_lat, center_lon, float(mcfg["grid_spacing_km"])
    )
    city_points = build_city_points(frame, cities_cfg["cities"])

    # Locate Valia and a windward-coast test point directly due west of Valia
    valia_cfg = cities_cfg["cities"][0]
    viy, vix = frame.uv_to_index(*valia_cfg["mapUV"])
    wc_cols = np.flatnonzero(terrain["west_coast_mask"][viy])
    w_ix = int(wc_cols[0]) + 15  # ~15 km inland on the windward slope
    w_iy = viy

    om_cfg = OpenMeteoConfig.from_site_dict(site_cfg["drivers"])
    provider = OpenMeteoProvider(om_cfg)
    try:
        bundle = provider.fetch_live(datetime.now(timezone.utc), land_bbox, center_lat, center_lon, city_points)
    finally:
        provider.close()

    # --- Module A: Upstream state ---
    upstream = compute_upstream_state(bundle.upwind_probe_ds, h_ref_m=h_ref_m)
    idx0 = om_cfg.history_hours
    print("=== Module A: Upstream State (Issue Hour & 12-day Range) ===")
    print(
        f"  Issue hour: U_mean={upstream.wind_speed[idx0]:.1f} m/s from {upstream.wind_dir_deg[idx0]:.0f}°, "
        f"N_m={upstream.n_moist[idx0]:.4f} s^-1, H_w={upstream.moisture_scale_h_m[idx0]:.0f} m, "
        f"Fr={upstream.froude[idx0]:.2f}, z_freeze={upstream.freezing_level_m[idx0]:.0f} m"
    )
    print(
        f"  12-day median: U={np.median(upstream.wind_speed):.1f} m/s, "
        f"N_m={np.median(upstream.n_moist):.4f} s^-1, Fr={np.median(upstream.froude):.2f} "
        f"(blocked Fr<1 in {100.0 * np.mean(upstream.froude < 1.0):.1f}% of hours)"
    )

    # --- Module B: LTOP 2-D + Cached Transfer Table ---
    t_b0 = time.perf_counter()
    ltop_params = LTOPParams()
    prep = prepare_ltop_grid(terrain["dem_m"], grid_spacing_km=frame.grid_spacing_km, params=ltop_params)
    city_indices = {"valia": (viy, vix), "windward_test": (w_iy, w_ix)}
    table = build_or_load_transfer_table(prep, city_indices, terrain_sha, h_ref_m=h_ref_m, params=ltop_params)
    t_tbl = time.perf_counter() - t_b0

    valia_amb = bundle.cities_ds["precip"].sel(city="valia").to_numpy().astype(np.float64)
    p2d = run_orographic_precip_hourly(prep, land_mask, upstream, valia_amb, params=ltop_params)
    t_2d = time.perf_counter() - t_b0 - t_tbl

    # Check westerly (270 deg) transfer-table signature at U=15 m/s, N_m=0.010
    s_west = int(np.argmin(np.abs(table.sectors_deg - 270.0)))
    u_15 = int(np.argmin(np.abs(table.speed_bins_ms - 15.0)))
    n_10 = int(np.argmin(np.abs(table.nm_bins - 0.010)))
    tr_valia_w = table.unit_rate[table.city_ids.index("valia"), s_west, u_15, n_10]
    tr_windw_w = table.unit_rate[table.city_ids.index("windward_test"), s_west, u_15, n_10]

    # Compare transfer-table point prediction vs full 2-D LTOP at Valia
    c_w_arr = np.array(
        [
            compute_uplift_sensitivity_cw(
                float(upstream.rho_v0[t]),
                float(upstream.gamma_m[t]),
                float(upstream.lapse_rate_km[t]),
                float(upstream.layer_rh[t]),
                float(valia_amb[t]) if np.isfinite(valia_amb[t]) else 0.0,
            )
            for t in range(upstream.time_unix.size)
        ]
    )
    p_valia_tbl, _ = apply_transfer_table_point(
        table, "valia", upstream.wind_dir_deg, upstream.wind_speed, upstream.n_moist, c_w_arr, valia_amb
    )

    sum_amb = float(np.nansum(valia_amb))
    sum_valia = float(np.sum(p2d[:, viy, vix]))
    sum_windward = float(np.sum(p2d[:, w_iy, w_ix]))
    print("\n=== Module B: Orographic Precipitation (Smith & Barstad 2004 LTOP) ===")
    print(f"  Transfer table key={table.cache_key} ({t_tbl:.2f}s); 289h full 2-D LTOP ({t_2d:.2f}s)")
    print(f"  Pure westerly (270°, 15 m/s) unit response: windward={tr_windw_w:+.4f} m/s, Valia={tr_valia_w:+.4f} m/s")
    print(
        f"  12-day precip totals: synoptic baseline={sum_amb:.1f} mm | "
        f"windward slope={sum_windward:.1f} mm | Valia 2-D={sum_valia:.1f} mm | "
        f"Valia table={float(np.sum(p_valia_tbl)):.1f} mm"
    )

    # --- Module C: Wind ---
    valia_drv = bundle.cities_ds.sel(city="valia")
    pt_valia = extract_point_terrain(terrain, viy, vix)
    w_valia = downscale_wind_point(
        driver_u10_ms=valia_drv["u10"].to_numpy().astype(np.float64),
        driver_v10_ms=valia_drv["v10"].to_numpy().astype(np.float64),
        driver_gust_ms=valia_drv["wind_gust_10m"].to_numpy().astype(np.float64),
        shortwave_wm2=valia_drv["shortwave_rad"].to_numpy().astype(np.float64),
        cloud_total=valia_drv["cloud_total"].to_numpy().astype(np.float64),
        froude=upstream.froude,
        point_terrain=pt_valia,
        pbl_height_m=valia_drv["pbl_height_m"].to_numpy().astype(np.float64),
        cape_jkg=valia_drv["cape"].to_numpy().astype(np.float64),
        lat_deg=float(valia_drv["city_lat"]),
    )

    # Verify 2-D grid evaluation matches point evaluation at issue hour
    w2d_now = downscale_wind_2d(
        driver_u10_ms=float(valia_drv["u10"].isel(time=idx0)),
        driver_v10_ms=float(valia_drv["v10"].isel(time=idx0)),
        driver_gust_ms=float(valia_drv["wind_gust_10m"].isel(time=idx0)),
        shortwave_wm2=float(valia_drv["shortwave_rad"].isel(time=idx0)),
        cloud_total=float(valia_drv["cloud_total"].isel(time=idx0)),
        froude=float(upstream.froude[idx0]),
        terrain=terrain,
        pbl_height_m=float(valia_drv["pbl_height_m"].isel(time=idx0)),
        cape_jkg=float(valia_drv["cape"].isel(time=idx0)),
        lat_deg=float(valia_drv["city_lat"]),
    )
    diff_2d_pt = abs(float(w2d_now.wind_speed_ms[viy, vix]) - float(w_valia.wind_speed_ms[idx0]))

    drv_spd = valia_drv["wind_speed_10m"].to_numpy().astype(np.float64)
    print("\n=== Module C: 10 m Wind & Gusts ===")
    print(
        f"  Valia 12-day mean wind: driver ocean={np.nanmean(drv_spd):.2f} m/s -> "
        f"downscaled={np.mean(w_valia.wind_speed_ms):.2f} m/s "
        f"(max mean={np.max(w_valia.wind_speed_ms):.1f} m/s, max gust={np.max(w_valia.gust_ms):.1f} m/s)"
    )
    print(
        f"  Issue hour: driver={float(drv_spd[idx0]):.1f} m/s from {float(valia_drv['wind_dir_10m_deg'].isel(time=idx0)):.0f}° -> "
        f"Valia={w_valia.wind_speed_ms[idx0]:.1f} m/s (gust {w_valia.gust_ms[idx0]:.1f} m/s) "
        f"from {w_valia.wind_dir_deg[idx0]:.0f}°"
    )
    print(f"  2-D vs point parity error at Valia: {diff_2d_pt:.2e} m/s")
    print(f"\nTotal check_3a wall time: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()
