"""CLI smoke check for Phase 2 atmospheric drivers.

Verifies the frozen terrain SHA-256 first, runs a live Open-Meteo fetch, and
prints a concise report of dataset shapes, model freshness, budget, and sample
values at Valia and the 400 km upwind probe.

Run from the repository root:
    python -m avw.drivers.check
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
from avw.terrain.io import load_verified_terrain


def main() -> None:
    site_cfg = yaml.safe_load(Path("config/site.yml").read_text(encoding="utf-8"))
    cities_cfg = yaml.safe_load(Path("config/cities.yml").read_text(encoding="utf-8"))
    calib_cfg = yaml.safe_load(Path("config/calibration.yml").read_text(encoding="utf-8"))

    # Enforce frozen Phase 1 terrain hash before fetching anything
    terrain = load_verified_terrain("config/site.yml")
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

    om_cfg = OpenMeteoConfig.from_site_dict(site_cfg["drivers"])
    provider = OpenMeteoProvider(om_cfg)
    try:
        now_utc = datetime.now(timezone.utc)
        bundle = provider.fetch_live(now_utc, land_bbox, center_lat, center_lon, city_points)
    finally:
        provider.close()

    issue_dt = datetime.fromtimestamp(bundle.issued_at_utc, tz=timezone.utc).isoformat()
    print(f"Terrain SHA-256 verified OK.")
    print(f"Issued at (UTC): {issue_dt}")
    print(f"Status: {bundle.status} (degraded_reason={bundle.degraded_reason})")
    print(f"Drivers used: {', '.join(bundle.drivers_used)}")
    print(f"Input payload hashes logged: {len(bundle.input_hashes)}")
    print(f"Request budget stats: {bundle.request_stats}")
    print("\nModel freshness:")
    for f in bundle.freshness:
        print(f"  - {f.model_id}: age={f.age_hours} h, stale={f.is_stale} {f.note}")

    print("\nDataset dimensions:")
    print(f"  - grid_ds: {dict(bundle.grid_ds.sizes)}")
    print(f"  - cities_ds: {dict(bundle.cities_ds.sizes)}")
    print(f"  - upwind_probe_ds: {dict(bundle.upwind_probe_ds.sizes)}")
    print(f"  - ensemble_cities_ds: {dict(bundle.ensemble_cities_ds.sizes)}")
    print(f"  - ensemble_2d_members ({len(bundle.ensemble_2d_members)}): {bundle.ensemble_2d_members[:6]} ...")
    print(f"  - spinup_cities_ds: {dict(bundle.spinup_cities_ds.sizes)}")

    # Print snapshot at issue hour (index = history_hours = 48)
    idx0 = om_cfg.history_hours
    valia_now = bundle.cities_ds.sel(city="valia").isel(time=idx0)
    probe_now = bundle.upwind_probe_ds.isel(time=idx0)
    print("\nSnapshot at issue hour (raw marine-like driver before Phase 3 island downscaling):")
    print(
        f"  Valia driver: T2m={float(valia_now['temp_2m']) - 273.15:.1f} °C, "
        f"RH={float(valia_now['rh_2m']) * 100:.0f}%, "
        f"MSLP={float(valia_now['pressure_msl']) / 100:.1f} hPa, "
        f"W10={float(valia_now['wind_speed_10m']):.1f} m/s from {float(valia_now['wind_dir_10m_deg']):.0f}°, "
        f"SST={float(valia_now['sst']) - 273.15:.1f} °C"
    )
    print(
        f"  400 km upwind probe at ({float(probe_now['probe_lat']):.2f}°, {float(probe_now['probe_lon']):.2f}°): "
        f"T850={float(probe_now['pl_temp'].sel(level_hpa=850)) - 273.15:.1f} °C, "
        f"W850={float(probe_now['pl_wind_speed'].sel(level_hpa=850)):.1f} m/s "
        f"from {float(probe_now['pl_wind_dir_deg'].sel(level_hpa=850)):.0f}°"
    )


if __name__ == "__main__":
    main()
