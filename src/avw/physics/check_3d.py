"""CLI diagnostic check for Phase 3D (Modules K, L, M + full A-M unified engine).

Run from the repository root:
    python -m avw.physics.check_3d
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
from avw.physics.engine import run_phase3_simulation
from avw.terrain.io import load_verified_terrain


def main() -> None:
    site_cfg = yaml.safe_load(Path("config/site.yml").read_text(encoding="utf-8"))
    cities_cfg = yaml.safe_load(Path("config/cities.yml").read_text(encoding="utf-8"))
    calib_cfg = yaml.safe_load(Path("config/calibration.yml").read_text(encoding="utf-8"))

    terrain = load_verified_terrain("config/site.yml")
    terrain_sha = str(site_cfg["terrain"]["sha256"])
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
    center_lat = float(calib_cfg["parameters"]["map_center_lat"]["value"])
    center_lon = float(mcfg["center_lon"])
    frame = GeoFrame.from_image_size(
        w_px, h_px, float(mcfg["map_width_km"]), center_lat, center_lon, float(mcfg["grid_spacing_km"])
    )
    city_points = build_city_points(frame, cities_cfg["cities"])

    om_cfg = OpenMeteoConfig.from_site_dict(site_cfg["drivers"])
    provider = OpenMeteoProvider(om_cfg)
    try:
        bundle = provider.fetch_live(datetime.now(timezone.utc), land_bbox, center_lat, center_lon, city_points)
    finally:
        provider.close()

    sim = run_phase3_simulation(
        terrain=terrain,
        terrain_sha256=terrain_sha,
        frame=frame,
        driver_bundle=bundle,
        cities_cfg=cities_cfg["cities"],
        calibration_params=calib_cfg["parameters"],
    )

    valia = sim.cities["valia"]
    idx0 = om_cfg.history_hours
    aq = valia.air_quality
    ens = valia.ensemble

    print(f"=== Full Phase 3 Engine (A-M) completed in {sim.compute_seconds:.2f} s ===")
    print(f"\n--- Valia Issue Hour Snapshot ---")
    print(
        f"  T={valia.temp_c[idx0]:.1f} °C (feels {valia.apparent_c[idx0]:.1f} °C, dew {valia.dew_c[idx0]:.1f} °C, RH {valia.rh_pct[idx0]:.0f}%)\n"
        f"  Wind={valia.wind_ms[idx0]:.1f} m/s (gust {valia.gust_ms[idx0]:.1f} m/s) from {valia.wind_dir_deg[idx0]:.0f}° | "
        f"MSLP={valia.msl_hpa[idx0]:.1f} hPa ({valia.msl_trend_3h_hpa[idx0]:+.1f} hPa/3h)\n"
        f"  Condition={valia.condition[idx0]} (isDay={bool(valia.is_day[idx0])}) | "
        f"Precip={valia.precip_mm[idx0]:.2f} mm/h ({valia.precip_type[idx0]}, prob {ens.precip_prob_pct[idx0]:.0f}%) | "
        f"Vis={valia.visibility_m[idx0]/1000:.1f} km | UV={valia.uv_index[idx0]:.1f}"
    )

    print("\n--- Module K: Air Quality (12-day ranges) ---")
    doms, dcnt = np.unique(aq.dominant, return_counts=True)
    dom_str = ", ".join(f"{k}:{int(v)}h" for k, v in zip(doms, dcnt))
    print(
        f"  PM2.5={np.min(aq.pm25):.2f}..{np.max(aq.pm25):.2f} | "
        f"PM10={np.min(aq.pm10):.2f}..{np.max(aq.pm10):.2f} | "
        f"O3={np.min(aq.o3):.1f}..{np.max(aq.o3):.1f} | "
        f"NO2={np.min(aq.no2):.2f}..{np.max(aq.no2):.2f} | "
        f"SO2={np.min(aq.so2):.2f}..{np.max(aq.so2):.2f} ug/m^3"
    )
    print(f"  EAQI min..max={int(np.min(aq.eaqi))}..{int(np.max(aq.eaqi))} | dominant=[{dom_str}]")

    print(f"\n--- Module L: Ensemble Uncertainty ({ens.n_members} members) ---")
    p10_p90_ok = bool(np.all(ens.temp_p10_c <= ens.temp_p90_c + 1e-9))
    spread_24h = float(ens.temp_p90_c[idx0 + 24] - ens.temp_p10_c[idx0 + 24])
    spread_168h = float(ens.temp_p90_c[idx0 + 168] - ens.temp_p10_c[idx0 + 168])
    print(
        f"  P10<=P90 invariant={p10_p90_ok} | "
        f"+24h T P10..P90={ens.temp_p10_c[idx0+24]:.1f}..{ens.temp_p90_c[idx0+24]:.1f} °C (width {spread_24h:.1f} °C) | "
        f"+7d T P10..P90={ens.temp_p10_c[idx0+168]:.1f}..{ens.temp_p90_c[idx0+168]:.1f} °C (width {spread_168h:.1f} °C)"
    )
    print(
        f"  Max hourly precipProb={np.max(ens.precip_prob_pct):.0f}% | "
        f"Max precipP90={np.max(ens.precip_p90_mm):.2f} mm/h | Max gustP90={np.max(ens.gust_p90_ms):.1f} m/s"
    )

    print("\n--- Module M: ConditionCode Distribution (289 h) ---")
    codes, cnts = np.unique(valia.condition, return_counts=True)
    order = np.argsort(cnts)[::-1]
    print("  " + ", ".join(f"{codes[i]}:{int(cnts[i])}h" for i in order))


if __name__ == "__main__":
    main()
