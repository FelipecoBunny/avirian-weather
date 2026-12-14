"""End-to-end production pipeline entrypoint for Avirian Weather.

Executes:
  1. Frozen terrain SHA-256 verification (refuses to run on mismatch)
  2. Phase 2 atmospheric driver fetch (Open-Meteo multi-model + ensemble + SST + 21d spin-up)
  3. Phase 3 mesoscale physics (Modules A-M)
  4. Phase 4 product assembly, alerts, sunCheck, JSON Schema + physical validation,
     and atomic publish to `site/v1/`.

Run from the repository root:
    python -m avw.run
    python -m avw.run --sequence 42 --site-dir site
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image

from avw.alerts.engine import load_alert_rules
from avw.drivers.open_meteo import OpenMeteoConfig, OpenMeteoProvider
from avw.drivers.sampling import build_city_points
from avw.geo import GeoFrame
from avw.io.publisher import stage_validate_and_publish
from avw.physics.engine import run_phase3_simulation
from avw.terrain.io import load_verified_terrain


def run_pipeline(
    site_config_path: str | Path = "config/site.yml",
    cities_config_path: str | Path = "config/cities.yml",
    calibration_config_path: str | Path = "config/calibration.yml",
    alert_rules_path: str | Path = "config/alert_rules.yml",
    site_dir: str | Path = "site",
    schemas_dir: str | Path = "schemas",
    climatology_dir: str | Path = "data/climatology",
    sequence: int | None = None,
    issue_time_utc: datetime | None = None,
) -> dict:
    """Run the complete Avirian Weather forecast pipeline and publish `site/v1/`."""
    t_wall0 = time.perf_counter()

    site_cfg = yaml.safe_load(Path(site_config_path).read_text(encoding="utf-8"))
    cities_cfg = yaml.safe_load(Path(cities_config_path).read_text(encoding="utf-8"))
    calib_cfg = yaml.safe_load(Path(calibration_config_path).read_text(encoding="utf-8"))
    alert_rules = load_alert_rules(alert_rules_path)

    # 1. Verify frozen terrain SHA-256
    terrain = load_verified_terrain(site_config_path)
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

    # 2. Fetch atmospheric drivers (Phase 2)
    om_cfg = OpenMeteoConfig.from_site_dict(site_cfg["drivers"])
    provider = OpenMeteoProvider(om_cfg)
    try:
        now_utc = issue_time_utc or datetime.now(timezone.utc)
        driver_bundle = provider.fetch_live(now_utc, land_bbox, center_lat, center_lon, city_points)
    finally:
        provider.close()

    # 3. Run mesoscale physics (Phase 3)
    sim_result = run_phase3_simulation(
        terrain=terrain,
        terrain_sha256=terrain_sha,
        frame=frame,
        driver_bundle=driver_bundle,
        cities_cfg=cities_cfg["cities"],
        calibration_params=calib_cfg["parameters"],
    )

    # 4. Assemble JSON, validate schema + invariants, and atomically publish (Phase 4)
    seq = sequence if sequence is not None else int(os.environ.get("GITHUB_RUN_NUMBER", "1"))
    manifest = stage_validate_and_publish(
        site_cfg=site_cfg,
        driver_bundle=driver_bundle,
        sim_result=sim_result,
        alert_rules=alert_rules,
        sequence=seq,
        site_dir=site_dir,
        schemas_dir=schemas_dir,
        climatology_src_dir=climatology_dir,
    )

    elapsed = time.perf_counter() - t_wall0
    issue_iso = datetime.fromtimestamp(manifest["issuedAt"], tz=timezone.utc).isoformat()
    print(f"[avw.run] Published site/v1/ successfully in {elapsed:.2f}s (physics {sim_result.compute_seconds:.2f}s)")
    print(f"[avw.run] issuedAt={issue_iso} | sequence={manifest['sequence']} | status={manifest['status']}")
    print(f"[avw.run] request_stats={driver_bundle.request_stats}")
    for c in manifest["cities"]:
        print(f"[avw.run]   - {c['path']} ({c['bytes']:,} bytes, sha256={c['sha256'][:16]}...)")

    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Avirian Weather hourly simulation & publish pipeline.")
    parser.add_argument("--site-config", default="config/site.yml")
    parser.add_argument("--cities-config", default="config/cities.yml")
    parser.add_argument("--calibration-config", default="config/calibration.yml")
    parser.add_argument("--alert-rules", default="config/alert_rules.yml")
    parser.add_argument("--site-dir", default="site")
    parser.add_argument("--schemas-dir", default="schemas")
    parser.add_argument("--climatology-dir", default="data/climatology")
    parser.add_argument("--sequence", type=int, default=None)
    args = parser.parse_args()

    try:
        run_pipeline(
            site_config_path=args.site_config,
            cities_config_path=args.cities_config,
            calibration_config_path=args.calibration_config,
            alert_rules_path=args.alert_rules,
            site_dir=args.site_dir,
            schemas_dir=args.schemas_dir,
            climatology_dir=args.climatology_dir,
            sequence=args.sequence,
        )
    except Exception as exc:
        print(f"[avw.run] FAILED — previous site/v1/ left untouched: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
