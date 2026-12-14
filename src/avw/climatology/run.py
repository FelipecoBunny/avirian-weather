"""CLI entrypoint for Phase 5: 2005-2024 ERA5 climatology & calibration report.

Run from the repository root:
    python -m avw.climatology.run
    python -m avw.climatology.run --start-year 2005 --end-year 2024
    python -m avw.climatology.run --start-year 2022 --end-year 2024 --skip-brier
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import yaml
from PIL import Image

from avw.climatology.reanalysis import (
    build_daily_climatology_json,
    run_reanalysis_backtest,
    write_and_validate_climatology,
)
from avw.climatology.report import (
    compute_recent_precip_prob_calibration,
    compute_valia_metrics,
    evaluate_targets,
    render_calibration_report,
)
from avw.drivers.base import SamplePoint
from avw.drivers.open_meteo import OpenMeteoConfig, OpenMeteoProvider
from avw.geo import GeoFrame
from avw.physics.orographic import LTOPParams, build_or_load_transfer_table, prepare_ltop_grid
from avw.terrain.io import load_verified_terrain


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 2005-2024 ERA5 climatology and calibration report.")
    parser.add_argument("--site-config", default="config/site.yml")
    parser.add_argument("--cities-config", default="config/cities.yml")
    parser.add_argument("--calibration-config", default="config/calibration.yml")
    parser.add_argument("--targets-config", default="config/targets.yml")
    parser.add_argument("--start-year", type=int, default=2005)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--output-dir", default="data/climatology")
    parser.add_argument("--cache-dir", default=".cache/climatology/era5")
    parser.add_argument("--pace-seconds", type=float, default=9.0)
    parser.add_argument("--skip-brier", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    site_cfg = yaml.safe_load(Path(args.site_config).read_text(encoding="utf-8"))
    cities_cfg = yaml.safe_load(Path(args.cities_config).read_text(encoding="utf-8"))
    calib_cfg = yaml.safe_load(Path(args.calibration_config).read_text(encoding="utf-8"))
    targets_cfg = yaml.safe_load(Path(args.targets_config).read_text(encoding="utf-8"))

    terrain = load_verified_terrain(args.site_config)
    terrain_sha = str(site_cfg["terrain"]["sha256"])

    mcfg = site_cfg["map"]
    with Image.open(mcfg["borders_image"]) as im:
        w_px, h_px = im.size
    center_lat = float(calib_cfg["parameters"]["map_center_lat"]["value"])
    center_lon = float(mcfg["center_lon"])
    frame = GeoFrame.from_image_size(
        w_px, h_px, float(mcfg["map_width_km"]), center_lat, center_lon, float(mcfg["grid_spacing_km"])
    )

    om_cfg = OpenMeteoConfig.from_site_dict({**site_cfg["drivers"], "cache_dir": args.cache_dir})
    provider = OpenMeteoProvider(om_cfg)
    try:
        backtests = run_reanalysis_backtest(
            provider=provider,
            terrain=terrain,
            terrain_sha256=terrain_sha,
            frame=frame,
            cities_cfg=cities_cfg["cities"],
            calibration_params=calib_cfg["parameters"],
            start_year=args.start_year,
            end_year=args.end_year,
            pace_seconds_on_miss=args.pace_seconds,
            include_windward_test=True,
        )

        # Write Schema 1 climatology JSON for every configured city
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for city in cities_cfg["cities"]:
            cid = str(city["id"])
            clim_obj = build_daily_climatology_json(backtests[cid])
            written = write_and_validate_climatology(clim_obj, out_dir / f"{cid}.json")
            print(f"[avw.climatology] Wrote validated {written}")

        # Optional recent ensemble precipitation-probability calibration (Brier + reliability)
        precip_cal = None
        if not args.skip_brier and "valia" in backtests:
            h_ref_m = float(calib_cfg["parameters"]["coastal_range_crest_height_m"]["value"])
            valia_bt = backtests["valia"]
            v_cfg = next(c for c in cities_cfg["cities"] if c["id"] == "valia")
            viy, vix = frame.uv_to_index(*v_cfg["mapUV"])
            prep = prepare_ltop_grid(terrain["dem_m"], grid_spacing_km=frame.grid_spacing_km, params=LTOPParams())
            tbl = build_or_load_transfer_table(prep, {"valia": (viy, vix)}, terrain_sha, h_ref_m=h_ref_m)
            valia_pt = SamplePoint("valia", round(valia_bt.lat, 5), round(valia_bt.lon, 5), "city")
            precip_cal = compute_recent_precip_prob_calibration(provider, valia_pt, tbl, h_ref_m=h_ref_m)
    finally:
        provider.close()

    valia_bt = backtests["valia"]
    windward_bt = backtests.get("windward_test")
    metrics = compute_valia_metrics(valia_bt, windward_bt)
    checks = evaluate_targets(metrics, targets_cfg)
    report_md = render_calibration_report(
        valia=valia_bt,
        windward=windward_bt,
        metrics=metrics,
        checks=checks,
        calibration_params=calib_cfg["parameters"],
        precip_cal=precip_cal,
    )

    report_path = out_dir / "calibration_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"[avw.climatology] Completed in {time.perf_counter() - t0:.1f}s -> {report_path}\n")
    print(report_md)


if __name__ == "__main__":
    main()
