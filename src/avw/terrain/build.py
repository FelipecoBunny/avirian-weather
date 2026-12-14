"""CLI entrypoint for Phase 1: build terrain_v1.npz, rivers.geojson, previews, and stats.

Run from the repository root:
    python -m avw.terrain.build
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from avw.terrain.dem import TerrainDesignParams, generate_dem
from avw.terrain.derivatives import WIND_SECTOR_AZIMUTHS_DEG, compute_derived_rasters
from avw.terrain.hydrology import build_hydrology, save_rivers_geojson
from avw.terrain.io import save_deterministic_npz
from avw.terrain.landcover import CLASS_NAMES, classify_land_cover
from avw.terrain.mask import extract_land_mask, verify_city_placement
from avw.terrain.preview import render_previews


def _format_stats_markdown(
    mask_res,
    dem_m: np.ndarray,
    west_coast_mask: np.ndarray,
    land_cover: np.ndarray,
    valia_check: dict[str, Any],
    sha256: str,
    seed_hex: str,
) -> str:
    """Generate the Phase 1 human-readable stats report."""
    frame = mask_res.frame
    land = mask_res.land_mask
    cell_area = frame.cell_area_km2()

    peak_flat = int(np.argmax(dem_m))
    peak_iy, peak_ix = divmod(peak_flat, frame.nx)
    peak_z = float(dem_m[peak_iy, peak_ix])
    peak_lat, peak_lon = frame.xy_km_to_latlon(float(frame.x_km[peak_ix]), float(frame.y_km[peak_iy]))
    peak_u, peak_v = frame.xy_km_to_uv(float(frame.x_km[peak_ix]), float(frame.y_km[peak_iy]))

    viy = int(valia_check["iy"])
    vix = int(valia_check["ix"])
    valia_z = float(dem_m[viy, vix])

    # Find coastal-range crest directly upwind (west) of Valia along the same latitude row
    row_west_slice = dem_m[viy, : vix + 1]
    row_mainland_slice = mask_res.mainland_mask[viy, : vix + 1]
    upwind_z = np.where(row_mainland_slice, row_west_slice, -1.0)
    crest_ix = int(np.argmax(upwind_z))
    crest_z = float(upwind_z[crest_ix])
    dist_valia_to_crest_km = float(frame.x_km[vix] - frame.x_km[crest_ix])

    bands = [(0, 200), (200, 500), (500, 1000), (1000, 1600), (1600, 2500)]
    total_land_cells = int(land.sum())

    lines: list[str] = [
        "# Avirian Terrain v1 — Phase 1 Statistics",
        "",
        "## Map & Grid Frame",
        "",
        f"- **Source image size:** {frame.img_width_px} × {frame.img_height_px} px",
        f"- **Pixel-to-km scale:** {frame.pixel_km_x:.4f} km/px (width = {frame.map_width_km:.1f} km, height = {frame.map_height_km:.1f} km)",
        f"- **1 km simulation grid:** {frame.nx} × {frame.ny} cells (cell area = {cell_area:.4f} km²)",
        f"- **Full map bounding box:** {frame.bounding_box_latlon()['lat_south']:.3f}° to {frame.bounding_box_latlon()['lat_north']:.3f}° lat, "
        f"{frame.bounding_box_latlon()['lon_west']:.3f}° to {frame.bounding_box_latlon()['lon_east']:.3f}° lon",
        f"- **Archipelago land bounding box:** {mask_res.land_bbox_latlon['lat_south']:.3f}° to {mask_res.land_bbox_latlon['lat_north']:.3f}° lat, "
        f"{mask_res.land_bbox_latlon['lon_west']:.3f}° to {mask_res.land_bbox_latlon['lon_east']:.3f}° lon",
        f"- **Terrain seed:** `{seed_hex}`",
        f"- **`terrain_v1.npz` SHA-256:** `{sha256}`",
        "",
        "## Landmass Areas",
        "",
        f"- **Total land area (native pixels):** {mask_res.native_land_area_km2:,.1f} km²",
        f"- **Total land area (1 km grid):** {mask_res.grid_land_area_km2:,.1f} km² across {len(mask_res.islands)} islands",
        "",
        "| Island ID | Role | Area (km²) | Centroid Lat | Centroid Lon | Centroid (u, v) |",
        "| ---: | :--- | ---: | ---: | ---: | :--- |",
    ]
    for info in mask_res.islands[:12]:
        role = "Mainland" if info.is_mainland else "Island"
        lines.append(
            f"| {info.label_id} | {role} | {info.area_km2:,.1f} | {info.centroid_lat:.3f}° | "
            f"{info.centroid_lon:.3f}° | ({info.centroid_u:.3f}, {info.centroid_v:.3f}) |"
        )

    lines += [
        "",
        "## Relief & Elevation Bands",
        "",
        f"- **Highest peak:** {peak_z:.1f} m at ({peak_lat:.3f}°, {peak_lon:.3f}°) / map (u={peak_u:.3f}, v={peak_v:.3f})",
        "",
        "| Elevation Band (m) | Area (km²) | Share of Land (%) |",
        "| :--- | ---: | ---: |",
    ]
    for lo, hi in bands:
        in_band = land & (dem_m >= lo) & (dem_m < hi)
        area = float(in_band.sum()) * cell_area
        pct = 100.0 * float(in_band.sum()) / max(total_land_cells, 1)
        lines.append(f"| {lo}–{hi} m | {area:,.1f} | {pct:.1f}% |")

    lines += [
        "",
        "## Land Cover Breakdown",
        "",
        "| Class | Area (km²) | Share of Land (%) |",
        "| :--- | ---: | ---: |",
    ]
    for cid in range(1, len(CLASS_NAMES)):
        cnt = int((land_cover == cid).sum())
        lines.append(f"| {CLASS_NAMES[cid]} | {cnt * cell_area:,.1f} | {100.0 * cnt / max(total_land_cells, 1):.1f}% |")

    lines += [
        "",
        "## Valia Verification",
        "",
        f"- **On land / on mainland:** {valia_check['on_land']} / {valia_check['on_mainland']}",
        f"- **Detected region touches mainland west coast (Lila check):** {valia_check['region_touches_west_coast']} (region label {valia_check['region_label_detected']})",
        f"- **Coordinates:** {valia_check['lat']:.4f}°, {valia_check['lon']:.4f}°",
        f"- **Elevation:** {valia_z:.1f} m",
        f"- **Distance to nearest coast:** {valia_check['dist_nearest_coast_km']:.1f} km",
        f"- **Distance to mainland west coast (due west):** {valia_check['dist_west_coast_km']:.1f} km",
        f"- **Distance to coastal-range crest (due west):** {dist_valia_to_crest_km:.1f} km (upwind crest height: {crest_z:.1f} m)",
    ]
    return "\n".join(lines) + "\n"


def build_phase1_terrain(
    site_config_path: str | Path = "config/site.yml",
    cities_config_path: str | Path = "config/cities.yml",
    calibration_config_path: str | Path = "config/calibration.yml",
) -> dict[str, Any]:
    """Execute all Phase 1 geography and terrain steps deterministically."""
    site_cfg = yaml.safe_load(Path(site_config_path).read_text(encoding="utf-8"))
    cities_cfg = yaml.safe_load(Path(cities_config_path).read_text(encoding="utf-8"))
    calib_cfg = yaml.safe_load(Path(calibration_config_path).read_text(encoding="utf-8"))

    mcfg = site_cfg["map"]
    tcfg = site_cfg["terrain"]
    p_cal = calib_cfg["parameters"]
    cities = cities_cfg["cities"]
    valia = next(c for c in cities if c["id"] == "valia")

    seed_str = str(tcfg["seed"])
    seed_int = int(seed_str, 0)

    # 1-2. Land mask & geographic frame
    mask_res = extract_land_mask(
        image_path=mcfg["borders_image"],
        map_width_km=float(mcfg["map_width_km"]),
        center_lat=float(p_cal["map_center_lat"]["value"]),
        center_lon=float(mcfg["center_lon"]),
        grid_spacing_km=float(mcfg["grid_spacing_km"]),
        artifact_masks_uv=mcfg.get("artifact_masks_uv", []),
        coastline_gray_threshold=int(mcfg["coastline_gray_threshold"]),
        region_border_gray_threshold=int(mcfg["region_border_gray_threshold"]),
        coastline_closing_radius_px=int(mcfg["coastline_closing_radius_px"]),
    )
    valia_check = verify_city_placement(mask_res, *valia["mapUV"])

    # 3. Deterministic DEM
    design = TerrainDesignParams(
        seed=seed_int,
        coastal_range_crest_height_m=float(p_cal["coastal_range_crest_height_m"]["value"]),
        coastal_range_crest_distance_km=float(p_cal["coastal_range_crest_distance_km"]["value"]),
        valia_target_elevation_m=float(p_cal["valia_target_elevation_m"]["value"]),
    )
    dem_m, west_coast_mask = generate_dem(mask_res, tuple(valia["mapUV"]), design)

    # 4. Hydrology (depression fill, lakes, rivers GeoJSON)
    hydro = build_hydrology(mask_res.frame, dem_m, mask_res.land_mask)
    save_rivers_geojson(hydro.rivers_geojson, tcfg["rivers_geojson_path"])

    # 5. Derived topographic rasters
    deriv = compute_derived_rasters(mask_res.frame, dem_m, mask_res.land_mask)

    # 6. Land cover & surface properties
    lc = classify_land_cover(
        frame=mask_res.frame,
        land_mask=mask_res.land_mask,
        dem_m=dem_m,
        slope_rad=deriv.slope_rad,
        west_coast_mask=west_coast_mask,
        lake_mask=hydro.lake_mask,
        flow_acc_km2=hydro.flow_acc_km2,
        cities=cities,
        seed=seed_int,
        crest_distance_km=design.coastal_range_crest_distance_km,
    )

    # 7. Deterministic NPZ archive
    lat_2d, lon_2d = mask_res.frame.grid_latlon_2d()
    arrays = {
        "terrain_version": np.array([int(tcfg["version"])], dtype=np.int32),
        "terrain_seed": np.array([seed_int], dtype=np.uint64),
        "x_km": mask_res.frame.x_km.astype(np.float64),
        "y_km": mask_res.frame.y_km.astype(np.float64),
        "lat": lat_2d.astype(np.float32),
        "lon": lon_2d.astype(np.float32),
        "land_mask": mask_res.land_mask,
        "mainland_mask": mask_res.mainland_mask,
        "island_labels": mask_res.island_labels,
        "west_coast_mask": west_coast_mask,
        "dem_m": dem_m,
        "filled_dem_m": hydro.filled_dem_m,
        "lake_mask": hydro.lake_mask,
        "flow_acc_km2": hydro.flow_acc_km2,
        "land_cover": lc.land_cover,
        "z0_m": lc.z0_m,
        "albedo": lc.albedo,
        "thermal_inertia": lc.thermal_inertia,
        "soil_moisture_init": lc.soil_moisture_init,
        "slope_rad": deriv.slope_rad,
        "aspect_rad": deriv.aspect_rad,
        "tpi_3km": deriv.tpi_3km,
        "tpi_15km": deriv.tpi_15km,
        "tpi_45km": deriv.tpi_45km,
        "dist_to_coast_km": deriv.dist_to_coast_km,
        "wind_sector_azimuths_deg": WIND_SECTOR_AZIMUTHS_DEG,
        "upwind_fetch_km": deriv.upwind_fetch_km,
        "sky_view_factor": deriv.sky_view_factor,
    }
    sha256 = save_deterministic_npz(tcfg["npz_path"], arrays)

    # 8. Previews & stats table
    previews = render_previews(
        output_dir=tcfg["preview_dir"],
        frame=mask_res.frame,
        land_mask=mask_res.land_mask,
        region_labels=mask_res.region_labels,
        dem_m=dem_m,
        lake_mask=hydro.lake_mask,
        flow_acc_km2=hydro.flow_acc_km2,
        land_cover=lc.land_cover,
        west_coast_mask=west_coast_mask,
        cities=cities,
    )
    stats_md = _format_stats_markdown(
        mask_res=mask_res,
        dem_m=dem_m,
        west_coast_mask=west_coast_mask,
        land_cover=lc.land_cover,
        valia_check=valia_check,
        sha256=sha256,
        seed_hex=seed_str,
    )
    stats_path = Path(tcfg["stats_path"])
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(stats_md, encoding="utf-8")

    return {
        "sha256": sha256,
        "stats_md": stats_md,
        "previews": [str(p) for p in previews],
        "valia_check": valia_check,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Avirian Phase 1 terrain assets.")
    parser.add_argument("--site", default="config/site.yml")
    parser.add_argument("--cities", default="config/cities.yml")
    parser.add_argument("--calibration", default="config/calibration.yml")
    args = parser.parse_args()

    result = build_phase1_terrain(args.site, args.cities, args.calibration)
    print(result["stats_md"])
    print("Generated previews:")
    for p in result["previews"]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
