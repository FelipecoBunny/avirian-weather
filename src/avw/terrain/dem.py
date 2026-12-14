"""Deterministic 1 km terrain generator for Avirian.

Geological model: an uplifted micro-continental fragment with volcanic-arc relief.
Mainland features:
  1. Western Coastal Range along Lila's windward west coast: crest 35-60 km inland,
     heights 900-1,500 m, steeper windward face, passes at 600-800 m every 60-90 km.
  2. Valia Basin: gently rolling lee-side basin around Valia (~220 m), opening to
     lowlands and estuaries on the east coast.
  3. Central Highlands: broad 600-1,100 m plateau in the poleward (southern) half
     of the mainland with volcanic-arc summits up to ~2,300 m.
  4. Other islands: area-scaled low hills (100-600 m).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from avw.rng import fbm_2d, keyed, ridged_multifractal_2d
from avw.terrain.mask import MaskResult


@dataclass(frozen=True)
class TerrainDesignParams:
    """Structural parameters controlling terrain synthesis (from calibration.yml)."""

    seed: int = 0x4156495249414E31
    coastal_range_crest_height_m: float = 1250.0
    coastal_range_crest_distance_km: float = 48.0
    valia_target_elevation_m: float = 220.0


def _detect_mainland_west_coast(mask_res: MaskResult, open_water_check_km: int = 20) -> NDArray[np.bool_]:
    """Identify west-facing coastline pixels along the mainland's windward flank.

    A mainland pixel is part of the west coast if it sits on the mainland's
    western edge and faces open water (not an inland cove) to the west.
    """
    mainland = mask_res.mainland_mask
    ny, nx = mainland.shape
    west_edge = np.zeros_like(mainland)

    for iy in range(ny):
        cols = np.flatnonzero(mainland[iy])
        if cols.size == 0:
            continue
        c_west = int(cols[0])
        # Verify open water (no mainland) immediately west of this point
        c0 = max(0, c_west - open_water_check_km)
        if c_west > 0 and not np.any(mainland[iy, c0:c_west]):
            west_edge[iy, c_west] = True

    return west_edge


def generate_dem(
    mask_res: MaskResult,
    valia_uv: tuple[float, float],
    params: TerrainDesignParams | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Generate the deterministic 1 km DEM (metres) and west-coast mask.

    Returns:
        dem_m: float32 array (ny, nx), 0.0 over ocean, >= 1.0 on land.
        west_coast_mask: bool array (ny, nx) marking the mainland windward coast.
    """
    cfg = params or TerrainDesignParams()
    frame = mask_res.frame
    xx, yy = frame.grid_xy_2d()
    dx = frame.grid_spacing_km

    land = mask_res.land_mask
    mainland = mask_res.mainland_mask

    valia_x, valia_y = frame.uv_to_xy_km(*valia_uv)
    valia_x_f = float(valia_x)
    valia_y_f = float(valia_y)
    valia_iy, valia_ix = frame.uv_to_index(*valia_uv)

    # Distance transforms (km)
    dist_coast = ndimage.distance_transform_edt(land) * dx
    west_coast_mask = _detect_mainland_west_coast(mask_res)
    dist_west_coast = ndimage.distance_transform_edt(~west_coast_mask) * dx

    # --- Procedural noise layers (all deterministic SplitMix64) ---
    n_broad = fbm_2d(xx / 140.0, yy / 140.0, keyed(cfg.seed, 10), octaves=4)
    n_hills = fbm_2d(xx / 42.0, yy / 42.0, keyed(cfg.seed, 20), octaves=5)
    n_fine = fbm_2d(xx / 12.0, yy / 12.0, keyed(cfg.seed, 30), octaves=4)
    r_coastal = ridged_multifractal_2d(xx / 55.0, yy / 55.0, keyed(cfg.seed, 40), octaves=5)
    r_alpine = ridged_multifractal_2d(xx / 65.0, yy / 65.0, keyed(cfg.seed, 50), octaves=6)
    n_pass_warp = fbm_2d(xx / 90.0, yy / 90.0, keyed(cfg.seed, 60), octaves=3)

    # --- 1. Western Coastal Range (asymmetric ridge with periodic passes) ---
    d_crest = cfg.coastal_range_crest_distance_km
    # Slight natural sinuosity in crest distance (+/- 6 km)
    d_local = dist_west_coast - (d_crest + 6.0 * n_pass_warp)
    sigma_windward = 0.34 * d_crest   # steeper windward slope (~16 km)
    sigma_leeward = 0.62 * d_crest    # gentler leeward slope (~30 km)
    sigma = np.where(d_local < 0.0, sigma_windward, sigma_leeward)
    ridge_profile = np.exp(-0.5 * (d_local / sigma) ** 2)

    # Restrict strongly to the mainland's west-facing half (west of eastern coastal plains)
    # and span Lila + adjacent windward mainland coast.
    y_mainland = yy[mainland]
    y_south = float(y_mainland.min())
    y_north = float(y_mainland.max())
    # Taper gently near the far northern/southern tips of the mainland
    range_lat_env = np.clip(
        np.exp(-0.5 * ((yy - (valia_y_f - 10.0)) / 245.0) ** 2), 0.15, 1.0
    )

    # Passes every ~75 km along the range (wavelength 75 km -> saddles at 600-800 m)
    pass_phase = 2.0 * np.pi * (yy + 14.0 * n_pass_warp) / 75.0
    # 0.56 at passes (~700 m when crest=1250 m), 1.0 at inter-pass massifs
    pass_mod = 0.78 + 0.22 * np.cos(pass_phase)

    coastal_range = (
        cfg.coastal_range_crest_height_m
        * ridge_profile
        * range_lat_env
        * pass_mod
        * (0.76 + 0.34 * r_coastal)
    )

    # --- 2. Central Highlands (poleward/southern half of mainland, up to ~2,300 m) ---
    # Poleward half = lower y_km (more negative latitude, top of rotated map)
    highlands_y0 = y_south + 0.28 * (y_north - y_south)
    # Find the interior x-centroid of the poleward half of the mainland
    poleward_mask = mainland & (yy < (y_south + 0.45 * (y_north - y_south)))
    highlands_x0 = float(xx[poleward_mask].mean()) if np.any(poleward_mask) else valia_x_f

    # Broad plateau (600-1,100 m)
    r_plat = np.hypot((xx - highlands_x0) / 145.0, (yy - highlands_y0) / 120.0)
    plateau_env = np.exp(-0.5 * r_plat**2) * np.clip((dist_coast - 12.0) / 38.0, 0.0, 1.0)
    plateau_m = plateau_env * (760.0 + 260.0 * (0.5 + 0.5 * n_broad) + 120.0 * n_hills)

    # Volcanic-arc summit massif reaching ~2,150-2,300 m in the poleward highlands
    summit_r = np.hypot((xx - (highlands_x0 - 15.0)) / 70.0, (yy - (highlands_y0 - 10.0)) / 60.0)
    summit_env = np.exp(-0.5 * summit_r**2) * np.clip((dist_coast - 20.0) / 35.0, 0.0, 1.0)
    summit_m = summit_env * (850.0 + 680.0 * r_alpine)

    central_highlands = plateau_m + summit_m

    # --- 3. Mainland rolling background & Valia Basin ---
    # Gently undulating base terrain with lower shelf toward the east coast
    east_lowland_factor = np.clip(1.0 - np.maximum(0.0, (xx - valia_x_f) / 180.0), 0.25, 1.0)
    base_mainland = (
        180.0 * east_lowland_factor
        + 75.0 * n_broad
        + 45.0 * n_hills
        + 14.0 * n_fine
    )

    # Combine mainland topographic provinces smoothly (smooth max between coastal range & highlands)
    raw_mainland = base_mainland + np.maximum(coastal_range, central_highlands) + 0.25 * np.minimum(coastal_range, central_highlands)

    # Carve a natural lee-side basin around Valia opening eastward to the lowlands
    dx_basin = (xx - (valia_x_f + 22.0)) / 78.0
    dy_basin = (yy - valia_y_f) / 62.0
    basin_weight = np.exp(-0.5 * (dx_basin**2 + dy_basin**2))
    # Suppress basin carving on the windward crest itself
    basin_weight *= np.clip((dist_west_coast - (d_crest + 20.0)) / 35.0, 0.0, 1.0)

    basin_floor = (
        cfg.valia_target_elevation_m
        + 28.0 * n_hills
        + 10.0 * n_fine
        - 45.0 * np.clip((xx - valia_x_f) / 90.0, 0.0, 1.0)
    )
    mainland_dem = raw_mainland * (1.0 - 0.85 * basin_weight) + basin_floor * (0.85 * basin_weight)

    # Smooth coastal taper (steeper west coast, broader lowland shelf on east coast)
    west_side = np.clip(1.0 - dist_west_coast / 100.0, 0.0, 1.0)
    taper_km = 26.0 - 15.0 * west_side  # ~11 km on west coast, ~26 km on east plains
    coast_taper = 1.0 - np.exp(-dist_coast / taper_km)
    mainland_dem = mainland_dem * coast_taper

    # Fine-tune basin floor offset smoothly so Valia lands close to valia_target_elevation_m
    if mainland[valia_iy, valia_ix]:
        current_valia = float(mainland_dem[valia_iy, valia_ix])
        delta = cfg.valia_target_elevation_m - current_valia
        valia_patch = np.exp(-0.5 * (((xx - valia_x_f) / 48.0) ** 2 + ((yy - valia_y_f) / 48.0) ** 2))
        valia_patch *= coast_taper
        mainland_dem = mainland_dem + delta * valia_patch

    # Cap extreme summit peaks cleanly around 2,300 m via soft tanh compression above 2,050 m
    over = np.maximum(0.0, mainland_dem - 2050.0)
    mainland_dem = np.where(mainland_dem > 2050.0, 2050.0 + 250.0 * np.tanh(over / 250.0), mainland_dem)

    # --- 4. Other islands (area-scaled low hills: 100-600 m) ---
    dem = np.zeros_like(xx, dtype=np.float64)
    dem[mainland] = np.maximum(1.0, mainland_dem[mainland])

    cell_area = frame.cell_area_km2()
    for info in mask_res.islands:
        if info.is_mainland:
            continue
        isl_mask = mask_res.island_labels == info.label_id
        # Scale peak relief smoothly with sqrt(area) into [100, 600] m
        target_peak = float(np.clip(100.0 + 480.0 * np.sqrt(info.area_km2 / 35000.0), 100.0, 600.0))
        d_isl = ndimage.distance_transform_edt(isl_mask) * dx
        d_max = max(float(d_isl[isl_mask].max()), 1.0)
        shape = np.sqrt(np.clip(d_isl / d_max, 0.0, 1.0))
        relief = target_peak * shape * (0.45 + 0.55 * r_coastal) + 12.0 * n_fine
        dem[isl_mask] = np.maximum(1.0, relief[isl_mask])

    dem[~land] = 0.0
    return dem.astype(np.float32), west_coast_mask
