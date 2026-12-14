"""Extract the land mask, islands, and internal regions from borders_map.png.

How it works in plain language:
1. Blank out any configured corner watermark (e.g. the tiny icon at top-left).
2. Threshold the thick black coastline pixels and seal 1-2 px anti-aliasing gaps.
3. Flood-fill the ocean starting from the outer edge of the image.
4. Everything the ocean cannot reach is land (including thinner grey region
   borders and small islands).
5. Flip horizontally to convert from map orientation (East=left, South=top) to
   standard grid orientation (West=left, South=top -> iy=0 South, ix=0 West)
   and area-resample onto the 1 km simulation grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from avw.geo import GeoFrame


@dataclass(frozen=True)
class IslandInfo:
    """Summary metrics for one connected landmass on the 1 km grid."""

    label_id: int
    area_km2: float
    centroid_lat: float
    centroid_lon: float
    centroid_u: float
    centroid_v: float
    is_mainland: bool


@dataclass(frozen=True)
class MaskResult:
    """Outputs of Phase 1 step 1-2 land-mask and region extraction."""

    frame: GeoFrame
    land_mask: NDArray[np.bool_]        # (ny, nx) 1 km grid
    island_labels: NDArray[np.int32]    # (ny, nx) 0=ocean, 1..K=islands
    mainland_mask: NDArray[np.bool_]    # (ny, nx) largest island
    region_labels: NDArray[np.int32]    # (ny, nx) internal mainland regions (0 outside)
    islands: list[IslandInfo]
    land_bbox_latlon: dict[str, float]
    native_land_area_km2: float
    grid_land_area_km2: float


def _disk_structure(radius: int) -> NDArray[np.bool_]:
    """Return a circular binary structuring element."""
    if radius <= 0:
        return np.ones((1, 1), dtype=bool)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (xx * xx + yy * yy) <= radius * radius


def _resample_mask_to_grid(
    native_mask_map_orient: NDArray[np.bool_],
    ny: int,
    nx: int,
) -> NDArray[np.bool_]:
    """Convert map-oriented native mask to (ny, nx) standard grid orientation.

    Flipping horizontally maps col=0 (East) -> ix=nx-1 (East) and col=W-1 (West)
    -> ix=0 (West), while row=0 (South) stays at iy=0 (South).
    """
    std_native = native_mask_map_orient[:, ::-1].astype(np.float32)
    zoom_y = ny / std_native.shape[0]
    zoom_x = nx / std_native.shape[1]
    resampled = ndimage.zoom(std_native, (zoom_y, zoom_x), order=1)
    # Guarantee exact shape despite floating-point rounding
    resampled = resampled[:ny, :nx]
    return resampled >= 0.45


def extract_land_mask(
    image_path: str | Path,
    map_width_km: float,
    center_lat: float,
    center_lon: float,
    grid_spacing_km: float = 1.0,
    artifact_masks_uv: list[list[float]] | None = None,
    coastline_gray_threshold: int = 115,
    region_border_gray_threshold: int = 215,
    coastline_closing_radius_px: int = 2,
) -> MaskResult:
    """Load borders_map.png and build the 1 km land mask and island catalog."""
    img = Image.open(image_path).convert("L")
    gray = np.asarray(img, dtype=np.uint8).copy()
    h_px, w_px = gray.shape

    frame = GeoFrame.from_image_size(
        img_width_px=w_px,
        img_height_px=h_px,
        map_width_km=map_width_km,
        center_lat=center_lat,
        center_lon=center_lon,
        grid_spacing_km=grid_spacing_km,
    )

    # 1. Remove configured non-geographic corner marks (e.g. export icon).
    for box in artifact_masks_uv or []:
        u0, v0, u1, v1 = box
        c0 = max(0, int(round(u0 * w_px)))
        c1 = min(w_px, int(round(u1 * w_px)))
        r0 = max(0, int(round(v0 * h_px)))
        r1 = min(h_px, int(round(v1 * h_px)))
        gray[r0:r1, c0:c1] = 255

    # 2. Threshold thick black coastlines and close tiny gaps.
    coast_px = gray < coastline_gray_threshold
    if coastline_closing_radius_px > 0:
        coast_closed = ndimage.binary_closing(
            coast_px, structure=_disk_structure(coastline_closing_radius_px)
        )
    else:
        coast_closed = coast_px

    # 3. Pad with a 1-px ocean frame and flood-fill exterior ocean from (0, 0).
    padded = np.pad(coast_closed, pad_width=1, mode="constant", constant_values=False)
    open_space = ~padded
    labeled_ocean, _ = ndimage.label(open_space)  # 4-connected by default
    ocean_label = labeled_ocean[0, 0]
    ocean_px = (labeled_ocean == ocean_label)[1:-1, 1:-1]
    land_native = ~ocean_px

    # 4. Extract internal region labels at native resolution for city verification.
    # Both coastline and thinner grey region borders are darker than the white interior.
    all_lines = gray < region_border_gray_threshold
    all_lines = ndimage.binary_dilation(all_lines, structure=_disk_structure(1))
    interior_open = land_native & (~all_lines)
    raw_regions, _ = ndimage.label(interior_open)
    # Assign line pixels inside land to their nearest region via distance transform.
    _, nearest_idx = ndimage.distance_transform_edt(raw_regions == 0, return_indices=True)
    filled_regions_native = np.where(
        land_native, raw_regions[nearest_idx[0], nearest_idx[1]], 0
    ).astype(np.int32)

    # 5. Resample land mask and region IDs onto the 1 km standard grid.
    land_grid = _resample_mask_to_grid(land_native, frame.ny, frame.nx)

    # Nearest-neighbor resampling for categorical region IDs (flipped horizontally).
    reg_std = filled_regions_native[:, ::-1]
    ry = np.clip(np.round(np.linspace(0, h_px - 1, frame.ny)).astype(int), 0, h_px - 1)
    rx = np.clip(np.round(np.linspace(0, w_px - 1, frame.nx)).astype(int), 0, w_px - 1)
    region_grid = np.where(land_grid, reg_std[np.ix_(ry, rx)], 0).astype(np.int32)

    # 6. Label connected islands on the 1 km grid (8-connected).
    struct8 = np.ones((3, 3), dtype=bool)
    raw_islands, num_islands = ndimage.label(land_grid, structure=struct8)
    cell_area = frame.cell_area_km2()

    counts = np.bincount(raw_islands.ravel())
    # Sort island IDs by descending area (label 1 = mainland).
    order = np.argsort(counts[1:])[::-1] + 1
    remap = np.zeros(num_islands + 1, dtype=np.int32)
    for new_id, old_id in enumerate(order, start=1):
        remap[old_id] = new_id
    island_labels = remap[raw_islands]
    mainland_mask = island_labels == 1
    region_grid = np.where(mainland_mask, region_grid, 0)

    lat_2d, lon_2d = frame.grid_latlon_2d()
    islands: list[IslandInfo] = []
    for iid in range(1, num_islands + 1):
        mask_i = island_labels == iid
        area = float(mask_i.sum()) * cell_area
        c_lat = float(lat_2d[mask_i].mean())
        c_lon = float(lon_2d[mask_i].mean())
        c_u, c_v = frame.latlon_to_uv(c_lat, c_lon)
        islands.append(
            IslandInfo(
                label_id=iid,
                area_km2=area,
                centroid_lat=c_lat,
                centroid_lon=c_lon,
                centroid_u=c_u,
                centroid_v=c_v,
                is_mainland=(iid == 1),
            )
        )

    land_bbox = {
        "lat_south": float(lat_2d[land_grid].min()),
        "lat_north": float(lat_2d[land_grid].max()),
        "lon_west": float(lon_2d[land_grid].min()),
        "lon_east": float(lon_2d[land_grid].max()),
    }

    native_area = float(land_native.sum()) * frame.pixel_km_x * frame.pixel_km_y
    grid_area = float(land_grid.sum()) * cell_area

    return MaskResult(
        frame=frame,
        land_mask=land_grid,
        island_labels=island_labels,
        mainland_mask=mainland_mask,
        region_labels=region_grid,
        islands=islands,
        land_bbox_latlon=land_bbox,
        native_land_area_km2=native_area,
        grid_land_area_km2=grid_area,
    )


def verify_city_placement(
    mask_res: MaskResult,
    u: float,
    v: float,
) -> dict[str, float | bool | int]:
    """Verify a city's provisional (u, v) sits on mainland inside its coastal region."""
    frame = mask_res.frame
    iy, ix = frame.uv_to_index(u, v)
    on_land = bool(mask_res.land_mask[iy, ix])
    on_mainland = bool(mask_res.mainland_mask[iy, ix])
    region_id = int(mask_res.region_labels[iy, ix])

    # Nearest coast distance on the 1 km grid
    dist_grid = ndimage.distance_transform_edt(mask_res.land_mask) * frame.grid_spacing_km
    dist_nearest_coast_km = float(dist_grid[iy, ix])

    # Walk strictly westward (-x direction, decreasing ix) to reach mainland's west coast
    west_coast_ix: int | None = None
    for jx in range(ix, -1, -1):
        if not mask_res.mainland_mask[iy, jx]:
            west_coast_ix = jx + 1
            break
    dist_west_coast_km = (
        float(frame.x_km[ix] - frame.x_km[west_coast_ix])
        if west_coast_ix is not None
        else float("nan")
    )

    # Check whether the city's region borders the mainland west coast
    touches_west_coast = False
    if region_id > 0:
        reg_mask = mask_res.region_labels == region_id
        # A region pixel touches the west coast if the pixel immediately west is ocean
        ocean_to_west = np.zeros_like(reg_mask)
        ocean_to_west[:, 1:] = ~mask_res.mainland_mask[:, :-1]
        touches_west_coast = bool(np.any(reg_mask & ocean_to_west))

    lat, lon = frame.uv_to_latlon(u, v)
    return {
        "iy": iy,
        "ix": ix,
        "lat": lat,
        "lon": lon,
        "on_land": on_land,
        "on_mainland": on_mainland,
        "region_label_detected": region_id,
        "region_touches_west_coast": touches_west_coast,
        "dist_nearest_coast_km": dist_nearest_coast_km,
        "dist_west_coast_km": dist_west_coast_km,
    }