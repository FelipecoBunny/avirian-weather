"""Depression filling, lakes, D8 flow accumulation, and GeoJSON river export.

Uses the Priority-Flood algorithm (Barnes, Lehman & Mulla 2014):
  - Starts from ocean/coastal outlets and floods inward in ascending elevation
    order. Any closed inland basin is raised to its spill elevation (marking
    lakes), plus a tiny downhill epsilon so flat surfaces still drain cleanly.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from avw.geo import GeoFrame

# D8 neighbor offsets: (dy, dx, step_distance_factor)
_D8_OFFSETS: tuple[tuple[int, int, float], ...] = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, 1.41421356237),
    (-1, 1, 1.41421356237),
    (1, -1, 1.41421356237),
    (1, 1, 1.41421356237),
)


@dataclass(frozen=True)
class HydrologyResult:
    """Outputs of hydrological conditioning and river tracing."""

    filled_dem_m: NDArray[np.float32]
    lake_mask: NDArray[np.bool_]
    flow_acc_km2: NDArray[np.float32]
    flow_dir_idx: NDArray[np.int32]  # flat downstream pixel index, -1 for ocean/outlet
    rivers_geojson: dict


def priority_flood_fill(
    dem_m: NDArray[np.float32],
    land_mask: NDArray[np.bool_],
    epsilon: float = 1e-4,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fill DEM depressions via Priority-Flood.

    Returns:
        filled_flat: exact spill elevation (used to detect lakes).
        filled_eps: spill elevation with tiny downhill gradient (for D8 routing).
    """
    ny, nx = dem_m.shape
    raw = dem_m.astype(np.float64)
    filled_flat = raw.copy()
    filled_eps = raw.copy()

    visited = bytearray(ny * nx)
    heap: list[tuple[float, int]] = []

    # Seed the priority queue with ocean pixels bordering land and map-edge land pixels.
    ocean_border = (~land_mask) & ndimage.binary_dilation(land_mask, structure=np.ones((3, 3)))
    seed_mask = ocean_border.copy()
    seed_mask[0, :] |= land_mask[0, :]
    seed_mask[-1, :] |= land_mask[-1, :]
    seed_mask[:, 0] |= land_mask[:, 0]
    seed_mask[:, -1] |= land_mask[:, -1]

    sy, sx = np.nonzero(seed_mask)
    for r, c in zip(sy.tolist(), sx.tolist()):
        idx = r * nx + c
        visited[idx] = 1
        val = 0.0 if not land_mask[r, c] else float(raw[r, c])
        filled_flat[r, c] = val
        filled_eps[r, c] = val
        heapq.heappush(heap, (val, idx))

    # Pre-extract flat views for fast inner-loop indexing
    flat_raw = raw.ravel()
    flat_fill = filled_flat.ravel()
    flat_eps = filled_eps.ravel()
    flat_land = land_mask.ravel()
    d8_rc = tuple((dr, dc) for dr, dc, _ in _D8_OFFSETS)

    while heap:
        z_eps, idx = heapq.heappop(heap)
        r, c = divmod(idx, nx)
        z_flat = flat_fill[idx]

        for dr, dc in d8_rc:
            nr = r + dr
            nc = c + dc
            if 0 <= nr < ny and 0 <= nc < nx:
                nidx = nr * nx + nc
                if visited[nidx] or not flat_land[nidx]:
                    continue
                visited[nidx] = 1
                nz = float(flat_raw[nidx])
                nf_flat = z_flat if nz < z_flat else nz
                nf_eps = z_eps + epsilon if nz <= z_eps + epsilon else nz
                flat_fill[nidx] = nf_flat
                flat_eps[nidx] = nf_eps
                heapq.heappush(heap, (nf_eps, nidx))

    return filled_flat, filled_eps


def compute_d8_flow(
    filled_eps: NDArray[np.float64],
    land_mask: NDArray[np.bool_],
    cell_area_km2: float,
) -> tuple[NDArray[np.int32], NDArray[np.float32]]:
    """Compute steepest-descent D8 downstream index and drainage area (km^2)."""
    ny, nx = filled_eps.shape
    flow_dir = np.full((ny, nx), -1, dtype=np.int32)
    best_slope = np.full((ny, nx), 0.0, dtype=np.float64)

    for dy, dx, dist in _D8_OFFSETS:
        r0 = max(0, -dy)
        r1 = ny - max(0, dy)
        c0 = max(0, -dx)
        c1 = nx - max(0, dx)

        nr0, nr1 = r0 + dy, r1 + dy
        nc0, nc1 = c0 + dx, c1 + dx

        slope = (filled_eps[r0:r1, c0:c1] - filled_eps[nr0:nr1, nc0:nc1]) / dist
        better = land_mask[r0:r1, c0:c1] & (slope > best_slope[r0:r1, c0:c1])
        if np.any(better):
            sub_dir = flow_dir[r0:r1, c0:c1]
            sub_slope = best_slope[r0:r1, c0:c1]
            nr_grid, nc_grid = np.meshgrid(
                np.arange(nr0, nr1, dtype=np.int32),
                np.arange(nc0, nc1, dtype=np.int32),
                indexing="ij",
            )
            target_idx = nr_grid * nx + nc_grid
            sub_dir[better] = target_idx[better]
            sub_slope[better] = slope[better]

    # Accumulate drainage area from highest filled elevation downward
    acc = np.where(land_mask, cell_area_km2, 0.0).astype(np.float64).ravel()
    flat_dir = flow_dir.ravel()
    land_indices = np.flatnonzero(land_mask.ravel())
    order = land_indices[np.argsort(filled_eps.ravel()[land_indices])[::-1]]

    for idx in order.tolist():
        nxt = int(flat_dir[idx])
        if nxt >= 0:
            acc[nxt] += acc[idx]

    return flow_dir, acc.reshape(ny, nx).astype(np.float32)


def trace_rivers_geojson(
    frame: GeoFrame,
    flow_dir: NDArray[np.int32],
    flow_acc_km2: NDArray[np.float32],
    land_mask: NDArray[np.bool_],
    min_drainage_km2: float = 150.0,
) -> dict:
    """Trace connected river segments above `min_drainage_km2` into GeoJSON."""
    ny, nx = flow_acc_km2.shape
    river_mask = land_mask & (flow_acc_km2 >= min_drainage_km2)
    flat_river = river_mask.ravel()
    flat_dir = flow_dir.ravel()
    flat_acc = flow_acc_km2.ravel()

    # Count upstream river inflows to identify headwaters and confluences
    inflow_count = np.zeros(ny * nx, dtype=np.int32)
    river_indices = np.flatnonzero(flat_river)
    for idx in river_indices.tolist():
        nxt = int(flat_dir[idx])
        if nxt >= 0 and flat_river[nxt]:
            inflow_count[nxt] += 1

    # Start segments at headwaters (inflow == 0) and confluences (inflow >= 2)
    starts = [int(i) for i in river_indices.tolist() if inflow_count[i] != 1]
    starts.sort()  # deterministic feature ordering

    lat_2d, lon_2d = frame.grid_latlon_2d()
    flat_lat = lat_2d.ravel()
    flat_lon = lon_2d.ravel()

    features: list[dict] = []
    for seg_id, start in enumerate(starts, start=1):
        coords: list[list[float]] = []
        curr = start
        max_acc = float(flat_acc[curr])
        seen_steps = 0
        while curr >= 0 and seen_steps < ny * nx:
            coords.append([round(float(flat_lon[curr]), 5), round(float(flat_lat[curr]), 5)])
            max_acc = max(max_acc, float(flat_acc[curr]))
            nxt = int(flat_dir[curr])
            seen_steps += 1
            if nxt < 0:
                break
            if not land_mask.ravel()[nxt]:
                coords.append([round(float(flat_lon[nxt]), 5), round(float(flat_lat[nxt]), 5)])
                break
            if nxt != start and inflow_count[nxt] >= 2:
                coords.append([round(float(flat_lon[nxt]), 5), round(float(flat_lat[nxt]), 5)])
                break
            curr = nxt

        if len(coords) >= 2:
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "id": seg_id,
                        "max_drainage_km2": round(max_acc, 1),
                    },
                    "geometry": {
                        "type": "LineString",
                        "coordinates": coords,
                    },
                }
            )

    return {"type": "FeatureCollection", "features": features}


def build_hydrology(
    frame: GeoFrame,
    dem_m: NDArray[np.float32],
    land_mask: NDArray[np.bool_],
    lake_depth_threshold_m: float = 2.0,
    min_lake_cells: int = 3,
    min_river_drainage_km2: float = 150.0,
) -> HydrologyResult:
    """Run full depression fill, lake detection, D8 flow, and river GeoJSON export."""
    filled_flat, filled_eps = priority_flood_fill(dem_m, land_mask)
    depression_depth = filled_flat - dem_m.astype(np.float64)
    raw_lakes = land_mask & (depression_depth >= lake_depth_threshold_m)

    # Keep only lakes meeting the minimum contiguous area
    lbl, n_lakes = ndimage.label(raw_lakes)
    if n_lakes > 0:
        sizes = np.bincount(lbl.ravel())
        keep = sizes >= min_lake_cells
        keep[0] = False
        lake_mask = keep[lbl]
    else:
        lake_mask = raw_lakes

    flow_dir, flow_acc = compute_d8_flow(filled_eps, land_mask, frame.cell_area_km2())
    rivers_geojson = trace_rivers_geojson(
        frame, flow_dir, flow_acc, land_mask, min_drainage_km2=min_river_drainage_km2
    )

    return HydrologyResult(
        filled_dem_m=filled_flat.astype(np.float32),
        lake_mask=lake_mask,
        flow_acc_km2=flow_acc,
        flow_dir_idx=flow_dir,
        rivers_geojson=rivers_geojson,
    )


def save_rivers_geojson(geojson: dict, path: str | Path) -> None:
    """Write river network GeoJSON deterministically with sorted keys."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(geojson, sort_keys=True, indent=2) + "\n", encoding="utf-8")
