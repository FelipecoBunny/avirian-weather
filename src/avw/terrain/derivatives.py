"""Derived topographic rasters for Phase 3 physics modules.

Computes:
  - slope_rad, aspect_rad (compass radians clockwise from North)
  - TPI (Topographic Position Index) at 3 km, 15 km, and 45 km radii
  - dist_to_coast_km
  - upwind_fetch_km for 16 wind-FROM compass sectors (0, 22.5, ..., 337.5 deg)
  - sky_view_factor (Dozier & Frew 1990 horizon-angle approximation)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from avw.geo import GeoFrame

NUM_WIND_SECTORS: int = 16
WIND_SECTOR_AZIMUTHS_DEG: NDArray[np.float32] = np.arange(0.0, 360.0, 22.5, dtype=np.float32)


@dataclass(frozen=True)
class DerivedRasters:
    """All static geometric rasters needed by downstream physics."""

    slope_rad: NDArray[np.float32]
    aspect_rad: NDArray[np.float32]
    tpi_3km: NDArray[np.float32]
    tpi_15km: NDArray[np.float32]
    tpi_45km: NDArray[np.float32]
    dist_to_coast_km: NDArray[np.float32]
    upwind_fetch_km: NDArray[np.float32]  # shape (16, ny, nx)
    sky_view_factor: NDArray[np.float32]  # shape (ny, nx), [0, 1]


def compute_slope_aspect(
    dem_m: NDArray[np.float32],
    grid_spacing_km: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute terrain slope and downslope aspect (0=North, pi/2=East)."""
    d_m = grid_spacing_km * 1000.0
    # axis 0 is y (South->North), axis 1 is x (West->East)
    dz_dy, dz_dx = np.gradient(dem_m.astype(np.float64), d_m, d_m)
    grad_mag = np.hypot(dz_dx, dz_dy)
    slope = np.arctan(grad_mag)
    # Downslope direction vector is (-dz_dx, -dz_dy); compass angle clockwise from North
    aspect = np.mod(np.arctan2(-dz_dx, -dz_dy), 2.0 * np.pi)
    return slope.astype(np.float32), aspect.astype(np.float32)


def compute_tpi(
    dem_m: NDArray[np.float32],
    land_mask: NDArray[np.bool_],
    radius_km: float,
    grid_spacing_km: float,
) -> NDArray[np.float32]:
    """Compute land-normalized Topographic Position Index (z - local mean z).

    Positive values indicate ridges/peaks; negative values indicate basins/valleys.
    """
    size = max(3, int(round(2.0 * radius_km / grid_spacing_km)) | 1)
    weights = land_mask.astype(np.float64)
    z_sum = ndimage.uniform_filter(dem_m.astype(np.float64) * weights, size=size, mode="constant", cval=0.0)
    w_sum = ndimage.uniform_filter(weights, size=size, mode="constant", cval=0.0)
    local_mean = np.divide(z_sum, w_sum, out=np.zeros_like(z_sum), where=w_sum > 1e-9)
    tpi = np.where(land_mask, dem_m - local_mean, 0.0)
    return tpi.astype(np.float32)


def compute_upwind_fetch_16(
    land_mask: NDArray[np.bool_],
    grid_spacing_km: float,
    max_fetch_km: float = 500.0,
) -> NDArray[np.float32]:
    """Compute continuous over-land fetch (km) from the upwind coast for 16 sectors.

    Sector s corresponds to meteorological wind-FROM azimuth `s * 22.5` degrees
    (0° = wind from North, 270° = westerly wind from West). Walking in the upwind
    direction measures how far an air parcel traveled over land to reach (iy, ix).
    """
    ny, nx = land_mask.shape
    fetch = np.zeros((NUM_WIND_SECTORS, ny, nx), dtype=np.float32)
    ly, lx = np.nonzero(land_mask)
    ly_f = ly.astype(np.float64)
    lx_f = lx.astype(np.float64)
    max_steps = int(round(max_fetch_km / grid_spacing_km))

    for s, az_deg in enumerate(WIND_SECTOR_AZIMUTHS_DEG.tolist()):
        az_rad = np.deg2rad(az_deg)
        # Upwind unit step on grid: +x is East (sin az), +y is North (cos az)
        step_x = float(np.sin(az_rad))
        step_y = float(np.cos(az_rad))

        active = np.ones(ly.size, dtype=bool)
        dist_steps = np.zeros(ly.size, dtype=np.float32)

        for step in range(1, max_steps + 1):
            if not np.any(active):
                break
            idx_act = np.flatnonzero(active)
            sx = np.rint(lx_f[idx_act] + step * step_x).astype(np.int32)
            sy = np.rint(ly_f[idx_act] + step * step_y).astype(np.int32)

            in_bounds = (sx >= 0) & (sx < nx) & (sy >= 0) & (sy < ny)
            still_land = np.zeros(idx_act.size, dtype=bool)
            ib = np.flatnonzero(in_bounds)
            if ib.size > 0:
                still_land[ib] = land_mask[sy[ib], sx[ib]]

            hit_ocean = ~still_land
            if np.any(hit_ocean):
                done_idx = idx_act[hit_ocean]
                dist_steps[done_idx] = float(step - 1)
                active[done_idx] = False

        if np.any(active):
            dist_steps[active] = float(max_steps)

        fetch[s, ly, lx] = dist_steps * float(grid_spacing_km)

    return fetch


def compute_sky_view_factor(
    dem_m: NDArray[np.float32],
    land_mask: NDArray[np.bool_],
    grid_spacing_km: float,
    num_azimuths: int = 16,
) -> NDArray[np.float32]:
    """Compute horizon-based Sky-View Factor (SVF) in [0, 1] on land cells.

    SVF = 1.0 on a flat open plain; lower in deep valleys or beside steep cliffs.
    """
    ny, nx = dem_m.shape
    svf = np.ones((ny, nx), dtype=np.float32)
    ly, lx = np.nonzero(land_mask)
    z0 = dem_m[ly, lx].astype(np.float64)
    ly_f = ly.astype(np.float64)
    lx_f = lx.astype(np.float64)

    # Logarithmic search radii in grid cells (1 km out to 25 km)
    radii_cells = (1, 2, 3, 5, 8, 12, 18, 25)
    azimuths = np.linspace(0.0, 2.0 * np.pi, num_azimuths, endpoint=False)
    cos2_sum = np.zeros(ly.size, dtype=np.float64)

    for az in azimuths:
        dx_u = float(np.sin(az))
        dy_u = float(np.cos(az))
        max_tan = np.zeros(ly.size, dtype=np.float64)
        for r_cell in radii_cells:
            sx = np.clip(np.rint(lx_f + r_cell * dx_u).astype(np.int32), 0, nx - 1)
            sy = np.clip(np.rint(ly_f + r_cell * dy_u).astype(np.int32), 0, ny - 1)
            dz = dem_m[sy, sx].astype(np.float64) - z0
            dist_m = r_cell * grid_spacing_km * 1000.0
            tan_h = dz / dist_m
            np.maximum(max_tan, tan_h, out=max_tan)
        # cos^2(arctan(t)) = 1 / (1 + t^2)
        cos2_sum += 1.0 / (1.0 + max_tan * max_tan)

    svf[ly, lx] = (cos2_sum / num_azimuths).astype(np.float32)
    return svf


def compute_derived_rasters(
    frame: GeoFrame,
    dem_m: NDArray[np.float32],
    land_mask: NDArray[np.bool_],
) -> DerivedRasters:
    """Build all static topographic derivatives on the 1 km grid."""
    dx = frame.grid_spacing_km
    slope, aspect = compute_slope_aspect(dem_m, dx)
    tpi_3 = compute_tpi(dem_m, land_mask, 3.0, dx)
    tpi_15 = compute_tpi(dem_m, land_mask, 15.0, dx)
    tpi_45 = compute_tpi(dem_m, land_mask, 45.0, dx)
    dist_coast = (ndimage.distance_transform_edt(land_mask) * dx).astype(np.float32)
    fetch = compute_upwind_fetch_16(land_mask, dx)
    svf = compute_sky_view_factor(dem_m, land_mask, dx)

    return DerivedRasters(
        slope_rad=slope,
        aspect_rad=aspect,
        tpi_3km=tpi_3,
        tpi_15km=tpi_15,
        tpi_45km=tpi_45,
        dist_to_coast_km=dist_coast,
        upwind_fetch_km=fetch,
        sky_view_factor=svf,
    )
