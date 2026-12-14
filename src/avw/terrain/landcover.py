"""Land-cover classification and surface physical properties for Avirian.

Classes:
  0: ocean
  1: pasture_grass      (leeward lowlands, Valia basin, drier plains)
  2: temperate_forest   (windward lowlands & moist slopes below treeline)
  3: tussock_alpine     (above treeline ~1,000 m to ~1,600 m)
  4: bare_rock          (above ~1,600 m or steep cliffs)
  5: wetland            (estuaries, flat coastal marshes, lakes/river floodplains)
  6: urban              (Valia city footprint)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from avw.geo import GeoFrame
from avw.rng import fbm_2d, keyed

CLASS_NAMES: tuple[str, ...] = (
    "ocean",
    "pasture_grass",
    "temperate_forest",
    "tussock_alpine",
    "bare_rock",
    "wetland",
    "urban",
)

# Physical lookup tables indexed by land-cover class ID:
#   z0_m: aerodynamic roughness length (m)
#   albedo: broadband snow-free shortwave albedo (0-1)
#   thermal_inertia: surface thermal inertia (J m^-2 K^-1 s^-1/2)
#   soil_moisture_init: climatological soil wetness fraction (0-1)
CLASS_Z0_M = np.array([0.0002, 0.05, 1.00, 0.12, 0.15, 0.08, 0.80], dtype=np.float32)
CLASS_ALBEDO = np.array([0.07, 0.22, 0.14, 0.20, 0.28, 0.12, 0.16], dtype=np.float32)
CLASS_THERMAL_INERTIA = np.array([1600.0, 1150.0, 1450.0, 1000.0, 2100.0, 1750.0, 1800.0], dtype=np.float32)
CLASS_SOIL_MOISTURE = np.array([1.00, 0.55, 0.78, 0.60, 0.15, 0.95, 0.25], dtype=np.float32)


@dataclass(frozen=True)
class LandCoverResult:
    """Classified land cover and corresponding surface parameter rasters."""

    land_cover: NDArray[np.uint8]
    z0_m: NDArray[np.float32]
    albedo: NDArray[np.float32]
    thermal_inertia: NDArray[np.float32]
    soil_moisture_init: NDArray[np.float32]


def classify_land_cover(
    frame: GeoFrame,
    land_mask: NDArray[np.bool_],
    dem_m: NDArray[np.float32],
    slope_rad: NDArray[np.float32],
    west_coast_mask: NDArray[np.bool_],
    lake_mask: NDArray[np.bool_],
    flow_acc_km2: NDArray[np.float32],
    cities: list[dict],
    seed: int,
    crest_distance_km: float = 48.0,
) -> LandCoverResult:
    """Assign physically consistent land-cover classes across the 1 km grid."""
    xx, yy = frame.grid_xy_2d()
    dx = frame.grid_spacing_km

    dist_west = ndimage.distance_transform_edt(~west_coast_mask) * dx
    dist_coast = ndimage.distance_transform_edt(land_mask) * dx

    # Natural treeline variation (+/- 80 m) and moist/dry boundary jitter
    eco_noise = fbm_2d(xx / 35.0, yy / 35.0, keyed(seed, 501), octaves=4)
    treeline_m = 1000.0 + 75.0 * eco_noise - 45.0 * (yy < 0.0).astype(np.float64)
    rockline_m = 1600.0 + 80.0 * eco_noise

    # Start all land as pasture/grass (class 1)
    lc = np.zeros(dem_m.shape, dtype=np.uint8)
    lc[land_mask] = 1

    # Temperate forest (class 2): windward slopes & moist outer islands below treeline
    windward_moist = (dist_west < (crest_distance_km + 24.0 + 18.0 * eco_noise)) | (
        (dist_coast < 18.0) & (eco_noise > 0.15)
    )
    forest = land_mask & (dem_m < treeline_m) & windward_moist
    lc[forest] = 2

    # Tussock / alpine (class 3): above treeline up to rockline
    alpine = land_mask & (dem_m >= treeline_m) & (dem_m < rockline_m)
    lc[alpine] = 3

    # Bare rock (class 4): above ~1,600 m or steep rocky cliffs (> 32 deg above 700 m)
    steep_rock = (slope_rad > np.deg2rad(32.0)) & (dem_m > 700.0)
    rock = land_mask & ((dem_m >= rockline_m) | steep_rock)
    lc[rock] = 4

    # Wetland (class 5): lakes, estuaries, and flat low-elevation major river mouths
    estuary = (
        land_mask
        & (dem_m < 35.0)
        & (slope_rad < np.deg2rad(1.2))
        & ((flow_acc_km2 >= 250.0) | ((dist_coast <= 5.0) & (dist_west > 120.0) & (eco_noise > 0.2)))
    )
    lc[land_mask & (lake_mask | estuary)] = 5

    # Urban patches (class 6): compact footprints around configured cities
    urban_noise = fbm_2d(xx / 6.0, yy / 6.0, keyed(seed, 502), octaves=3)
    for city in cities:
        cu, cv = city["mapUV"]
        cx, cy = frame.uv_to_xy_km(cu, cv)
        radius = float(city.get("urbanRadiusKm", 6.0))
        dist_city = np.hypot(xx - float(cx), yy - float(cy))
        eff_radius = radius * (1.0 + 0.25 * urban_noise)
        lc[land_mask & (dist_city <= eff_radius)] = 6

    lc[~land_mask] = 0

    return LandCoverResult(
        land_cover=lc,
        z0_m=CLASS_Z0_M[lc],
        albedo=CLASS_ALBEDO[lc],
        thermal_inertia=CLASS_THERMAL_INERTIA[lc],
        soil_moisture_init=CLASS_SOIL_MOISTURE[lc],
    )
