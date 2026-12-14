"""Geographic coordinate frame and projections for Avirian.

Map convention (borders_map.png):
  - Rotated 180°: top = South, bottom = North, left = East, right = West.
  - Normalized image coordinates: u in [0, 1] left->right (East->West),
    v in [0, 1] top->bottom (South->North).

Internal simulation grid convention:
  - Standard meteorological Cartesian axes in km relative to image centre:
    x_km increases West -> East; y_km increases South -> North.
  - Array layout is (ny, nx) where iy=0 is South and ix=0 is West.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

EARTH_RADIUS_KM: float = 6371.0088
KM_PER_DEG_LAT: float = math.pi * EARTH_RADIUS_KM / 180.0


@dataclass(frozen=True)
class GeoFrame:
    """Immutable geographic frame derived dynamically from the map image size."""

    img_width_px: int
    img_height_px: int
    map_width_km: float
    map_height_km: float
    center_lat: float
    center_lon: float
    grid_spacing_km: float
    nx: int
    ny: int
    x_km: NDArray[np.float64]  # shape (nx,), West -> East
    y_km: NDArray[np.float64]  # shape (ny,), South -> North

    @property
    def km_per_deg_lon(self) -> float:
        return KM_PER_DEG_LAT * math.cos(math.radians(self.center_lat))

    @property
    def pixel_km_x(self) -> float:
        return self.map_width_km / float(self.img_width_px)

    @property
    def pixel_km_y(self) -> float:
        return self.map_height_km / float(self.img_height_px)

    @classmethod
    def from_image_size(
        cls,
        img_width_px: int,
        img_height_px: int,
        map_width_km: float,
        center_lat: float,
        center_lon: float,
        grid_spacing_km: float = 1.0,
    ) -> GeoFrame:
        """Build a GeoFrame reading aspect ratio directly from the image size."""
        if img_width_px <= 0 or img_height_px <= 0:
            raise ValueError("Image dimensions must be positive.")
        if map_width_km <= 0 or grid_spacing_km <= 0:
            raise ValueError("Map width and grid spacing must be positive.")

        map_height_km = map_width_km * (img_height_px / img_width_px)
        nx = max(2, int(round(map_width_km / grid_spacing_km)))
        ny = max(2, int(round(map_height_km / grid_spacing_km)))

        dx = map_width_km / nx
        dy = map_height_km / ny
        x_km = np.linspace(-0.5 * map_width_km + 0.5 * dx, 0.5 * map_width_km - 0.5 * dx, nx)
        y_km = np.linspace(-0.5 * map_height_km + 0.5 * dy, 0.5 * map_height_km - 0.5 * dy, ny)

        return cls(
            img_width_px=img_width_px,
            img_height_px=img_height_px,
            map_width_km=map_width_km,
            map_height_km=map_height_km,
            center_lat=center_lat,
            center_lon=center_lon,
            grid_spacing_km=grid_spacing_km,
            nx=nx,
            ny=ny,
            x_km=x_km,
            y_km=y_km,
        )

    def uv_to_xy_km(self, u: float | NDArray[np.float64], v: float | NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Convert normalized map coordinates (u, v) to east/north km."""
        u_arr = np.asarray(u, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        # u=0 is East (+x), u=1 is West (-x); v=0 is South (-y), v=1 is North (+y)
        x = (0.5 - u_arr) * self.map_width_km
        y = (v_arr - 0.5) * self.map_height_km
        return x, y

    def xy_km_to_uv(self, x_km: float | NDArray[np.float64], y_km: float | NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Convert east/north km back to normalized map (u, v)."""
        x_arr = np.asarray(x_km, dtype=np.float64)
        y_arr = np.asarray(y_km, dtype=np.float64)
        u = 0.5 - x_arr / self.map_width_km
        v = 0.5 + y_arr / self.map_height_km
        return u, v

    def xy_km_to_latlon(self, x_km: float | NDArray[np.float64], y_km: float | NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Convert east/north km to (lat, lon) in decimal degrees."""
        x_arr = np.asarray(x_km, dtype=np.float64)
        y_arr = np.asarray(y_km, dtype=np.float64)
        lat = self.center_lat + y_arr / KM_PER_DEG_LAT
        lon = self.center_lon + x_arr / self.km_per_deg_lon
        return lat, lon

    def latlon_to_xy_km(self, lat: float | NDArray[np.float64], lon: float | NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Convert (lat, lon) in decimal degrees to east/north km."""
        lat_arr = np.asarray(lat, dtype=np.float64)
        lon_arr = np.asarray(lon, dtype=np.float64)
        x_km = (lon_arr - self.center_lon) * self.km_per_deg_lon
        y_km = (lat_arr - self.center_lat) * KM_PER_DEG_LAT
        return x_km, y_km

    def uv_to_latlon(self, u: float, v: float) -> tuple[float, float]:
        """Convert a single map (u, v) point to (lat, lon)."""
        x, y = self.uv_to_xy_km(u, v)
        lat, lon = self.xy_km_to_latlon(x, y)
        return float(lat), float(lon)

    def latlon_to_uv(self, lat: float, lon: float) -> tuple[float, float]:
        """Convert a single (lat, lon) point to map (u, v)."""
        x, y = self.latlon_to_xy_km(lat, lon)
        u, v = self.xy_km_to_uv(x, y)
        return float(u), float(v)

    def xy_km_to_index(self, x_km: float, y_km: float) -> tuple[int, int]:
        """Return nearest grid index (iy, ix) for a Cartesian (x_km, y_km) point."""
        ix = int(np.argmin(np.abs(self.x_km - x_km)))
        iy = int(np.argmin(np.abs(self.y_km - y_km)))
        return iy, ix

    def uv_to_index(self, u: float, v: float) -> tuple[int, int]:
        """Return nearest grid index (iy, ix) for a map (u, v) point."""
        x, y = self.uv_to_xy_km(u, v)
        return self.xy_km_to_index(float(x), float(y))

    def grid_latlon_2d(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return 2-D (ny, nx) latitude and longitude grids."""
        xx, yy = np.meshgrid(self.x_km, self.y_km)
        return self.xy_km_to_latlon(xx, yy)

    def grid_xy_2d(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return 2-D (ny, nx) x_km and y_km coordinate meshes."""
        return np.meshgrid(self.x_km, self.y_km)

    def cell_area_km2(self) -> float:
        """Area of one grid cell in km^2."""
        dx = self.map_width_km / self.nx
        dy = self.map_height_km / self.ny
        return dx * dy

    def bounding_box_latlon(self) -> dict[str, float]:
        """Return full-map geographic bounding box."""
        lat_s, lon_w = self.xy_km_to_latlon(-0.5 * self.map_width_km, -0.5 * self.map_height_km)
        lat_n, lon_e = self.xy_km_to_latlon(0.5 * self.map_width_km, 0.5 * self.map_height_km)
        return {
            "lat_south": float(lat_s),
            "lat_north": float(lat_n),
            "lon_west": float(lon_w),
            "lon_east": float(lon_e),
        }