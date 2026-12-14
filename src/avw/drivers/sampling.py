"""Sample-point geometry: 5x5 synoptic grid, cities, and hourly 400 km upwind probe."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from avw.drivers.base import SamplePoint
from avw.geo import EARTH_RADIUS_KM, GeoFrame


@dataclass(frozen=True)
class SynopticGridSpec:
    """5x5 lat/lon sample grid surrounding the archipelago."""

    lats: NDArray[np.float64]  # shape (ny_grid,), South -> North
    lons: NDArray[np.float64]  # shape (nx_grid,), West -> East
    points: list[SamplePoint]  # row-major (lat_idx, lon_idx)


def build_synoptic_grid(
    land_bbox_latlon: dict[str, float],
    margin_deg: float = 3.0,
    n: int = 5,
) -> SynopticGridSpec:
    """Build an n x n lat/lon grid spanning land_bbox + margin_deg on all four sides."""
    lat_s = max(-85.0, float(land_bbox_latlon["lat_south"]) - margin_deg)
    lat_n = min(85.0, float(land_bbox_latlon["lat_north"]) + margin_deg)
    lon_w = float(land_bbox_latlon["lon_west"]) - margin_deg
    lon_e = float(land_bbox_latlon["lon_east"]) + margin_deg

    lats = np.round(np.linspace(lat_s, lat_n, n), 4)
    lons = np.round(np.linspace(lon_w, lon_e, n), 4)

    points: list[SamplePoint] = []
    for iy, lat in enumerate(lats.tolist()):
        for ix, lon in enumerate(lons.tolist()):
            points.append(SamplePoint(point_id=f"grid_{iy}_{ix}", lat=lat, lon=lon, kind="grid"))

    return SynopticGridSpec(lats=lats, lons=lons, points=points)


def build_city_points(frame: GeoFrame, cities_cfg: list[dict]) -> list[SamplePoint]:
    """Convert configured cities from mapUV into WGS84 SamplePoints."""
    out: list[SamplePoint] = []
    for city in cities_cfg:
        u, v = city["mapUV"]
        lat, lon = frame.uv_to_latlon(float(u), float(v))
        out.append(
            SamplePoint(
                point_id=str(city["id"]),
                lat=round(lat, 5),
                lon=round(lon, 5),
                kind="city",
            )
        )
    return out


def destination_point_km(
    lat_deg: float,
    lon_deg: float,
    bearing_deg: float,
    distance_km: float,
) -> tuple[float, float]:
    """Great-circle destination point given start lat/lon, compass bearing, and km."""
    lat1 = math.radians(lat_deg)
    lon1 = math.radians(lon_deg)
    brng = math.radians(bearing_deg)
    ang = distance_km / EARTH_RADIUS_KM

    sin_lat2 = math.sin(lat1) * math.cos(ang) + math.cos(lat1) * math.sin(ang) * math.cos(brng)
    lat2 = math.asin(max(-1.0, min(1.0, sin_lat2)))
    lon2 = lon1 + math.atan2(
        math.sin(brng) * math.sin(ang) * math.cos(lat1),
        math.cos(ang) - math.sin(lat1) * math.sin(lat2),
    )
    # Normalize longitude into [-180, 180]
    lon2_deg = ((math.degrees(lon2) + 180.0) % 360.0) - 180.0
    return math.degrees(lat2), lon2_deg


def compute_hourly_upwind_probe_coords(
    center_lat: float,
    center_lon: float,
    u850_ms: NDArray[np.float64],
    v850_ms: NDArray[np.float64],
    distance_km: float = 400.0,
    quantize_deg: float = 0.5,
    sector_deg: float = 22.5,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[SamplePoint], NDArray[np.int32]]:
    """Compute hourly upwind probe lat/lon 400 km upwind along the 850 hPa wind.

    Exact probe coordinates are recorded for every hour; sampled fetch points
    snap to 16 compass sectors (22.5° bins) along the 400 km ring so a run
    never exceeds 16 probe coordinates.
    """
    _ = quantize_deg  # retained for backwards compatibility
    nt = u850_ms.shape[0]
    probe_lats = np.empty(nt, dtype=np.float64)
    probe_lons = np.empty(nt, dtype=np.float64)

    unique_map: dict[int, int] = {}
    unique_points: list[SamplePoint] = []
    hour_to_unique = np.empty(nt, dtype=np.int32)
    n_sectors = max(1, int(round(360.0 / sector_deg)))

    for t in range(nt):
        u = float(u850_ms[t])
        v = float(v850_ms[t])
        speed = math.hypot(u, v) if (math.isfinite(u) and math.isfinite(v)) else 0.0

        if speed >= 0.5:
            upwind_bearing_deg = (math.degrees(math.atan2(-u, -v)) + 360.0) % 360.0
        else:
            upwind_bearing_deg = 270.0

        plat, plon = destination_point_km(center_lat, center_lon, upwind_bearing_deg, distance_km)
        probe_lats[t] = plat
        probe_lons[t] = plon

        sector_id = int(round(upwind_bearing_deg / sector_deg)) % n_sectors
        if sector_id not in unique_map:
            snapped_bearing = sector_id * sector_deg
            slat, slon = destination_point_km(center_lat, center_lon, snapped_bearing, distance_km)
            idx = len(unique_points)
            unique_map[sector_id] = idx
            unique_points.append(
                SamplePoint(
                    point_id=f"probe_s{sector_id:02d}",
                    lat=round(slat, 4),
                    lon=round(slon, 4),
                    kind="probe",
                )
            )
        hour_to_unique[t] = unique_map[sector_id]

    return probe_lats, probe_lons, unique_points, hour_to_unique
