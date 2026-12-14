"""Unit tests for Avirian's 180°-rotated geographic frame."""

import math

import numpy as np

from avw.geo import GeoFrame


def test_rotated_frame_directions_and_roundtrip() -> None:
    frame = GeoFrame.from_image_size(
        img_width_px=1500,
        img_height_px=1000,
        map_width_km=1200.0,
        center_lat=-45.0,
        center_lon=-123.4,
        grid_spacing_km=1.0,
    )
    assert math.isclose(frame.map_height_km, 800.0, rel_tol=1e-9)

    # Centre maps exactly to anchor
    c_lat, c_lon = frame.uv_to_latlon(0.5, 0.5)
    assert math.isclose(c_lat, -45.0, abs_tol=1e-9)
    assert math.isclose(c_lon, -123.4, abs_tol=1e-9)

    # Top (v=0) is South (more negative lat); bottom (v=1) is North
    lat_top, _ = frame.uv_to_latlon(0.5, 0.0)
    lat_bot, _ = frame.uv_to_latlon(0.5, 1.0)
    assert lat_top < c_lat < lat_bot

    # Left (u=0) is East (less negative lon); right (u=1) is West (more negative lon)
    _, lon_left = frame.uv_to_latlon(0.0, 0.5)
    _, lon_right = frame.uv_to_latlon(1.0, 0.5)
    assert lon_right < c_lon < lon_left

    # Exact round-trip at Valia's provisional UV
    lat_v, lon_v = frame.uv_to_latlon(0.514, 0.407)
    u2, v2 = frame.latlon_to_uv(lat_v, lon_v)
    assert math.isclose(u2, 0.514, abs_tol=1e-9)
    assert math.isclose(v2, 0.407, abs_tol=1e-9)


def test_uv_to_index_aligns_with_horizontal_flip() -> None:
    frame = GeoFrame.from_image_size(300, 200, 300.0, -45.0, -123.4, grid_spacing_km=1.0)
    iy, ix = frame.uv_to_index(0.75, 0.25)
    # u=0.75 is west of centre -> ix ~ 0.25 * nx; v=0.25 is south of centre -> iy ~ 0.25 * ny
    assert abs(ix - 75) <= 1
    assert abs(iy - 50) <= 1
    lat_2d, lon_2d = frame.grid_latlon_2d()
    assert lat_2d.shape == (200, 300) and lon_2d.shape == (200, 300)
    assert np.all(np.diff(lat_2d[:, 0]) > 0)
    assert np.all(np.diff(lon_2d[0, :]) > 0)
