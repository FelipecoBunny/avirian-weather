"""Unit tests for mask extraction, hydrology, derivatives, and terrain SHA-256 verification."""

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image, ImageDraw

from avw.geo import GeoFrame
from avw.terrain.derivatives import compute_sky_view_factor, compute_upwind_fetch_16
from avw.terrain.hydrology import build_hydrology
from avw.terrain.io import TerrainIntegrityError, load_verified_terrain, save_deterministic_npz
from avw.terrain.mask import extract_land_mask


def test_mask_handles_grey_borders_and_corner_artifact(tmp_path: Path) -> None:
    # Synthetic 200x150 borders map: white ocean, black island coast, grey internal border, top-left icon
    img = Image.new("L", (200, 150), color=250)
    draw = ImageDraw.Draw(img)
    draw.ellipse([2, 2, 7, 7], fill=10)  # corner watermark
    draw.rectangle([50, 30, 150, 120], outline=15, width=3)  # island coastline
    draw.line([100, 32, 100, 118], fill=160, width=2)  # grey region border inside island
    p = tmp_path / "map.png"
    img.save(p)

    res = extract_land_mask(
        image_path=p,
        map_width_km=200.0,
        center_lat=-45.0,
        center_lon=-123.4,
        grid_spacing_km=1.0,
        artifact_masks_uv=[[0.0, 0.0, 0.06, 0.08]],
    )
    # Corner icon must be excluded -> exactly 1 island
    assert len(res.islands) == 1
    # Interior grey border must remain land (no ocean hole in center)
    assert res.land_mask[75, 100]
    # Two internal regions detected
    unique_regions = set(np.unique(res.region_labels)) - {0}
    assert len(unique_regions) == 2


def test_hydrology_fills_depression_and_routes_to_coast() -> None:
    frame = GeoFrame.from_image_size(40, 40, 40.0, -45.0, -123.4, grid_spacing_km=1.0)
    yy, xx = np.mgrid[0:40, 0:40]
    land = (xx >= 4) & (xx <= 35) & (yy >= 4) & (yy <= 35)
    # Cone island with an artificial pit (lake) in the center
    r = np.hypot(xx - 20.0, yy - 20.0)
    dem = np.where(land, np.maximum(1.0, 500.0 - 20.0 * r), 0.0).astype(np.float32)
    dem[(r < 4.0)] = 200.0  # enclosed depression

    hydro = build_hydrology(frame, dem, land, lake_depth_threshold_m=2.0, min_lake_cells=2, min_river_drainage_km2=5.0)
    assert hydro.lake_mask[20, 20]
    assert hydro.filled_dem_m[20, 20] > dem[20, 20]
    assert float(hydro.flow_acc_km2[land].max()) > 10.0


def test_upwind_fetch_and_sky_view_factor_sanity() -> None:
    land = np.zeros((30, 50), dtype=bool)
    land[5:25, 10:40] = True
    fetch = compute_upwind_fetch_16(land, grid_spacing_km=1.0)
    # Sector 12 = 270 deg (westerly: wind from West). At ix=25, west coast is at ix=10 -> fetch = 15 km
    assert abs(float(fetch[12, 15, 25]) - 15.0) <= 1.0

    # Flat plain has SVF = 1.0 everywhere
    flat_dem = np.where(land, 100.0, 0.0).astype(np.float32)
    svf = compute_sky_view_factor(flat_dem, land, grid_spacing_km=1.0)
    assert np.allclose(svf[land], 1.0, atol=1e-5)


def test_deterministic_npz_and_hash_enforcement(tmp_path: Path) -> None:
    arrs = {"a": np.arange(10, dtype=np.float32), "b": np.ones((3, 3), dtype=np.uint8)}
    p1 = tmp_path / "t1.npz"
    p2 = tmp_path / "t2.npz"
    h1 = save_deterministic_npz(p1, arrs)
    h2 = save_deterministic_npz(p2, arrs)
    assert h1 == h2
    assert p1.read_bytes() == p2.read_bytes()

    site_yml = tmp_path / "site.yml"
    site_yml.write_text(
        yaml.safe_dump({"terrain": {"npz_path": str(p1), "sha256": "PENDING_APPROVAL"}}),
        encoding="utf-8",
    )
    with pytest.raises(TerrainIntegrityError):
        load_verified_terrain(site_yml)

    site_yml.write_text(
        yaml.safe_dump({"terrain": {"npz_path": str(p1), "sha256": "0" * 64}}),
        encoding="utf-8",
    )
    with pytest.raises(TerrainIntegrityError):
        load_verified_terrain(site_yml)

    site_yml.write_text(
        yaml.safe_dump({"terrain": {"npz_path": str(p1), "sha256": h1}}),
        encoding="utf-8",
    )
    loaded = load_verified_terrain(site_yml)
    assert np.array_equal(loaded["a"], arrs["a"])
