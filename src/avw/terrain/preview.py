"""Generate Phase 1 diagnostic preview maps in Avirian's 180°-rotated frame.

All previews render with South at top and West at right (matching borders_map.png)
and include a compass arrow, km scale bar, coastline outline, and Valia marker.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from avw.geo import GeoFrame
from avw.terrain.landcover import CLASS_NAMES


def _to_map_display(arr: NDArray) -> NDArray:
    """Flip standard (South->North, West->East) array back to borders_map.png orientation."""
    return arr[:, ::-1]


def _add_map_chrome(
    ax: plt.Axes,
    frame: GeoFrame,
    cities: list[dict],
    title: str,
) -> None:
    """Add city markers, scale bar, compass annotation, and title."""
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("← East  |  West →  (km)", fontsize=9)
    ax.set_ylabel("← South  |  North →  (km)", fontsize=9)

    for city in cities:
        u, v = city["mapUV"]
        px = u * frame.nx
        py = v * frame.ny
        ax.plot(px, py, marker="*", markersize=11, color="#FF2D55", markeredgecolor="black", markeredgewidth=0.9, zorder=10)
        ax.text(
            px + 12,
            py - 10,
            city["names"]["en"],
            color="black",
            fontsize=9,
            fontweight="bold",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1.5},
            zorder=11,
        )

    # 200 km scale bar near bottom-left
    bar_km = 200.0
    bar_px = bar_km / frame.grid_spacing_km
    x0 = 0.05 * frame.nx
    y0 = 0.93 * frame.ny
    ax.plot([x0, x0 + bar_px], [y0, y0], color="black", linewidth=3.0, zorder=12)
    ax.plot([x0, x0], [y0 - 6, y0 + 6], color="black", linewidth=1.8, zorder=12)
    ax.plot([x0 + bar_px, x0 + bar_px], [y0 - 6, y0 + 6], color="black", linewidth=1.8, zorder=12)
    ax.text(x0 + 0.5 * bar_px, y0 - 14, f"{int(bar_km)} km", ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0}, zorder=12)

    # Compass indicator (rotated 180°)
    ax.text(
        0.96,
        0.07,
        "S ↑\nE ←   → W\nN ↓",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        fontfamily="monospace",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "#444444", "pad": 3.0},
        zorder=12,
    )


def render_previews(
    output_dir: str | Path,
    frame: GeoFrame,
    land_mask: NDArray[np.bool_],
    region_labels: NDArray[np.int32],
    dem_m: NDArray[np.float32],
    lake_mask: NDArray[np.bool_],
    flow_acc_km2: NDArray[np.float32],
    land_cover: NDArray[np.uint8],
    west_coast_mask: NDArray[np.bool_],
    cities: list[dict],
) -> list[Path]:
    """Write hillshade, land-cover, rain-shadow sketch, and Valia debug PNGs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    land_disp = _to_map_display(land_mask)
    dem_disp = _to_map_display(dem_m)
    coast_outline = land_disp ^ ndimage.binary_erosion(land_disp)

    # --- 1. Colour Hillshade with rivers, lakes, coast, and cities ---
    ls = mcolors.LightSource(azdeg=315, altdeg=38)
    hypso = mcolors.LinearSegmentedColormap.from_list(
        "avw_hypso",
        [
            (0.00, "#2E7D32"),
            (0.12, "#66BB6A"),
            (0.28, "#C8D67B"),
            (0.50, "#C99A5B"),
            (0.75, "#8D6E63"),
            (0.92, "#D7CCC8"),
            (1.00, "#FFFFFF"),
        ],
    )
    rgb = ls.shade(
        np.where(land_disp, dem_disp, 0.0),
        cmap=hypso,
        vert_exag=2.5,
        blend_mode="soft",
        vmin=0.0,
        vmax=2300.0,
    )
    # Ocean colour & rivers/lakes
    rgb[~land_disp] = [0.80, 0.90, 0.96, 1.0]
    river_disp = _to_map_display(land_mask & (flow_acc_km2 >= 150.0))
    lake_disp = _to_map_display(lake_mask)
    rgb[river_disp | lake_disp] = [0.16, 0.48, 0.78, 1.0]
    rgb[coast_outline] = [0.12, 0.12, 0.12, 1.0]

    fig, ax = plt.subplots(figsize=(11, 7.5), dpi=160)
    ax.imshow(rgb, origin="upper")
    sm = plt.cm.ScalarMappable(cmap=hypso, norm=mcolors.Normalize(vmin=0, vmax=2300))
    cbar = fig.colorbar(sm, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("Elevation (m)", fontsize=9)
    _add_map_chrome(ax, frame, cities, "Avirian Terrain v1 — Colour Hillshade, Rivers & Lakes")
    p1 = out / "hillshade.png"
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    written.append(p1)

    # --- 2. Land-cover Map ---
    lc_colors = [
        "#CBE4F2",  # 0 ocean
        "#A7C957",  # 1 pasture_grass
        "#2D6A4F",  # 2 temperate_forest
        "#BC8A5F",  # 3 tussock_alpine
        "#7F7F7F",  # 4 bare_rock
        "#4895EF",  # 5 wetland
        "#E63946",  # 6 urban
    ]
    lc_cmap = mcolors.ListedColormap(lc_colors)
    lc_disp = _to_map_display(land_cover)

    fig, ax = plt.subplots(figsize=(11, 7.5), dpi=160)
    ax.imshow(lc_disp, origin="upper", cmap=lc_cmap, vmin=0, vmax=len(lc_colors) - 1, interpolation="nearest")
    ax.contour(land_disp.astype(float), levels=[0.5], colors=["#222222"], linewidths=0.7)
    patches = [mpatches.Patch(color=lc_colors[i], label=CLASS_NAMES[i].replace("_", " ").title()) for i in range(len(CLASS_NAMES))]
    ax.legend(handles=patches, loc="upper left", fontsize=8, framealpha=0.9)
    _add_map_chrome(ax, frame, cities, "Avirian Terrain v1 — Land-Cover Classification")
    p2 = out / "land_cover.png"
    fig.tight_layout()
    fig.savefig(p2)
    plt.close(fig)
    written.append(p2)

    # --- 3. Rain-Shadow Sketch Map (geometric westerly orographic indicator) ---
    # Quick Phase 1 visual diagnostic: windward upslope lifting (+dz/dx for westerly
    # blowing West->East) minus cumulative upwind barrier depletion.
    dz_dx = np.gradient(ndimage.gaussian_filter(dem_m.astype(np.float64), sigma=4.0), frame.grid_spacing_km, axis=1)
    # Track max barrier height encountered upstream (to the west) along each latitude row
    upwind_max_z = np.maximum.accumulate(dem_m.astype(np.float64), axis=1)
    lee_drop = np.maximum(0.0, upwind_max_z - dem_m.astype(np.float64))
    # Dimensionless precipitation multiplier sketch (Phase 3 replaces this with full FFT LTOP)
    precip_sketch = np.where(
        land_mask,
        np.clip(1.0 + 0.032 * dz_dx - 0.00048 * lee_drop, 0.35, 2.6),
        np.nan,
    )
    sketch_disp = _to_map_display(precip_sketch)

    fig, ax = plt.subplots(figsize=(11, 7.5), dpi=160)
    ax.set_facecolor("#D9EAF4")
    im = ax.imshow(sketch_disp, origin="upper", cmap="BrBG", vmin=0.4, vmax=2.0)
    ax.contour(land_disp.astype(float), levels=[0.5], colors=["#222222"], linewidths=0.7)
    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("Relative Westerly Precip Sketch (1.0 = marine baseline)", fontsize=9)
    _add_map_chrome(ax, frame, cities, "Avirian Terrain v1 — Westerly Rain-Shadow Sketch (Phase 1 Diagnostic)")
    p3 = out / "rain_shadow.png"
    fig.tight_layout()
    fig.savefig(p3)
    plt.close(fig)
    written.append(p3)

    # --- 4. Valia & Region Verification Debug Render ---
    reg_disp = _to_map_display(region_labels)
    wc_disp = _to_map_display(west_coast_mask)

    fig, ax = plt.subplots(figsize=(11, 7.5), dpi=160)
    ax.set_facecolor("#DCEBF5")
    masked_reg = np.ma.masked_where(~land_disp, reg_disp)
    ax.imshow(masked_reg, origin="upper", cmap="tab20", interpolation="nearest", alpha=0.65)
    ax.contour(land_disp.astype(float), levels=[0.5], colors=["black"], linewidths=0.9)
    wy, wx = np.nonzero(wc_disp)
    ax.scatter(wx, wy, s=1.5, color="#0055FF", label="Detected mainland west coast", zorder=5)

    # Draw due-west ray from Valia to Lila's west coast
    valia = cities[0]
    vu, vv = valia["mapUV"]
    viy, vix = frame.uv_to_index(vu, vv)
    # In map display, x_disp = nx - 1 - ix
    vx_disp = frame.nx - 1 - vix
    row_wc = np.flatnonzero(west_coast_mask[viy])
    if row_wc.size > 0:
        wc_x_disp = frame.nx - 1 - int(row_wc[0])
        ax.plot([vx_disp, wc_x_disp], [viy, viy], color="#FF2D55", linestyle="--", linewidth=1.8, label="Due-west ray to west coast", zorder=9)

    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    _add_map_chrome(ax, frame, cities, "Avirian Phase 1 Debug — Land Mask, Regions & Valia Placement")
    p4 = out / "valia_debug.png"
    fig.tight_layout()
    fig.savefig(p4)
    plt.close(fig)
    written.append(p4)

    return written
