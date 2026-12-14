"""Module B — Orographic precipitation via Smith & Barstad (2004) linear theory (LTOP).

Plain-language summary:
When moist air is forced up a mountain range, it expands, cools, and condenses
water droplets. Those droplets take time `tau_c` (~1000 s) to grow into raindrops
or snowflakes and another `tau_f` (~1000 s) to fall to the ground, drifting
downwind while they fall. On the leeward side, descending air warms and evaporates
cloud water, carving out a rain shadow (like Valia behind the Western Coastal Range).

In 2-D Fourier space (Smith & Barstad 2004, Eq. 49), the orographic precipitation
anomaly is:

    P_hat(k, l) = [ C_w * i * sigma * h_hat(k, l) ] /
                  [ (1 - i * m * H_w) * (1 + i * sigma * tau_c) * (1 + i * sigma * tau_f) ]

where sigma = U*k + V*l is the intrinsic frequency, m is the vertical mountain-wave
wavenumber, H_w is the moisture scale height, and C_w is the uplift condensation
sensitivity (kg m^-3).

Includes:
  - Low-Froude blocking (Fr < 1) via dividing-streamline effective terrain height.
  - Moisture-flux conservation so domain-total excess rain never exceeds available
    incoming water-vapor flux.
  - Cached transfer table T(city; 16 wind sectors x speed bins x N_m bins) computed
    via exact separable DFT contractions on the full 1 km DEM for fast ensemble runs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import fft, ndimage

from avw.physics.constants import wind_speed_dir_to_uv
from avw.physics.upstream import UpstreamState

# Default transfer-table bins (16 compass sectors x 6 speeds x 5 N_m values = 480 states)
TRANSFER_SECTORS_DEG: NDArray[np.float64] = np.arange(0.0, 360.0, 22.5, dtype=np.float64)
TRANSFER_SPEED_BINS_MS: NDArray[np.float64] = np.array([2.0, 5.0, 10.0, 15.0, 22.0, 32.0], dtype=np.float64)
TRANSFER_NM_BINS: NDArray[np.float64] = np.array([0.003, 0.006, 0.010, 0.014, 0.020], dtype=np.float64)


@dataclass(frozen=True)
class LTOPParams:
    """Physical parameters for the Smith & Barstad (2004) LTOP solver."""

    tau_c_s: float = 1000.0          # Cloud-water to hydrometeor conversion time lag (s)
    tau_f_s: float = 1000.0          # Hydrometeor fallout time lag (s)
    dem_smooth_sigma_km: float = 2.0 # Light Gaussian smoothing for numerical stability
    pad_cells: int = 96              # Zero-padding border (km) to prevent FFT wrap-around
    blocking_coeff: float = 0.55     # Fraction of h_ref blocked as Fr -> 0
    max_drying_efficiency: float = 0.65  # Max fraction of incoming vapor flux rained out
    hw_ref_table_m: float = 2500.0   # Reference H_w used inside the cached transfer table


@dataclass(frozen=True)
class LTOPPreparedGrid:
    """Pre-padded DEM and wavenumber grids reused across all 289 hourly FFT solves."""

    ny: int
    nx: int
    ny_pad: int
    nx_pad: int
    dx_m: float
    dem_smooth_m: NDArray[np.float64]   # (ny, nx)
    k_grid: NDArray[np.float64]         # (ny_pad, nx_pad // 2 + 1) rad m^-1
    l_grid: NDArray[np.float64]         # (ny_pad, nx_pad // 2 + 1) rad m^-1
    k2_plus_l2: NDArray[np.float64]     # (ny_pad, nx_pad // 2 + 1) rad^2 m^-2
    h_hat_unblocked: NDArray[np.complex128]  # rfft2 of unblocked smoothed DEM


@dataclass(frozen=True)
class LTOPTransferTable:
    """Cached unit-sensitivity LTOP transfer table at city points.

    `unit_rate` has shape (n_cities, 16, n_speeds, n_nm) in units of m s^-1
    (effective condensed vertical velocity per unit C_w). Multiply by C_w * 3600
    to obtain hourly orographic precipitation anomaly in mm/h.
    """

    city_ids: tuple[str, ...]
    sectors_deg: NDArray[np.float64]
    speed_bins_ms: NDArray[np.float64]
    nm_bins: NDArray[np.float64]
    unit_rate: NDArray[np.float64]   # (n_cities, 16, n_speeds, n_nm)
    h_ref_m: float
    cache_key: str


def prepare_ltop_grid(
    dem_m: NDArray[np.floating],
    grid_spacing_km: float = 1.0,
    params: LTOPParams | None = None,
) -> LTOPPreparedGrid:
    """Smooth and zero-pad the 1 km DEM once, and precompute Fourier wavenumbers."""
    cfg = params or LTOPParams()
    ny, nx = dem_m.shape
    dx_m = grid_spacing_km * 1000.0

    dem_f64 = np.asarray(dem_m, dtype=np.float64)
    if cfg.dem_smooth_sigma_km > 0.0:
        sigma_cells = cfg.dem_smooth_sigma_km / grid_spacing_km
        dem_smooth = ndimage.gaussian_filter(dem_f64, sigma=sigma_cells, mode="constant", cval=0.0)
        # Keep ocean cells strictly at 0
        dem_smooth = np.where(dem_f64 > 0.0, dem_smooth, 0.0)
    else:
        dem_smooth = dem_f64.copy()

    ny_pad = int(fft.next_fast_len(ny + 2 * cfg.pad_cells))
    nx_pad = int(fft.next_fast_len(nx + 2 * cfg.pad_cells))

    kx = 2.0 * np.pi * fft.rfftfreq(nx_pad, d=dx_m)
    ky = 2.0 * np.pi * fft.fftfreq(ny_pad, d=dx_m)
    k_grid, l_grid = np.meshgrid(kx, ky)
    k2_plus_l2 = k_grid * k_grid + l_grid * l_grid

    padded = np.zeros((ny_pad, nx_pad), dtype=np.float64)
    padded[:ny, :nx] = dem_smooth
    h_hat = fft.rfft2(padded)

    return LTOPPreparedGrid(
        ny=ny,
        nx=nx,
        ny_pad=ny_pad,
        nx_pad=nx_pad,
        dx_m=dx_m,
        dem_smooth_m=dem_smooth,
        k_grid=k_grid,
        l_grid=l_grid,
        k2_plus_l2=k2_plus_l2,
        h_hat_unblocked=h_hat,
    )


def blocking_attenuation_factor(froude: float, blocking_coeff: float = 0.55) -> float:
    """Smooth dividing-streamline vertical-displacement factor in [1 - blocking_coeff, 1].

    When Fr >= 1, air rides freely over the barrier (factor = 1.0). When Fr < 1,
    stagnant low-level air deflects around the massif and cushions the lower slopes,
    smoothly attenuating overflowing vertical displacement without introducing
    artificial slope kinks in Fourier space.
    """
    if froude >= 1.0:
        return 1.0
    return max(0.0, 1.0 - blocking_coeff * max(0.0, 1.0 - max(0.0, froude)))


def effective_terrain_for_blocking(
    dem_smooth_m: NDArray[np.float64],
    froude: float,
    h_ref_m: float,
    blocking_coeff: float = 0.55,
) -> NDArray[np.float64]:
    """Scale effective barrier height smoothly under low-Froude blocking (Fr < 1)."""
    _ = h_ref_m
    return dem_smooth_m * blocking_attenuation_factor(froude, blocking_coeff)


def compute_uplift_sensitivity_cw(
    rho_v0: float,
    gamma_m: float,
    lapse_rate_km: float,
    layer_rh: float,
    ambient_precip_mmh: float,
) -> float:
    """Compute Smith & Barstad uplift sensitivity C_w (kg m^-3).

    In saturated/precipitating flow (`ambient_precip_mmh >= 0.05`), C_w takes
    its full value `rho_v0 * (Gamma_m / gamma_env)`. On dry synoptic hours,
    parcel lifting only condenses significant rain once marine RH approaches
    saturation (0.78..0.96), preventing phantom fair-weather marine drizzle.
    """
    ratio = float(np.clip(gamma_m / max(lapse_rate_km, 0.0025), 0.4, 1.25))
    if ambient_precip_mmh >= 0.05:
        rh_factor = 1.0
    else:
        rh_factor = float(np.clip((layer_rh - 0.78) / 0.18, 0.0, 1.0)) ** 2.0
    return max(0.0, rho_v0 * ratio * rh_factor)


def compute_uplift_sensitivity_cw_array(
    rho_v0: NDArray[np.float64],
    gamma_m: NDArray[np.float64],
    lapse_rate_km: NDArray[np.float64],
    layer_rh: NDArray[np.float64],
    ambient_precip_mmh: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized version of `compute_uplift_sensitivity_cw` for ensembles and ERA5."""
    ratio = np.clip(gamma_m / np.maximum(lapse_rate_km, 0.0025), 0.4, 1.25)
    rh_factor = np.where(
        ambient_precip_mmh >= 0.05,
        1.0,
        np.clip((layer_rh - 0.78) / 0.18, 0.0, 1.0) ** 2.0,
    )
    return np.maximum(0.0, rho_v0 * ratio * rh_factor)


def ltop_fourier_spectrum(
    prep: LTOPPreparedGrid,
    u_ms: float,
    v_ms: float,
    n_moist: float,
    hw_m: float,
    c_w: float,
    froude: float,
    h_ref_m: float,
    params: LTOPParams | None = None,
) -> NDArray[np.complex128]:
    """Compute the 2-D Fourier spectrum P_hat(k, l) (kg m^-2 s^-1) on the padded grid."""
    cfg = params or LTOPParams()

    if c_w <= 0.0 or (u_ms * u_ms + v_ms * v_ms) < 1e-4:
        return np.zeros_like(prep.h_hat_unblocked)

    _ = h_ref_m
    h_hat = prep.h_hat_unblocked * blocking_attenuation_factor(froude, cfg.blocking_coeff)

    sigma = u_ms * prep.k_grid + v_ms * prep.l_grid
    sigma2 = sigma * sigma
    nm2 = n_moist * n_moist

    # Guard sigma ~ 0 (flow perpendicular to wavenumber -> zero vertical motion)
    nonzero = sigma2 > 1e-16
    safe_sigma2 = np.where(nonzero, sigma2, 1.0)
    disc = (nm2 - safe_sigma2) / safe_sigma2

    # Propagating waves (nm2 > sigma2): real m with sign(sigma) -> upwind phase tilt
    # Evanescent waves (nm2 < sigma2): m = +i * mu -> exponential decay with height
    m_real = np.where(disc >= 0.0, np.sign(sigma) * np.sqrt(np.maximum(disc, 0.0) * prep.k2_plus_l2), 0.0)
    m_imag = np.where(disc < 0.0, np.sqrt(np.maximum(-disc, 0.0) * prep.k2_plus_l2), 0.0)
    m_complex = m_real + 1j * m_imag

    denom = (1.0 - 1j * m_complex * hw_m) * (1.0 + 1j * sigma * cfg.tau_c_s) * (1.0 + 1j * sigma * cfg.tau_f_s)
    p_hat = np.where(nonzero, (c_w * 1j * sigma * h_hat) / denom, 0.0 + 0.0j)
    return p_hat


def ltop_2d_field(
    prep: LTOPPreparedGrid,
    u_ms: float,
    v_ms: float,
    n_moist: float,
    hw_m: float,
    c_w: float,
    froude: float = 2.0,
    h_ref_m: float = 1250.0,
    params: LTOPParams | None = None,
) -> NDArray[np.float64]:
    """Compute the 2-D hourly orographic precipitation anomaly P_oro (mm/h) on the 1 km grid."""
    p_hat = ltop_fourier_spectrum(prep, u_ms, v_ms, n_moist, hw_m, c_w, froude, h_ref_m, params)
    p_pad = fft.irfft2(p_hat, s=(prep.ny_pad, prep.nx_pad))
    # Convert kg m^-2 s^-1 (= mm s^-1) to mm h^-1
    return p_pad[: prep.ny, : prep.nx] * 3600.0


def _eval_irfft2_at_points(
    p_hat: NDArray[np.complex128],
    ny_pad: int,
    nx_pad: int,
    ys: NDArray[np.int32],
    xs: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Evaluate exact inverse 2-D real FFT at specific (iy, ix) points without full irfft2.

    Mathematically identical to `scipy.fft.irfft2(p_hat, s=(ny_pad, nx_pad))[ys, xs]`.
    """
    n_half = nx_pad // 2 + 1
    j = np.arange(ny_pad, dtype=np.float64)
    m = np.arange(n_half, dtype=np.float64)

    w_m = np.full(n_half, 2.0, dtype=np.float64)
    w_m[0] = 1.0
    if nx_pad % 2 == 0:
        w_m[-1] = 1.0

    ey = np.exp(1j * (2.0 * np.pi / ny_pad) * ys[:, None] * j[None, :])
    ex = w_m[None, :] * np.exp(1j * (2.0 * np.pi / nx_pad) * xs[:, None] * m[None, :])
    contracted = ey @ p_hat
    return np.real(np.sum(contracted * ex, axis=1)) / float(ny_pad * nx_pad)


def combine_with_ambient_and_conserve(
    p_oro_mmh: NDArray[np.float64],
    ambient_precip_mmh: float | NDArray[np.float64],
    land_mask: NDArray[np.bool_],
    cell_area_m2: float,
    vapor_flux_kg_ms: float,
    cross_width_m: float,
    max_drying_efficiency: float = 0.65,
) -> NDArray[np.float64]:
    """Add LTOP anomaly to synoptic baseline and enforce vapor-flux conservation.

    Total excess orographic precipitation integrated over land cannot exceed
    `max_drying_efficiency * vapor_flux * cross_width`.
    """
    p_amb = np.maximum(0.0, np.asarray(ambient_precip_mmh, dtype=np.float64))
    p_tot = np.maximum(0.0, p_amb + p_oro_mmh)

    excess_mmh = np.where(land_mask, np.maximum(0.0, p_tot - p_amb), 0.0)
    excess_kg_s = float(np.sum(excess_mmh) * cell_area_m2 / 3600.0)
    max_avail_kg_s = max(0.0, max_drying_efficiency * vapor_flux_kg_ms * cross_width_m)

    if excess_kg_s > max_avail_kg_s and excess_kg_s > 1e-9:
        scale = max_avail_kg_s / excess_kg_s
        p_tot = np.maximum(0.0, p_amb + p_oro_mmh * scale)

    return p_tot


def run_orographic_precip_hourly(
    prep: LTOPPreparedGrid,
    land_mask: NDArray[np.bool_],
    upstream: UpstreamState,
    ambient_precip_mmh: NDArray[np.float64],
    params: LTOPParams | None = None,
) -> NDArray[np.float32]:
    """Run hourly 2-D LTOP precipitation (mm/h) across the full simulation window.

    Args:
        prep: Prepared 1 km LTOP grid.
        land_mask: Boolean (ny, nx) land mask.
        upstream: Module A hourly upstream state.
        ambient_precip_mmh: Hourly driver baseline precipitation (nt,) or (nt, ny, nx) in mm/h.
        params: LTOP physical parameters.

    Returns:
        Array of shape (nt, ny, nx) in mm/h (float32).
    """
    cfg = params or LTOPParams()
    nt = upstream.time_unix.size
    out = np.zeros((nt, prep.ny, prep.nx), dtype=np.float32)

    cell_area_m2 = prep.dx_m * prep.dx_m
    # Effective cross-wind width of the archipelago (~sqrt(area) * 1.1)
    land_area_m2 = float(np.sum(land_mask)) * cell_area_m2
    cross_width_m = 1.1 * np.sqrt(max(land_area_m2, cell_area_m2))

    for t in range(nt):
        amb_t = ambient_precip_mmh[t]
        amb_mean = float(np.nanmean(amb_t)) if np.ndim(amb_t) > 0 else float(amb_t)
        if not np.isfinite(amb_mean):
            amb_mean = 0.0

        c_w = compute_uplift_sensitivity_cw(
            rho_v0=float(upstream.rho_v0[t]),
            gamma_m=float(upstream.gamma_m[t]),
            lapse_rate_km=float(upstream.lapse_rate_km[t]),
            layer_rh=float(upstream.layer_rh[t]),
            ambient_precip_mmh=amb_mean,
        )
        p_oro = ltop_2d_field(
            prep=prep,
            u_ms=float(upstream.u_mean[t]),
            v_ms=float(upstream.v_mean[t]),
            n_moist=float(upstream.n_moist[t]),
            hw_m=float(upstream.moisture_scale_h_m[t]),
            c_w=c_w,
            froude=float(upstream.froude[t]),
            h_ref_m=upstream.h_ref_m,
            params=cfg,
        )
        p_tot = combine_with_ambient_and_conserve(
            p_oro_mmh=p_oro,
            ambient_precip_mmh=amb_t if np.ndim(amb_t) > 0 else amb_mean,
            land_mask=land_mask,
            cell_area_m2=cell_area_m2,
            vapor_flux_kg_ms=float(upstream.vapor_flux_kg_ms[t]),
            cross_width_m=cross_width_m,
            max_drying_efficiency=cfg.max_drying_efficiency,
        )
        out[t] = p_tot.astype(np.float32)

    return out


def _transfer_table_cache_key(
    terrain_sha256: str,
    city_indices: dict[str, tuple[int, int]],
    h_ref_m: float,
    params: LTOPParams,
) -> str:
    payload = {
        "terrain_sha256": terrain_sha256,
        "cities": sorted((cid, int(iy), int(ix)) for cid, (iy, ix) in city_indices.items()),
        "h_ref_m": round(h_ref_m, 3),
        "tau_c_s": params.tau_c_s,
        "tau_f_s": params.tau_f_s,
        "dem_smooth_sigma_km": params.dem_smooth_sigma_km,
        "blocking_coeff": params.blocking_coeff,
        "hw_ref_table_m": params.hw_ref_table_m,
        "sectors": TRANSFER_SECTORS_DEG.tolist(),
        "speeds": TRANSFER_SPEED_BINS_MS.tolist(),
        "nms": TRANSFER_NM_BINS.tolist(),
        "blocking_model": "dividing_streamline_smooth_v2",
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def build_or_load_transfer_table(
    prep: LTOPPreparedGrid,
    city_indices: dict[str, tuple[int, int]],
    terrain_sha256: str,
    h_ref_m: float = 1250.0,
    cache_dir: str | Path = ".cache/physics",
    params: LTOPParams | None = None,
) -> LTOPTransferTable:
    """Build or load cached LTOP transfer table T(city; 16 sectors x speeds x N_m).

    Uses exact separable point-DFT contractions on the full 1 km DEM so all 480
    wind/stability combinations compute in under ~1 second and cache to disk.
    """
    cfg = params or LTOPParams()
    key = _transfer_table_cache_key(terrain_sha256, city_indices, h_ref_m, cfg)
    cache_path = Path(cache_dir) / f"ltop_transfer_{key}.npz"
    city_ids = tuple(sorted(city_indices.keys()))

    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as d:
            return LTOPTransferTable(
                city_ids=tuple(str(x) for x in d["city_ids"].tolist()),
                sectors_deg=d["sectors_deg"].astype(np.float64),
                speed_bins_ms=d["speed_bins_ms"].astype(np.float64),
                nm_bins=d["nm_bins"].astype(np.float64),
                unit_rate=d["unit_rate"].astype(np.float64),
                h_ref_m=float(d["h_ref_m"][0]),
                cache_key=key,
            )

    n_cities = len(city_ids)
    n_sec = TRANSFER_SECTORS_DEG.size
    n_spd = TRANSFER_SPEED_BINS_MS.size
    n_nm = TRANSFER_NM_BINS.size

    ys = np.array([city_indices[cid][0] for cid in city_ids], dtype=np.int32)
    xs = np.array([city_indices[cid][1] for cid in city_ids], dtype=np.int32)

    unit_rate = np.zeros((n_cities, n_sec, n_spd, n_nm), dtype=np.float64)

    # Precompute Fourier transforms of blocked terrain once per unique (speed, N_m) pair
    for i_spd, spd in enumerate(TRANSFER_SPEED_BINS_MS.tolist()):
        for i_nm, nm in enumerate(TRANSFER_NM_BINS.tolist()):
            fr = spd / (nm * max(h_ref_m, 1.0))
            h_hat = prep.h_hat_unblocked * blocking_attenuation_factor(fr, cfg.blocking_coeff)

            nm2 = nm * nm
            for i_sec, dir_deg in enumerate(TRANSFER_SECTORS_DEG.tolist()):
                u_s, v_s = wind_speed_dir_to_uv(spd, dir_deg)
                sigma = float(u_s) * prep.k_grid + float(v_s) * prep.l_grid
                sigma2 = sigma * sigma
                nonzero = sigma2 > 1e-16
                safe_sigma2 = np.where(nonzero, sigma2, 1.0)
                disc = (nm2 - safe_sigma2) / safe_sigma2
                m_real = np.where(disc >= 0.0, np.sign(sigma) * np.sqrt(np.maximum(disc, 0.0) * prep.k2_plus_l2), 0.0)
                m_imag = np.where(disc < 0.0, np.sqrt(np.maximum(-disc, 0.0) * prep.k2_plus_l2), 0.0)
                m_c = m_real + 1j * m_imag
                denom = (
                    (1.0 - 1j * m_c * cfg.hw_ref_table_m)
                    * (1.0 + 1j * sigma * cfg.tau_c_s)
                    * (1.0 + 1j * sigma * cfg.tau_f_s)
                )
                # Unit C_w = 1.0 kg m^-3 -> result in m s^-1
                p_hat_unit = np.where(nonzero, (1j * sigma * h_hat) / denom, 0.0 + 0.0j)
                unit_rate[:, i_sec, i_spd, i_nm] = _eval_irfft2_at_points(
                    p_hat_unit, prep.ny_pad, prep.nx_pad, ys, xs
                )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        city_ids=np.array(city_ids),
        sectors_deg=TRANSFER_SECTORS_DEG,
        speed_bins_ms=TRANSFER_SPEED_BINS_MS,
        nm_bins=TRANSFER_NM_BINS,
        unit_rate=unit_rate.astype(np.float32),
        h_ref_m=np.array([h_ref_m], dtype=np.float64),
    )

    return LTOPTransferTable(
        city_ids=city_ids,
        sectors_deg=TRANSFER_SECTORS_DEG,
        speed_bins_ms=TRANSFER_SPEED_BINS_MS,
        nm_bins=TRANSFER_NM_BINS,
        unit_rate=unit_rate,
        h_ref_m=h_ref_m,
        cache_key=key,
    )


def apply_transfer_table_point(
    table: LTOPTransferTable,
    city_id: str,
    wind_dir_deg: NDArray[np.float64],
    wind_speed_ms: NDArray[np.float64],
    n_moist: NDArray[np.float64],
    c_w: NDArray[np.float64],
    ambient_precip_mmh: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Cheaply evaluate LTOP precipitation at one city via trilinear table interpolation.

    Vectorized across arbitrary shapes (e.g. `(nt,)` or `(nt, n_members)`).

    Returns:
        p_total_mmh: Total downscaled hourly precipitation (mm/h, >= 0).
        p_oro_mmh: Signed orographic anomaly (mm/h, positive=enhancement, negative=shadow).
    """
    c_idx = table.city_ids.index(city_id)
    tbl = table.unit_rate[c_idx]  # (16, n_spd, n_nm)
    n_sec = table.sectors_deg.size
    step_deg = 360.0 / n_sec

    wdir = np.mod(np.asarray(wind_dir_deg, dtype=np.float64), 360.0)
    spd = np.clip(np.asarray(wind_speed_ms, dtype=np.float64), table.speed_bins_ms[0], table.speed_bins_ms[-1])
    nm = np.clip(np.asarray(n_moist, dtype=np.float64), table.nm_bins[0], table.nm_bins[-1])

    # Circular interpolation along 16 wind sectors
    sec_pos = wdir / step_deg
    s0 = np.floor(sec_pos).astype(np.int32) % n_sec
    s1 = (s0 + 1) % n_sec
    ws = sec_pos - np.floor(sec_pos)

    # Linear interpolation along speed and N_m bins
    u_idx = np.clip(np.searchsorted(table.speed_bins_ms, spd, side="right") - 1, 0, table.speed_bins_ms.size - 2)
    u0, u1 = u_idx, u_idx + 1
    wu = (spd - table.speed_bins_ms[u0]) / (table.speed_bins_ms[u1] - table.speed_bins_ms[u0])

    n_idx = np.clip(np.searchsorted(table.nm_bins, nm, side="right") - 1, 0, table.nm_bins.size - 2)
    n0, n1 = n_idx, n_idx + 1
    wn = (nm - table.nm_bins[n0]) / (table.nm_bins[n1] - table.nm_bins[n0])

    # Trilinear blend across the 8 surrounding table corners
    val = (
        (1 - ws) * (1 - wu) * (1 - wn) * tbl[s0, u0, n0]
        + (1 - ws) * (1 - wu) * wn * tbl[s0, u0, n1]
        + (1 - ws) * wu * (1 - wn) * tbl[s0, u1, n0]
        + (1 - ws) * wu * wn * tbl[s0, u1, n1]
        + ws * (1 - wu) * (1 - wn) * tbl[s1, u0, n0]
        + ws * (1 - wu) * wn * tbl[s1, u0, n1]
        + ws * wu * (1 - wn) * tbl[s1, u1, n0]
        + ws * wu * wn * tbl[s1, u1, n1]
    )

    # Scale softly when wind is below lowest speed bin (0..2 m/s)
    calm_scale = np.clip(np.asarray(wind_speed_ms, dtype=np.float64) / table.speed_bins_ms[0], 0.0, 1.0)
    p_oro_mmh = val * calm_scale * np.asarray(c_w, dtype=np.float64) * 3600.0
    p_amb = np.maximum(0.0, np.asarray(ambient_precip_mmh, dtype=np.float64))
    p_total_mmh = np.maximum(0.0, p_amb + p_oro_mmh)
    return p_total_mmh, p_oro_mmh
