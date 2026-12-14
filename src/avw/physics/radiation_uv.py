"""Module J — Solar position (NOAA/Meeus), Ineichen-Perez GHI, and UV Index.

Plain-language summary:
Computes accurate hourly solar radiation and UV index from first principles:
  1. Solar position (NOAA/Meeus): zenith angle, elevation, azimuth, Earth-Sun
     orbital distance factor E0, and Kasten & Young (1989) optical air mass.
  2. Clear-sky irradiance (Ineichen & Perez 2002) using clean maritime Linke
     turbidity (~2.3) and site elevation.
  3. Cloud modification (Kasten & Czeplak 1980): GHI = GHI_clear * (1 - 0.75 * C^3.4).
  4. Erythemal UV Index (Madronich 2007): depends on solar zenith angle, total
     ozone column (driver ozone if available, else a 45°S Southern Hemisphere
     seasonal climatology cycling between ~293 and 357 DU), cloud transmission,
     altitude (+6% per km), and snow-cover surface albedo reflections.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

SOLAR_CONSTANT_WM2: float = 1361.0   # Total Solar Irradiance (W m^-2)
LINKE_TURBIDITY_MARITIME: float = 2.35


@dataclass(frozen=True)
class SolarPosition:
    """NOAA/Meeus solar geometry for an array of UTC timestamps."""

    cos_zenith: NDArray[np.float64]     # cos(theta_z) in [-1, 1]
    zenith_deg: NDArray[np.float64]     # degrees in [0, 180]
    elevation_deg: NDArray[np.float64]  # 90 - zenith_deg
    azimuth_deg: NDArray[np.float64]    # compass degrees clockwise from North [0, 360)
    eccentricity_e0: NDArray[np.float64]  # (r_0 / r)^2 orbital flux multiplier
    air_mass: NDArray[np.float64]       # Kasten & Young (1989) relative optical air mass
    day_of_year: NDArray[np.float64]    # Fractional day of year in [1, 366)
    is_day: NDArray[np.bool_]           # True when solar disc above geometric/refracted horizon


@dataclass(frozen=True)
class RadiationUVOutput:
    """Outputs of Module J solar radiation and UV diagnostics."""

    solar: SolarPosition
    ghi_clear_wm2: NDArray[np.float64]  # Clear-sky global horizontal irradiance (W m^-2)
    ghi_wm2: NDArray[np.float64]        # Cloud-modified GHI (W m^-2)
    dni_wm2: NDArray[np.float64]        # Estimated direct normal irradiance (W m^-2)
    uv_clear: NDArray[np.float64]       # Clear-sky UV index (altitude + snow adjusted)
    uv_index: NDArray[np.float64]       # Final cloud-, altitude-, snow-adjusted UV index
    ozone_du: NDArray[np.float64]       # Total ozone column used (Dobson Units)
    sunshine_frac: NDArray[np.float64]  # WMO sunshine fraction [0, 1] for daily sunshineHours


def compute_solar_position(
    time_unix: ArrayLike,
    lat_deg: float,
    lon_deg: float,
) -> SolarPosition:
    """Compute NOAA/Meeus solar angles, orbital factor E0, and Kasten-Young air mass."""
    ts = np.asarray(time_unix, dtype=np.float64)
    jd = ts / 86400.0 + 2440587.5
    jc = (jd - 2451545.0) / 36525.0  # Julian centuries since J2000.0

    # Meeus solar orbital elements (deg)
    l0_deg = np.mod(280.46646 + jc * (36000.76983 + 0.0003032 * jc), 360.0)
    m_deg = np.mod(357.52911 + jc * (35999.05029 - 0.0001537 * jc), 360.0)
    m_rad = np.deg2rad(m_deg)
    ecc = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)

    # Sun equation of center & true longitude / true anomaly
    c_deg = (
        np.sin(m_rad) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + np.sin(2.0 * m_rad) * (0.019993 - 0.000101 * jc)
        + np.sin(3.0 * m_rad) * 0.000289
    )
    true_lon_deg = l0_deg + c_deg
    true_anom_rad = np.deg2rad(m_deg + c_deg)

    # Sun radius vector (AU) -> eccentricity flux factor E0 = 1 / R^2
    r_au = (1.000001018 * (1.0 - ecc * ecc)) / (1.0 + ecc * np.cos(true_anom_rad))
    e0 = 1.0 / (r_au * r_au)

    # Apparent longitude (nutation/aberration) and obliquity of ecliptic
    omega_rad = np.deg2rad(125.04 - 1934.136 * jc)
    app_lon_rad = np.deg2rad(true_lon_deg - 0.00569 - 0.00478 * np.sin(omega_rad))
    mean_obliq_deg = 23.0 + (26.0 + (21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0) / 60.0
    obliq_rad = np.deg2rad(mean_obliq_deg + 0.00256 * np.cos(omega_rad))

    # Declination and Equation of Time (minutes)
    sin_dec = np.sin(obliq_rad) * np.sin(app_lon_rad)
    dec_rad = np.arcsin(np.clip(sin_dec, -1.0, 1.0))
    cos_dec = np.cos(dec_rad)

    y_var = np.tan(0.5 * obliq_rad) ** 2
    l0_rad = np.deg2rad(l0_deg)
    eot_rad = (
        y_var * np.sin(2.0 * l0_rad)
        - 2.0 * ecc * np.sin(m_rad)
        + 4.0 * ecc * y_var * np.sin(m_rad) * np.cos(2.0 * l0_rad)
        - 0.5 * y_var * y_var * np.sin(4.0 * l0_rad)
        - 1.25 * ecc * ecc * np.sin(2.0 * m_rad)
    )
    eot_min = 4.0 * np.rad2deg(eot_rad)

    # True solar time & hour angle
    utc_min = np.mod(ts / 60.0, 1440.0)
    tst_min = np.mod(utc_min + eot_min + 4.0 * lon_deg, 1440.0)
    ha_deg = tst_min / 4.0 - 180.0
    ha_rad = np.deg2rad(ha_deg)

    lat_rad = np.deg2rad(lat_deg)
    cos_z = np.clip(np.sin(lat_rad) * sin_dec + np.cos(lat_rad) * cos_dec * np.cos(ha_rad), -1.0, 1.0)
    zenith_deg = np.rad2deg(np.arccos(cos_z))
    elev_deg = 90.0 - zenith_deg

    # Solar azimuth clockwise from North
    sin_z = np.maximum(np.sin(np.deg2rad(zenith_deg)), 1e-9)
    cos_az = np.clip((np.sin(dec_rad) - np.sin(lat_rad) * cos_z) / (np.cos(lat_rad) * sin_z), -1.0, 1.0)
    az_raw = np.rad2deg(np.arccos(cos_az))
    azimuth_deg = np.where(ha_deg > 0.0, np.mod(360.0 - az_raw, 360.0), az_raw)

    # Kasten & Young (1989) relative optical air mass (valid up to zenith ~ 89.5 deg)
    z_clamped = np.minimum(zenith_deg, 89.5)
    am = np.where(
        elev_deg > 0.0,
        1.0 / (np.maximum(cos_z, 1e-4) + 0.50572 * np.power(96.07995 - z_clamped, -1.6364)),
        38.0,
    )

    # Fractional day of year from Unix time (exact Gregorian calendar via datetime64)
    dt_day = ts.astype("datetime64[s]").astype("datetime64[D]")
    yr_start = dt_day.astype("datetime64[Y]").astype("datetime64[D]")
    doy = (dt_day - yr_start).astype(np.float64) + 1.0 + np.mod(ts, 86400.0) / 86400.0

    # Standard sunrise/sunset geometric+refraction horizon threshold (-0.833 deg)
    is_day = elev_deg > -0.833

    return SolarPosition(
        cos_zenith=cos_z,
        zenith_deg=zenith_deg,
        elevation_deg=elev_deg,
        azimuth_deg=azimuth_deg,
        eccentricity_e0=e0,
        air_mass=am,
        day_of_year=doy,
        is_day=is_day,
    )


def ozone_climatology_45s_du(day_of_year: ArrayLike) -> NDArray[np.float64]:
    """Southern Hemisphere 45°S seasonal ozone column climatology in Dobson Units (DU).

    Cycles smoothly between ~293 DU in early austral autumn (late March) and
    ~357 DU in early austral spring (late September), matching 45°S zonal means.
    """
    doy = np.asarray(day_of_year, dtype=np.float64)
    return 325.0 - 32.0 * np.cos(2.0 * np.pi * (doy - 85.0) / 365.25)


def ineichen_perez_clear_sky_ghi(
    solar: SolarPosition,
    elevation_m: float,
    linke_turbidity: float = LINKE_TURBIDITY_MARITIME,
) -> NDArray[np.float64]:
    """Ineichen & Perez (2002) clear-sky Global Horizontal Irradiance (W m^-2)."""
    z = max(0.0, float(elevation_m))
    fh1 = np.exp(-z / 8000.0)
    fh2 = np.exp(-z / 1250.0)
    cg1 = 5.09e-5 * z + 0.868
    cg2 = 3.92e-5 * z + 0.0387

    i0 = SOLAR_CONSTANT_WM2 * solar.eccentricity_e0
    mu = np.maximum(0.0, solar.cos_zenith)
    am = solar.air_mass

    trans = np.exp(-cg2 * am * (fh1 + fh2 * (linke_turbidity - 1.0))) * np.exp(0.01 * np.power(np.minimum(am, 20.0), 1.8))
    ghi_clear = np.where(solar.elevation_deg > 0.0, cg1 * i0 * mu * trans, 0.0)
    return np.maximum(0.0, ghi_clear)


def kasten_czeplak_cloud_factor(
    cloud_total: ArrayLike,
    cloud_low: ArrayLike | None = None,
    cloud_mid: ArrayLike | None = None,
    cloud_high: ArrayLike | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return (effective_cloud_cover, Kasten-Czeplak transmission factor 1 - 0.75 * C^3.4)."""
    if cloud_low is not None and cloud_mid is not None and cloud_high is not None:
        cl = np.clip(np.asarray(cloud_low, dtype=np.float64), 0.0, 1.0)
        cm = np.clip(np.asarray(cloud_mid, dtype=np.float64), 0.0, 1.0)
        ch = np.clip(np.asarray(cloud_high, dtype=np.float64), 0.0, 1.0)
        c_eff = np.clip(0.95 * cl + 0.65 * cm * (1.0 - 0.5 * cl) + 0.25 * ch * (1.0 - cl), 0.0, 1.0)
    else:
        c_eff = np.clip(np.asarray(cloud_total, dtype=np.float64), 0.0, 1.0)
    trans = 1.0 - 0.75 * np.power(c_eff, 3.4)
    return c_eff, np.clip(trans, 0.20, 1.0)


def compute_radiation_and_uv(
    time_unix: NDArray[np.int64],
    lat_deg: float,
    lon_deg: float,
    elevation_m: float,
    cloud_total: NDArray[np.float64],
    cloud_low: NDArray[np.float64] | None = None,
    cloud_mid: NDArray[np.float64] | None = None,
    cloud_high: NDArray[np.float64] | None = None,
    snow_depth_m: NDArray[np.float64] | None = None,
    ozone_du: NDArray[np.float64] | None = None,
    linke_turbidity: float = LINKE_TURBIDITY_MARITIME,
) -> RadiationUVOutput:
    """Compute hourly GHI, DNI, clear-sky UV, final UV index, and sunshine fraction."""
    solar = compute_solar_position(time_unix, lat_deg, lon_deg)
    ghi_clear_1d = ineichen_perez_clear_sky_ghi(solar, elevation_m, linke_turbidity=linke_turbidity)

    # Broadcast 1-D solar fields cleanly if cloud_total is 2-D `(nt, n_members)`
    is_2d = cloud_total.ndim == 2
    ghi_clear = ghi_clear_1d[:, None] if is_2d else ghi_clear_1d
    mu = solar.cos_zenith[:, None] if is_2d else solar.cos_zenith
    elev_deg = solar.elevation_deg[:, None] if is_2d else solar.elevation_deg
    e0 = solar.eccentricity_e0[:, None] if is_2d else solar.eccentricity_e0

    c_eff, tau_sw = kasten_czeplak_cloud_factor(cloud_total, cloud_low, cloud_mid, cloud_high)
    ghi = ghi_clear * tau_sw

    # Estimate direct normal irradiance (DNI) for WMO bright-sunshine threshold (120 W m^-2)
    # Clear-sky direct fraction ~0.82 at high sun; clouds attenuate direct beam rapidly
    f_direct_clear = np.clip(0.84 * (1.0 - np.exp(-np.maximum(elev_deg, 0.0) / 14.0)), 0.0, 0.85)
    direct_horiz = ghi_clear * f_direct_clear * np.power(1.0 - c_eff, 1.35)
    dni = np.where(mu > 0.02, direct_horiz / np.maximum(mu, 0.05), 0.0)
    # Smooth WMO sunshine fraction per hour around the 120 W m^-2 direct threshold
    sunshine_frac = np.where(
        elev_deg > 1.0,
        np.clip((dni - 60.0) / 140.0, 0.0, 1.0),
        0.0,
    )

    # Ozone column (DU): prefer driver ozone when provided and finite
    oz_clim_1d = ozone_climatology_45s_du(solar.day_of_year)
    if ozone_du is not None:
        oz_arr = np.asarray(ozone_du, dtype=np.float64)
        oz_base = oz_clim_1d[:, None] if (is_2d and oz_arr.ndim == 2) else oz_clim_1d
        oz = np.where(np.isfinite(oz_arr) & (oz_arr > 100.0), oz_arr, oz_base)
    else:
        oz = oz_clim_1d[:, None] if is_2d else oz_clim_1d

    # Madronich (2007) analytic clear-sky UV index
    uv_sea_clear = np.where(
        mu > 0.01,
        12.5 * e0 * np.power(np.maximum(mu, 1e-4), 2.42) * np.power(oz / 300.0, -1.23),
        0.0,
    )

    # Altitude enhancement: +6% per km
    alt_factor = 1.0 + 0.06 * (max(0.0, float(elevation_m)) / 1000.0)

    # Snow albedo enhancement (fresh snow adds ~15-28% via surface + cloud-base multiple scattering)
    if snow_depth_m is not None:
        snow_frac = np.clip(np.maximum(0.0, np.asarray(snow_depth_m, dtype=np.float64)) / 0.05, 0.0, 1.0)
    else:
        snow_frac = np.zeros_like(ghi)
    snow_uv_clear = 1.0 + 0.16 * snow_frac
    snow_uv_cloudy = 1.0 + snow_frac * (0.16 + 0.14 * c_eff)

    uv_clear = uv_sea_clear * alt_factor * snow_uv_clear

    # UV cloud modification factor (UV scatters through thin cloud slightly more than broadband GHI)
    cmf_uv = np.clip(1.0 - 0.72 * np.power(c_eff, 2.6), 0.22, 1.0)
    uv_index = np.maximum(0.0, uv_sea_clear * alt_factor * snow_uv_cloudy * cmf_uv)

    return RadiationUVOutput(
        solar=solar,
        ghi_clear_wm2=ghi_clear,
        ghi_wm2=ghi,
        dni_wm2=dni,
        uv_clear=uv_clear,
        uv_index=uv_index,
        ozone_du=oz,
        sunshine_frac=sunshine_frac,
    )
