"""Module K — Pristine marine air quality and official European AQI (EEA).

Plain-language summary:
Avirian sits in the remote South Pacific around Point Nemo, far from continental
industry. Air quality is naturally pristine, dominated by background Southern
Hemisphere ozone (20-45 ug/m^3 with a winter/spring maximum and summer minimum)
and wind-lofted marine sea-salt aerosol (PM10 3-25 ug/m^3, PM2.5 1-6 ug/m^3),
with trace NO2 (< 3 ug/m^3) and SO2 (< 1 ug/m^3).

All natural hour-to-hour variability uses SplitMix64 keyed on integers derived
from (cityId, hour, pollutant) — never `random`, `numpy.random`, or `hash()`.

EAQI breakpoints follow the revised European Environment Agency (EEA) hourly
bands (ETC HE Report 2024/17, 2025; WHO 2021-aligned hourly thresholds).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from avw.rng import keyed_array, u64_to_unit_float

POLLUTANT_ORDER: tuple[str, ...] = ("pm25", "pm10", "o3", "no2", "so2")
POLLUTANT_IDS: dict[str, int] = {name: idx + 1 for idx, name in enumerate(POLLUTANT_ORDER)}

# Official revised EEA European Air Quality Index (EAQI) hourly upper breakpoints (ug/m^3)
# for classes 1 (Good), 2 (Fair), 3 (Moderate), 4 (Poor), 5 (Very poor); > last = 6 (Extremely poor).
EAQI_BREAKPOINTS: dict[str, tuple[float, float, float, float, float]] = {
    "pm25": (5.0, 15.0, 50.0, 90.0, 140.0),
    "pm10": (15.0, 45.0, 120.0, 195.0, 270.0),
    "o3": (60.0, 100.0, 120.0, 160.0, 180.0),
    "no2": (10.0, 25.0, 60.0, 100.0, 150.0),
    "so2": (20.0, 40.0, 125.0, 190.0, 275.0),
}


@dataclass(frozen=True)
class AirQualityOutput:
    """Hourly air quality concentrations (ug/m^3), EAQI class (1-6), and dominant pollutant."""

    time_unix: NDArray[np.int64]
    pm25: NDArray[np.float64]
    pm10: NDArray[np.float64]
    o3: NDArray[np.float64]
    no2: NDArray[np.float64]
    so2: NDArray[np.float64]
    eaqi: NDArray[np.int32]         # 1..6
    dominant: NDArray[np.object_]   # 'pm25' | 'pm10' | 'o3' | 'no2' | 'so2'


def _stable_uint64_tag(text: str) -> int:
    """Deterministically hash an ASCII/UTF-8 string to uint64 via SHA-256 (never `hash()`)."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _splitmix_centered_noise(
    city_id: str,
    hours_since_epoch: NDArray[np.int64],
    pollutant: str,
) -> NDArray[np.float64]:
    """Deterministic zero-mean noise in [-1, 1] keyed on (cityId, hour, pollutant).

    Blends a 6-hour synoptic block hash (65%) with an hourly hash (35%) so
    concentrations evolve smoothly from hour to hour while remaining stateless.
    """
    city_seed = _stable_uint64_tag(f"avw-aq:{city_id}")
    pol_id = POLLUTANT_IDS[pollutant]

    hrs = np.asarray(hours_since_epoch, dtype=np.int64).astype(np.uint64)
    blk = (hours_since_epoch // 6).astype(np.uint64)

    with np.errstate(over="ignore"):
        seed_hr = city_seed ^ (pol_id * 0x9E3779B97F4A7C15)
        seed_blk = city_seed ^ ((pol_id + 100) * 0xBF58476D1CE4E5B9)
        u_hr = u64_to_unit_float(keyed_array(seed_hr & ((1 << 64) - 1), hrs))
        u_blk = u64_to_unit_float(keyed_array(seed_blk & ((1 << 64) - 1), blk))

    return 2.0 * (0.65 * u_blk + 0.35 * u_hr) - 1.0


def _pollutant_subscore(values: NDArray[np.float64], pollutant: str) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Return (eaqi_class 1..6, continuous_score >= 0) for one pollutant.

    Continuous score places band 1 in [0, 1], band 2 in (1, 2], ..., band 6 > 5,
    so the dominant pollutant is unambiguously the one closest to or deepest into
    the worst EAQI band.
    """
    b1, b2, b3, b4, b5 = EAQI_BREAKPOINTS[pollutant]
    x = np.maximum(0.0, np.asarray(values, dtype=np.float64))

    cls = np.ones(x.shape, dtype=np.int32)
    cls = np.where(x > b1, 2, cls)
    cls = np.where(x > b2, 3, cls)
    cls = np.where(x > b3, 4, cls)
    cls = np.where(x > b4, 5, cls)
    cls = np.where(x > b5, 6, cls)

    # Piecewise-linear continuous index across the 6 bands
    score = np.where(
        x <= b1,
        x / b1,
        np.where(
            x <= b2,
            1.0 + (x - b1) / (b2 - b1),
            np.where(
                x <= b3,
                2.0 + (x - b2) / (b3 - b2),
                np.where(
                    x <= b4,
                    3.0 + (x - b3) / (b4 - b3),
                    np.where(
                        x <= b5,
                        4.0 + (x - b4) / (b5 - b4),
                        5.0 + (x - b5) / max(b5 - b4, 1.0),
                    ),
                ),
            ),
        ),
    )
    return cls, score


def compute_eaqi_class(
    pm25: ArrayLike,
    pm10: ArrayLike,
    o3: ArrayLike,
    no2: ArrayLike,
    so2: ArrayLike,
) -> tuple[NDArray[np.int32], NDArray[np.object_]]:
    """Compute official EEA European AQI class (1-6) and dominant pollutant."""
    inputs = {
        "pm25": np.asarray(pm25, dtype=np.float64),
        "pm10": np.asarray(pm10, dtype=np.float64),
        "o3": np.asarray(o3, dtype=np.float64),
        "no2": np.asarray(no2, dtype=np.float64),
        "so2": np.asarray(so2, dtype=np.float64),
    }
    shape = np.broadcast_shapes(*(arr.shape for arr in inputs.values()))
    bcast = {k: np.broadcast_to(v, shape) for k, v in inputs.items()}

    classes = []
    scores = []
    for name in POLLUTANT_ORDER:
        c, s = _pollutant_subscore(bcast[name], name)
        classes.append(c)
        scores.append(s)

    class_stack = np.stack(classes, axis=0)   # (5, ...)
    score_stack = np.stack(scores, axis=0)    # (5, ...)

    eaqi = np.max(class_stack, axis=0).astype(np.int32)
    dom_idx = np.argmax(score_stack, axis=0)
    dom_lookup = np.array(POLLUTANT_ORDER, dtype=object)
    dominant = dom_lookup[dom_idx]
    return eaqi, dominant


def compute_air_quality(
    city_id: str,
    time_unix: NDArray[np.int64],
    wind_10m_ms: NDArray[np.float64],
    precip_mmh: NDArray[np.float64],
    shortwave_wm2: NDArray[np.float64],
    dist_to_coast_km: float = 58.0,
    is_urban: bool = True,
) -> AirQualityOutput:
    """Generate deterministic pristine marine-background hourly air quality."""
    ts = np.asarray(time_unix, dtype=np.int64)
    hours_epoch = ts // 3600
    u10 = np.maximum(0.0, np.asarray(wind_10m_ms, dtype=np.float64))
    precip = np.maximum(0.0, np.asarray(precip_mmh, dtype=np.float64))
    sw = np.maximum(0.0, np.asarray(shortwave_wm2, dtype=np.float64))

    # Day of year for Southern Hemisphere seasonal ozone cycle
    dt_day = ts.astype("datetime64[s]").astype("datetime64[D]")
    yr_start = dt_day.astype("datetime64[Y]").astype("datetime64[D]")
    doy = (dt_day - yr_start).astype(np.float64) + 1.0 + np.mod(ts, 86400) / 86400.0

    # Wet scavenging by precipitation and gentle inland attenuation of coarse sea salt
    washout = np.exp(-precip / 4.5)
    coast_factor = float(np.clip(np.exp(-max(0.0, dist_to_coast_km) / 260.0), 0.55, 1.0))
    calm_trap = np.exp(-((u10 / 2.5) ** 2))

    # SplitMix64 zero-mean variability per (cityId, hour, pollutant)
    n_pm25 = _splitmix_centered_noise(city_id, hours_epoch, "pm25")
    n_pm10 = _splitmix_centered_noise(city_id, hours_epoch, "pm10")
    n_o3 = _splitmix_centered_noise(city_id, hours_epoch, "o3")
    n_no2 = _splitmix_centered_noise(city_id, hours_epoch, "no2")
    n_so2 = _splitmix_centered_noise(city_id, hours_epoch, "so2")

    # PM10 (3-25 ug/m^3): clean marine background + wind-driven sea salt
    sea_salt_pm10 = coast_factor * 0.95 * np.power(np.maximum(0.0, u10 - 2.0), 1.30)
    pm10_raw = (4.8 + sea_salt_pm10) * (0.65 + 0.35 * washout) + 1.4 * n_pm10
    pm10 = np.clip(pm10_raw, 3.0, 25.0)

    # PM2.5 (1-6 ug/m^3): fine marine aerosol + slight calm-night local signal; always <= PM10
    urban_pm = 0.75 * calm_trap if is_urban else 0.15 * calm_trap
    pm25_raw = (1.8 + 0.14 * sea_salt_pm10 + urban_pm) * (0.70 + 0.30 * washout) + 0.55 * n_pm25
    pm25 = np.clip(pm25_raw, 1.0, 6.0)
    pm25 = np.minimum(pm25, pm10)

    # O3 (20-45 ug/m^3): 45°S clean marine seasonal cycle (winter/spring peak ~38, summer ~26)
    # Peak around DOY 235 (late August), trough around DOY 52 (late February)
    o3_seasonal = 32.0 - 6.5 * np.cos(2.0 * np.pi * (doy - 52.0) / 365.25)
    o3_diurnal = 2.2 * np.clip(sw / 650.0, 0.0, 1.0) - 1.2 * calm_trap
    o3 = np.clip(o3_seasonal + o3_diurnal + 3.2 * n_o3, 20.0, 45.0)

    # NO2 (< 3 ug/m^3): very low clean-city / marine trace levels
    no2_base = (1.15 + 0.85 * calm_trap) if is_urban else (0.35 + 0.25 * calm_trap)
    no2 = np.clip(no2_base * (0.75 + 0.25 * washout) + 0.35 * n_no2, 0.10, 2.90)

    # SO2 (< 1 ug/m^3): natural marine DMS oxidation background
    so2_base = 0.32 + 0.12 * np.clip(u10 / 12.0, 0.0, 1.0)
    so2 = np.clip(so2_base * (0.70 + 0.30 * washout) + 0.14 * n_so2, 0.05, 0.95)

    eaqi, dominant = compute_eaqi_class(pm25, pm10, o3, no2, so2)

    return AirQualityOutput(
        time_unix=ts,
        pm25=pm25,
        pm10=pm10,
        o3=o3,
        no2=no2,
        so2=so2,
        eaqi=eaqi,
        dominant=dominant,
    )
