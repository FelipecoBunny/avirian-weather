"""Build Schema 1 JSON payloads with exact Section 6 rounding and invariants.

Key guarantees:
  - Every numeric value is rounded to its exact Section 6 precision before
    serialization (temperatures/wind 0.1, pressure 0.1 hPa, percentages int,
    precip 0.01 mm, visibility 10 m, UV 0.1, irradiance int, snow 0.1 cm).
  - `current` is an exact copy of the issue-hour record in `hourly` (zero
    interpolation anywhere, so every device renders byte-identical numbers).
  - Daily records (-2 .. +10 local days) are aggregated directly from the
    rounded hourly records so daily sums and extremes match hourly records
    without floating-point drift.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from avw.alerts.engine import generate_city_alerts
from avw.astro.sun import compute_sun_check
from avw.drivers.base import DriverBundle
from avw.physics.condition import summarize_daily_condition
from avw.physics.constants import uv_to_wind_speed_dir, wind_speed_dir_to_uv
from avw.physics.engine import CitySimulation, SimulationResult
from avw.physics.uncertainty import compute_daily_uncertainty_for_indices


def _r1(x: float) -> float:
    return round(float(x), 1)


def _r2(x: float) -> float:
    return round(float(x), 2)


def _rint_pct(x: float) -> int:
    return int(min(100, max(0, round(float(x)))))


def _r_vis_10m(x: float) -> int:
    return int(min(50000, max(0, round(float(x) / 10.0) * 10)))


def _r_deg(x: float) -> int:
    return int(round(float(x))) % 360


def _reconcile_hourly_precip(
    precip_raw: float,
    rain_raw: float,
    snow_we_raw: float,
    snowfall_cm_raw: float,
    ptype_raw: str,
    temp_c: float,
) -> tuple[float, float, float, float, str]:
    """Round precipitation fields to 0.01 mm / 0.1 cm while preserving exact invariants."""
    p = max(0.0, _r2(precip_raw))
    if p < 0.01 or ptype_raw == "none":
        return 0.0, 0.0, 0.0, 0.0, "none"

    ptype = ptype_raw
    if ptype == "snow":
        # Pure snow: keep exact sum precipMm == snowWeMm, rainMm == 0
        snow_we = p
        rain = 0.0
        snow_cm = max(0.0, _r1(snowfall_cm_raw))
        if snow_cm == 0.0 and snow_we >= 0.05:
            snow_cm = 0.1
    elif ptype in ("rain", "freezingRain"):
        rain = p
        snow_we = 0.0
        snow_cm = 0.0
        if ptype == "freezingRain" and temp_c > 0.5:
            ptype = "rain"
    else:
        # 'sleet' or 'mixed'
        snow_we = min(p, max(0.0, _r2(snow_we_raw)))
        rain = _r2(max(0.0, p - snow_we))
        p = _r2(rain + snow_we)
        snow_cm = max(0.0, _r1(snowfall_cm_raw))
        if snow_we == 0.0:
            ptype = "rain"
            snow_cm = 0.0
        elif rain == 0.0:
            ptype = "snow"

    return p, rain, snow_we, snow_cm, ptype


def build_hourly_records(sim: CitySimulation) -> list[dict[str, Any]]:
    """Convert CitySimulation arrays into rounded Schema 1 HourRecord dicts."""
    nt = sim.time_unix.size
    ens = sim.ensemble
    records: list[dict[str, Any]] = []

    for i in range(nt):
        temp_c = _r1(sim.temp_c[i])
        apparent_c = _r1(sim.apparent_c[i])
        dew_c = min(temp_c, _r1(sim.dew_c[i]))
        rh_pct = _rint_pct(sim.rh_pct[i])

        wind_ms = max(0.0, _r1(sim.wind_ms[i]))
        gust_ms = max(wind_ms, _r1(sim.gust_ms[i]))
        wind_dir = _r_deg(sim.wind_dir_deg[i])

        cl = _rint_pct(sim.cloud_low_pct[i])
        cm = _rint_pct(sim.cloud_mid_pct[i])
        ch = _rint_pct(sim.cloud_high_pct[i])
        ct = max(_rint_pct(sim.cloud_pct[i]), cl, cm, ch)

        p_mm, r_mm, swe_mm, sc_cm, ptype = _reconcile_hourly_precip(
            float(sim.precip_mm[i]),
            float(sim.rain_mm[i]),
            float(sim.snow_we_mm[i]),
            float(sim.snowfall_cm[i]),
            str(sim.precip_type[i]),
            temp_c,
        )

        p10 = _r1(ens.temp_p10_c[i])
        p90 = _r1(ens.temp_p90_c[i])
        if p10 > p90:
            p10, p90 = p90, p10

        records.append(
            {
                "t": int(sim.time_unix[i]),
                "tempC": temp_c,
                "apparentC": apparent_c,
                "dewC": dew_c,
                "rhPct": rh_pct,
                "mslHpa": _r1(sim.msl_hpa[i]),
                "stationHpa": _r1(sim.station_hpa[i]),
                "mslTrend3hHpa": _r1(sim.msl_trend_3h_hpa[i]),
                "windMs": wind_ms,
                "gustMs": gust_ms,
                "windDirDeg": wind_dir,
                "cloudPct": ct,
                "cloudLowPct": cl,
                "cloudMidPct": cm,
                "cloudHighPct": ch,
                "precipMm": p_mm,
                "rainMm": r_mm,
                "snowWeMm": swe_mm,
                "snowfallCm": sc_cm,
                "precipProbPct": _rint_pct(ens.precip_prob_pct[i]),
                "precipType": ptype,
                "snowDepthCm": max(0.0, _r1(sim.snow_depth_cm[i])),
                "visibilityM": _r_vis_10m(sim.visibility_m[i]),
                "uvIndex": max(0.0, _r1(sim.uv_index[i])),
                "ghiWm2": max(0, int(round(float(sim.ghi_wm2[i])))),
                "freezingLevelM": max(0, int(round(float(sim.freezing_level_m[i])))),
                "condition": str(sim.condition[i]),
                "isDay": bool(sim.is_day[i]),
                "tempP10C": p10,
                "tempP90C": p90,
                "precipP90Mm": max(0.0, _r2(ens.precip_p90_mm[i])),
                "gustP90Ms": max(0.0, _r1(ens.gust_p90_ms[i])),
            }
        )

    return records


def build_air_quality_records(sim: CitySimulation, issue_idx: int) -> dict[str, Any]:
    """Convert Module K arrays into Schema 1 `{current, hourly}` AirRecord payloads."""
    aq = sim.air_quality
    hourly: list[dict[str, Any]] = []
    for i in range(aq.time_unix.size):
        pm10 = max(0.0, _r1(aq.pm10[i]))
        pm25 = min(pm10, max(0.0, _r1(aq.pm25[i])))
        hourly.append(
            {
                "t": int(aq.time_unix[i]),
                "pm25": pm25,
                "pm10": pm10,
                "o3": max(0.0, _r1(aq.o3[i])),
                "no2": max(0.0, _r1(aq.no2[i])),
                "so2": max(0.0, _r2(aq.so2[i])),
                "eaqi": int(aq.eaqi[i]),
                "dominant": str(aq.dominant[i]),
            }
        )
    return {"current": dict(hourly[issue_idx]), "hourly": hourly}


def build_daily_records(
    sim: CitySimulation,
    hourly_records: list[dict[str, Any]],
    issued_at_utc: int,
) -> list[dict[str, Any]]:
    """Aggregate rounded hourly records into -2 .. +10 local-day DayRecord dicts."""
    utc_offset = int(sim.city_cfg["utcOffsetSeconds"])
    local_tz = timezone(timedelta(seconds=utc_offset))
    issue_local_date = datetime.fromtimestamp(issued_at_utc, tz=local_tz).date()

    # Group hourly indices by local calendar date
    by_date: dict[Any, list[int]] = {}
    for idx, rec in enumerate(hourly_records):
        d = datetime.fromtimestamp(int(rec["t"]), tz=local_tz).date()
        by_date.setdefault(d, []).append(idx)

    # Filter cleanly to -2 .. +10 local days relative to issue local date
    min_date = issue_local_date - timedelta(days=2)
    max_date = issue_local_date + timedelta(days=10)
    target_dates = [d for d in sorted(by_date.keys()) if min_date <= d <= max_date]

    daily: list[dict[str, Any]] = []
    for d in target_dates:
        idxs = by_date[d]
        hrs = [hourly_records[i] for i in idxs]
        idx_arr = np.array(idxs, dtype=np.int32)

        t_max = max(float(h["tempC"]) for h in hrs)
        t_min = min(float(h["tempC"]) for h in hrs)
        app_max = max(float(h["apparentC"]) for h in hrs)
        app_min = min(float(h["apparentC"]) for h in hrs)
        dew_min = min(float(h["dewC"]) for h in hrs)
        dew_max = max(float(h["dewC"]) for h in hrs)

        p_sum = _r2(sum(float(h["precipMm"]) for h in hrs))
        r_sum = _r2(sum(float(h["rainMm"]) for h in hrs))
        s_sum = _r1(sum(float(h["snowfallCm"]) for h in hrs))
        p_hours = sum(1 for h in hrs if float(h["precipMm"]) >= 0.1)

        w_max = max(float(h["windMs"]) for h in hrs)
        g_max = max(w_max, max(float(h["gustMs"]) for h in hrs))

        # Vector-averaged dominant wind direction for the day
        u_vals, v_vals = wind_speed_dir_to_uv(
            np.array([float(h["windMs"]) for h in hrs]),
            np.array([float(h["windDirDeg"]) for h in hrs]),
        )
        _, dom_dir = uv_to_wind_speed_dir(float(np.mean(u_vals)), float(np.mean(v_vals)))

        uv_max = max(float(h["uvIndex"]) for h in hrs)
        cld_mean = _rint_pct(float(np.mean([float(h["cloudPct"]) for h in hrs])))
        rh_mean = _rint_pct(float(np.mean([float(h["rhPct"]) for h in hrs])))
        vis_min = min(int(h["visibilityM"]) for h in hrs)
        msl_mean = _r1(float(np.mean([float(h["mslHpa"]) for h in hrs])))
        sun_hrs = _r1(float(np.sum(sim.sunshine_frac[idx_arr])))

        ens_u = compute_daily_uncertainty_for_indices(sim.ensemble, idx_arr, t_max, t_min)
        tmax_p10 = _r1(ens_u["tMaxP10C"])
        tmax_p90 = _r1(ens_u["tMaxP90C"])
        if tmax_p10 > tmax_p90:
            tmax_p10, tmax_p90 = tmax_p90, tmax_p10
        tmin_p10 = _r1(ens_u["tMinP10C"])
        tmin_p90 = _r1(ens_u["tMinP90C"])
        if tmin_p10 > tmin_p90:
            tmin_p10, tmin_p90 = tmin_p90, tmin_p10

        day_cond = summarize_daily_condition(
            hourly_codes=np.array([h["condition"] for h in hrs], dtype=object),
            hourly_cloud_total=np.array([float(h["cloudPct"]) / 100.0 for h in hrs]),
            hourly_is_day=np.array([bool(h["isDay"]) for h in hrs], dtype=bool),
            daily_precip_mm=p_sum,
            daily_snowfall_cm=s_sum,
        )

        daily.append(
            {
                "date": d.isoformat(),
                "tMaxC": t_max,
                "tMinC": t_min,
                "tMaxP10C": tmax_p10,
                "tMaxP90C": tmax_p90,
                "tMinP10C": tmin_p10,
                "tMinP90C": tmin_p90,
                "apparentMaxC": app_max,
                "apparentMinC": app_min,
                "precipMm": p_sum,
                "rainMm": r_sum,
                "snowfallCm": s_sum,
                "precipProbPct": _rint_pct(ens_u["precipProbPct"]),
                "precipHours": int(p_hours),
                "windMaxMs": w_max,
                "gustMaxMs": g_max,
                "windDirDomDeg": _r_deg(float(dom_dir)),
                "uvMax": uv_max,
                "cloudMeanPct": cld_mean,
                "sunshineHours": min(24.0, max(0.0, sun_hrs)),
                "rhMeanPct": rh_mean,
                "dewMinC": dew_min,
                "dewMaxC": dew_max,
                "visMinM": vis_min,
                "mslMeanHpa": msl_mean,
                "condition": day_cond,
            }
        )

    return daily


def build_city_bundle(
    sim: CitySimulation,
    driver_bundle: DriverBundle,
    alert_rules: dict[str, Any],
    terrain_version: int,
    compute_seconds: float,
) -> dict[str, Any]:
    """Assemble the complete Schema 1 CityBundle dictionary for one city."""
    issued_at = int(driver_bundle.issued_at_utc)
    matches = np.flatnonzero(sim.time_unix == issued_at)
    if matches.size != 1:
        raise ValueError(f"Issue hour {issued_at} not found uniquely in city timeline.")
    issue_idx = int(matches[0])

    hourly = build_hourly_records(sim)
    current = dict(hourly[issue_idx])  # Exact copy: zero interpolation
    daily = build_daily_records(sim, hourly, issued_at)
    air_quality = build_air_quality_records(sim, issue_idx)
    alerts = generate_city_alerts(sim, issued_at, alert_rules)
    sun_check = compute_sun_check(
        lat_deg=sim.lat,
        lon_deg=sim.lon,
        issued_at_utc=issued_at,
        utc_offset_seconds=int(sim.city_cfg["utcOffsetSeconds"]),
        num_days=10,
    )

    return {
        "schema": 1,
        "cityId": str(sim.city_cfg["id"]),
        "issuedAt": issued_at,
        "location": {
            "lat": round(sim.lat, 5),
            "lon": round(sim.lon, 5),
            "elevationM": round(sim.elevation_m, 1),
            "utcOffsetSeconds": int(sim.city_cfg["utcOffsetSeconds"]),
        },
        "current": current,
        "hourly": hourly,
        "daily": daily,
        "airQuality": air_quality,
        "alerts": alerts,
        "sunCheck": sun_check,
        "provenance": {
            "drivers": list(driver_bundle.drivers_used),
            "ensembleMembers": int(sim.ensemble.n_members),
            "inputHashes": sorted(driver_bundle.input_hashes),
            "computeSeconds": round(float(compute_seconds), 2),
            "terrainVersion": int(terrain_version),
        },
    }


def build_city_registry(sim_result: SimulationResult) -> dict[str, Any]:
    """Build `cities.json` registry from all simulated cities."""
    entries: list[dict[str, Any]] = []
    for cid in sorted(sim_result.cities.keys()):
        sim = sim_result.cities[cid]
        c = sim.city_cfg
        entries.append(
            {
                "id": cid,
                "isCapital": bool(c.get("isCapital", False)),
                "regionId": str(c["regionId"]),
                "names": {str(k): str(v) for k, v in c["names"].items()},
                "regionNames": {str(k): str(v) for k, v in c["regionNames"].items()},
                "lat": round(sim.lat, 5),
                "lon": round(sim.lon, 5),
                "elevationM": round(sim.elevation_m, 1),
                "utcOffsetSeconds": int(c["utcOffsetSeconds"]),
                "mapUV": [round(float(c["mapUV"][0]), 4), round(float(c["mapUV"][1]), 4)],
            }
        )
    return {"schema": 1, "cities": entries}


def build_manifest(
    site_cfg: dict[str, Any],
    driver_bundle: DriverBundle,
    sequence: int,
    city_artifacts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build Schema 1 `manifest.json` with SHA-256 and byte counts of each city bundle."""
    scfg = site_cfg["site"]
    tcfg = site_cfg["terrain"]
    return {
        "schema": 1,
        "issuedAt": int(driver_bundle.issued_at_utc),
        "sequence": int(sequence),
        "status": str(driver_bundle.status),
        "degradedReason": driver_bundle.degraded_reason,
        "model": {
            "name": str(scfg["model_name"]),
            "version": str(scfg["model_version"]),
            "terrainVersion": int(tcfg["version"]),
        },
        "registryPath": "cities.json",
        "cities": city_artifacts,
        "attribution": list(driver_bundle.attribution),
    }
