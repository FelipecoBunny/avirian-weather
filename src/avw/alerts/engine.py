"""Section 7 ensemble-driven weather alerts engine.

Plain-language summary:
Alerts are NEVER hand-written. For each of the 7 hazard kinds (wind, rain, snow,
frost, fog, heat, thunder), we evaluate the exact Section 7 rolling-window or
daily thresholds on every ensemble member:
  - severe   : T3 reached in >= 50% of valid members
  - warning  : T2 reached in >= 50% of valid members
  - watch    : T2 reached in 25%..50% of valid members
  - advisory : T1 reached in >= 50% of valid members

Contiguous or overlapping hours of the same hazard kind are merged into clean
active/upcoming events (`endsAt > issuedAt`), publishing only `textKey` and SI
numeric `peakValue`/`peakUnit` so the iOS app handles all localization.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from avw.physics.engine import CitySimulation

_SEVERITY_RANK: dict[str, int] = {
    "advisory": 1,
    "watch": 2,
    "warning": 3,
    "severe": 4,
}


def load_alert_rules(path: str | Path = "config/alert_rules.yml") -> dict[str, Any]:
    """Load declarative Section 7 alert rules from YAML."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _rolling_sum(arr_2d: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Trailing `window`-hour sum along axis 0, preserving NaN where all hours in window are NaN."""
    nt, nm = arr_2d.shape
    out = np.full((nt, nm), np.nan, dtype=np.float64)
    for t in range(nt):
        t0 = max(0, t - window + 1)
        sl = arr_2d[t0 : t + 1, :]
        valid_any = np.any(np.isfinite(sl), axis=0)
        s = np.nansum(np.where(np.isfinite(sl), sl, 0.0), axis=0)
        out[t] = np.where(valid_any, s, np.nan)
    return out


def _rolling_max(arr_2d: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Trailing `window`-hour max along axis 0 (e.g. for fog: all 3 h < threshold iff max_3h < threshold)."""
    nt, nm = arr_2d.shape
    out = np.full((nt, nm), np.nan, dtype=np.float64)
    for t in range(nt):
        t0 = max(0, t - window + 1)
        if t - t0 + 1 < window:
            continue  # require full consecutive window for fog persistence
        sl = arr_2d[t0 : t + 1, :]
        all_valid = np.all(np.isfinite(sl), axis=0)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmax(sl, axis=0)
        out[t] = np.where(all_valid, m, np.nan)
    return out


def _member_fraction(cond_2d: NDArray[np.bool_], valid_2d: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Percentage [0, 100] of valid ensemble members satisfying `cond_2d` per row."""
    denom = np.sum(valid_2d, axis=1)
    hits = np.sum(valid_2d & cond_2d, axis=1)
    return 100.0 * np.divide(hits, denom, out=np.zeros(cond_2d.shape[0], dtype=np.float64), where=denom > 0)


def _classify_severity(
    pct_t1: float,
    pct_t2: float,
    pct_t3: float,
    watch_min: float,
    std_min: float,
) -> tuple[str | None, float]:
    """Apply Section 7 severity priority: severe > warning > watch > advisory."""
    if pct_t3 >= std_min:
        return "severe", pct_t3
    if pct_t2 >= std_min:
        return "warning", pct_t2
    if pct_t2 >= watch_min:
        return "watch", pct_t2
    if pct_t1 >= std_min:
        return "advisory", pct_t1
    return None, 0.0


def _round_peak(value: float, unit: str) -> float | int:
    if unit == "m/s":
        return round(float(value), 1)
    if unit == "mm":
        return round(float(value), 2)
    if unit == "cm":
        return round(float(value), 1)
    if unit == "C":
        return round(float(value), 1)
    if unit == "m":
        return int(round(float(value) / 10.0) * 10)
    if unit == "J/kg":
        return int(round(float(value)))
    return round(float(value), 2)


def _merge_hourly_events(
    city_id: str,
    kind: str,
    issued_at: int,
    time_unix: NDArray[np.int64],
    severities: list[str | None],
    likelihoods: list[float],
    peak_series: NDArray[np.float64],
    minimize_peak: bool,
    rule_cfg: dict[str, Any],
    span_hours: int = 1,
) -> list[dict[str, Any]]:
    """Merge contiguous active/upcoming alert hours into AlertRecord dicts."""
    alerts: list[dict[str, Any]] = []
    nt = time_unix.size
    i = 0
    while i < nt:
        if severities[i] is None:
            i += 1
            continue
        start_i = i
        best_sev = severities[i]
        best_like = likelihoods[i]
        peak_val = float(peak_series[i])
        i += 1
        while i < nt and severities[i] is not None:
            sev_i = severities[i]
            assert sev_i is not None and best_sev is not None
            if _SEVERITY_RANK[sev_i] > _SEVERITY_RANK[best_sev]:
                best_sev = sev_i
                best_like = likelihoods[i]
            elif _SEVERITY_RANK[sev_i] == _SEVERITY_RANK[best_sev]:
                best_like = max(best_like, likelihoods[i])
            if minimize_peak:
                peak_val = min(peak_val, float(peak_series[i]))
            else:
                peak_val = max(peak_val, float(peak_series[i]))
            i += 1
        end_i = i - 1

        starts_at = int(time_unix[start_i]) - (span_hours - 1) * 3600
        starts_at = max(starts_at, int(time_unix[0]))
        ends_at = int(time_unix[end_i]) + 3600

        # Publish only active or upcoming alerts (not expired history before issue hour)
        if ends_at <= issued_at:
            continue

        assert best_sev is not None
        unit = str(rule_cfg["peak_unit"])
        alerts.append(
            {
                "id": f"{city_id}-{kind}-{starts_at}",
                "kind": kind,
                "severity": best_sev,
                "issuedAt": int(issued_at),
                "startsAt": int(starts_at),
                "endsAt": int(ends_at),
                "likelihoodPct": int(round(min(100.0, max(0.0, best_like)))),
                "peakValue": _round_peak(peak_val, unit),
                "peakUnit": unit,
                "textKey": str(rule_cfg["text_keys"][best_sev]),
            }
        )
    return alerts


def generate_city_alerts(
    sim: CitySimulation,
    issued_at_utc: int,
    rules_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Derive all Section 7 AlertRecords for one city from ensemble member cubes."""
    cid = str(sim.city_cfg["id"])
    utc_offset = int(sim.city_cfg["utcOffsetSeconds"])
    local_tz = timezone(timedelta(seconds=utc_offset))
    ts = sim.time_unix
    nt = ts.size
    ens = sim.ensemble

    watch_min = float(rules_cfg["likelihood"]["watch_min_pct"])
    std_min = float(rules_cfg["likelihood"]["standard_min_pct"])
    rules = rules_cfg["rules"]
    all_alerts: list[dict[str, Any]] = []

    # Helper to build hourly severity & likelihood lists
    def _eval_hourly(
        p1: NDArray[np.float64],
        p2: NDArray[np.float64],
        p3: NDArray[np.float64],
    ) -> tuple[list[str | None], list[float]]:
        sevs: list[str | None] = []
        likes: list[float] = []
        for t in range(nt):
            s, l = _classify_severity(float(p1[t]), float(p2[t]), float(p3[t]), watch_min, std_min)
            sevs.append(s)
            likes.append(l)
        return sevs, likes

    # --- 1. WIND (1 h: mean or gust in km/h -> m/s) ---
    rw = rules["wind"]
    w_valid = np.isfinite(ens.member_wind_ms) & np.isfinite(ens.member_gust_ms)
    p1 = _member_fraction(
        (ens.member_wind_ms >= rw["t1"]["mean_kmh"] / 3.6) | (ens.member_gust_ms >= rw["t1"]["gust_kmh"] / 3.6),
        w_valid,
    )
    p2 = _member_fraction(
        (ens.member_wind_ms >= rw["t2"]["mean_kmh"] / 3.6) | (ens.member_gust_ms >= rw["t2"]["gust_kmh"] / 3.6),
        w_valid,
    )
    p3 = _member_fraction(
        (ens.member_wind_ms >= rw["t3"]["mean_kmh"] / 3.6) | (ens.member_gust_ms >= rw["t3"]["gust_kmh"] / 3.6),
        w_valid,
    )
    sevs, likes = _eval_hourly(p1, p2, p3)
    # Peak value in SI m/s: use P90/deterministic max gust so peak reflects the alert magnitude
    wind_peak = np.maximum(sim.gust_ms, np.nan_to_num(ens.gust_p90_ms, nan=0.0))
    all_alerts.extend(_merge_hourly_events(cid, "wind", issued_at_utc, ts, sevs, likes, wind_peak, False, rw, span_hours=1))

    # --- 2. RAIN (6 h rolling sum, plus 24 h alternative for T2) ---
    rr = rules["rain"]
    rain_6h = _rolling_sum(ens.member_precip_mm, int(rr["window_hours"]))
    rain_24h = _rolling_sum(ens.member_precip_mm, int(rr["t2_alt_window_hours"]))
    r_valid = np.isfinite(rain_6h)
    p1 = _member_fraction(rain_6h >= float(rr["t1"]["sum_6h_mm"]), r_valid)
    p2 = _member_fraction(
        (rain_6h >= float(rr["t2"]["sum_6h_mm"])) | (rain_24h >= float(rr["t2"]["sum_24h_mm"])),
        r_valid,
    )
    p3 = _member_fraction(rain_6h >= float(rr["t3"]["sum_6h_mm"]), r_valid)
    sevs, likes = _eval_hourly(p1, p2, p3)
    with np.errstate(all="ignore"):
        r_peak = np.maximum(
            np.nan_to_num(np.nanmedian(rain_6h, axis=1), nan=0.0),
            _rolling_sum(sim.precip_mm[:, None], 6)[:, 0],
        )
    all_alerts.extend(_merge_hourly_events(cid, "rain", issued_at_utc, ts, sevs, likes, r_peak, False, rr, span_hours=6))

    # --- 3. SNOW (6 h for T1, 12 h for T2 & T3) ---
    rs = rules["snow"]
    snow_6h = _rolling_sum(ens.member_snowfall_cm, int(rs["t1_window_hours"]))
    snow_12h = _rolling_sum(ens.member_snowfall_cm, int(rs["window_hours"]))
    s_valid = np.isfinite(snow_12h)
    p1 = _member_fraction(snow_6h >= float(rs["t1"]["sum_6h_cm"]), s_valid)
    p2 = _member_fraction(snow_12h >= float(rs["t2"]["sum_12h_cm"]), s_valid)
    p3 = _member_fraction(snow_12h >= float(rs["t3"]["sum_12h_cm"]), s_valid)
    sevs, likes = _eval_hourly(p1, p2, p3)
    with np.errstate(all="ignore"):
        s_peak = np.maximum(
            np.nan_to_num(np.nanmedian(snow_12h, axis=1), nan=0.0),
            _rolling_sum(sim.snowfall_cm[:, None], 12)[:, 0],
        )
    all_alerts.extend(_merge_hourly_events(cid, "snow", issued_at_utc, ts, sevs, likes, s_peak, False, rs, span_hours=12))

    # --- 4. FOG (3 consecutive hours below visibility threshold) ---
    rf = rules["fog"]
    vis_3h_max = _rolling_max(ens.member_visibility_m, int(rf["window_hours"]))
    f_valid = np.isfinite(vis_3h_max)
    p1 = _member_fraction(vis_3h_max < float(rf["t1"]["vis_lt_m"]), f_valid)
    p2 = _member_fraction(vis_3h_max < float(rf["t2"]["vis_lt_m"]), f_valid)
    p3 = _member_fraction(vis_3h_max < float(rf["t3"]["vis_lt_m"]), f_valid)
    sevs, likes = _eval_hourly(p1, p2, p3)
    with np.errstate(all="ignore"):
        f_peak = np.minimum(sim.visibility_m, np.nan_to_num(np.nanmedian(ens.member_visibility_m, axis=1), nan=50000.0))
    all_alerts.extend(_merge_hourly_events(cid, "fog", issued_at_utc, ts, sevs, likes, f_peak, True, rf, span_hours=3))

    # --- 5. THUNDER (1 h CAPE) ---
    rt = rules["thunder"]
    t_valid = np.isfinite(ens.member_cape_jkg)
    p1 = _member_fraction(ens.member_cape_jkg >= float(rt["t1"]["cape_jkg"]), t_valid)
    p2 = _member_fraction(ens.member_cape_jkg >= float(rt["t2"]["cape_jkg"]), t_valid)
    p3 = _member_fraction(ens.member_cape_jkg >= float(rt["t3"]["cape_jkg"]), t_valid)
    sevs, likes = _eval_hourly(p1, p2, p3)
    with np.errstate(all="ignore"):
        t_peak = np.maximum(sim.cape_jkg, np.nan_to_num(np.nanmedian(ens.member_cape_jkg, axis=1), nan=0.0))
    all_alerts.extend(_merge_hourly_events(cid, "thunder", issued_at_utc, ts, sevs, likes, t_peak, False, rt, span_hours=1))

    # --- 6 & 7. FROST & HEAT (daily local extreme) ---
    local_dates = [datetime.fromtimestamp(int(t), tz=local_tz).date() for t in ts.tolist()]
    by_day: dict[Any, list[int]] = {}
    for idx, d in enumerate(local_dates):
        by_day.setdefault(d, []).append(idx)

    r_frost = rules["frost"]
    r_heat = rules["heat"]
    for d in sorted(by_day.keys()):
        idxs = np.array(by_day[d], dtype=np.int32)
        if idxs.size < 6:
            continue
        day_start = int(ts[idxs[0]])
        day_end = int(ts[idxs[-1]]) + 3600
        if day_end <= issued_at_utc:
            continue

        t_sub = ens.member_temp_c[idxs, :]
        valid_m = np.sum(np.isfinite(t_sub), axis=0) >= max(1, idxs.size // 2)
        if not np.any(valid_m):
            continue

        with np.errstate(all="ignore"):
            dmin_m = np.nanmin(t_sub[:, valid_m], axis=0)
            dmax_m = np.nanmax(t_sub[:, valid_m], axis=0)

        # Frost check
        f_p1 = 100.0 * float(np.mean(dmin_m <= float(r_frost["t1"]["min_c"])))
        f_p2 = 100.0 * float(np.mean(dmin_m <= float(r_frost["t2"]["min_c"])))
        f_p3 = 100.0 * float(np.mean(dmin_m <= float(r_frost["t3"]["min_c"])))
        f_sev, f_like = _classify_severity(f_p1, f_p2, f_p3, watch_min, std_min)
        if f_sev is not None:
            peak_min = min(float(np.min(sim.temp_c[idxs])), float(np.median(dmin_m)))
            all_alerts.append(
                {
                    "id": f"{cid}-frost-{day_start}",
                    "kind": "frost",
                    "severity": f_sev,
                    "issuedAt": int(issued_at_utc),
                    "startsAt": day_start,
                    "endsAt": day_end,
                    "likelihoodPct": int(round(f_like)),
                    "peakValue": _round_peak(peak_min, "C"),
                    "peakUnit": "C",
                    "textKey": str(r_frost["text_keys"][f_sev]),
                }
            )

        # Heat check
        h_p1 = 100.0 * float(np.mean(dmax_m >= float(r_heat["t1"]["max_c"])))
        h_p2 = 100.0 * float(np.mean(dmax_m >= float(r_heat["t2"]["max_c"])))
        h_p3 = 100.0 * float(np.mean(dmax_m >= float(r_heat["t3"]["max_c"])))
        h_sev, h_like = _classify_severity(h_p1, h_p2, h_p3, watch_min, std_min)
        if h_sev is not None:
            peak_max = max(float(np.max(sim.temp_c[idxs])), float(np.median(dmax_m)))
            all_alerts.append(
                {
                    "id": f"{cid}-heat-{day_start}",
                    "kind": "heat",
                    "severity": h_sev,
                    "issuedAt": int(issued_at_utc),
                    "startsAt": day_start,
                    "endsAt": day_end,
                    "likelihoodPct": int(round(h_like)),
                    "peakValue": _round_peak(peak_max, "C"),
                    "peakUnit": "C",
                    "textKey": str(r_heat["text_keys"][h_sev]),
                }
            )

    # Sort deterministically: start time, then highest severity, then kind
    all_alerts.sort(key=lambda a: (int(a["startsAt"]), -_SEVERITY_RANK[str(a["severity"])], str(a["kind"])))
    return all_alerts
