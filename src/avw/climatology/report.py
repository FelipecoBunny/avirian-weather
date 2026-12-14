"""Calibration report generator: Section 8 target audit, monthly tables, wind bias, & Brier score."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from avw.climatology.reanalysis import PointDailyBacktest
from avw.drivers.base import SamplePoint
from avw.drivers.open_meteo import OpenMeteoProvider
from avw.physics.orographic import (
    LTOPTransferTable,
    apply_transfer_table_point,
    compute_uplift_sensitivity_cw_array,
)
from avw.physics.uncertainty import (
    DAILY_PRECIP_PROB_THRESHOLD_MM,
    HOURLY_PRECIP_PROB_THRESHOLD_MM,
    brier_score,
    reliability_diagram,
)
from avw.physics.upstream import reconstruct_upstream_from_surface

MONTH_NAMES: tuple[str, ...] = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


@dataclass(frozen=True)
class TargetCheck:
    """Pass/fail evaluation of one Section 8 climate target."""

    key: str
    label: str
    actual: float
    target_min: float
    target_max: float
    unit: str
    passed: bool


def compute_valia_metrics(
    valia: PointDailyBacktest,
    windward: PointDailyBacktest | None,
) -> dict[str, float]:
    """Compute every Section 8 validation metric and wind-bias diagnostic."""
    n_years = max(1, int(len(np.unique(valia.year_num))))

    summer = np.isin(valia.month_num, [12, 1, 2])
    winter = np.isin(valia.month_num, [6, 7, 8])

    dtr = valia.t_max_c - valia.t_min_c
    # Count both all >= 26 C summer days and explicitly foehn-warmed (>= 26 C & foehn >= 0.15)
    summer_foehn_hot = float(np.sum(summer & (valia.t_max_c >= 26.0) & (valia.foehn_max >= 0.15))) / n_years
    summer_all_hot = float(np.sum(summer & (valia.t_max_c >= 26.0))) / n_years

    winter_cold_nights = float(np.sum(winter & (valia.t_min_c <= -4.0))) / n_years
    winter_snow_days = float(
        np.sum(winter & ((valia.snowfall_cm >= 0.1) | (valia.snow_we_mm >= 0.2)))
    ) / n_years

    annual_precip = float(np.sum(valia.precip_mm)) / n_years
    wet_days = float(np.sum(valia.precip_mm >= 1.0)) / n_years
    annual_snowfall = float(np.sum(valia.snowfall_cm)) / n_years
    snow_lying_0900 = float(np.sum(valia.snow_lying_0900)) / n_years
    med_snow_persist = float(np.median(valia.snow_episode_hours)) if valia.snow_episode_hours else 0.0

    annual_sunshine = float(np.sum(valia.sunshine_hours)) / n_years
    mean_wind = float(np.mean(valia.wind_mean_ms))
    drv_wind = float(np.mean(valia.driver_wind_mean_ms))
    gale_gust_days = float(np.sum(valia.gust_max_ms >= 25.0)) / n_years  # 90 km/h = 25.0 m/s

    if windward is not None:
        n_yr_w = max(1, int(len(np.unique(windward.year_num))))
        ww_precip = float(np.sum(windward.precip_mm)) / n_yr_w
        ww_sun = float(np.sum(windward.sunshine_hours)) / n_yr_w
        rain_shadow_ratio = ww_precip / max(annual_precip, 1e-6)
        sun_ratio = annual_sunshine / max(ww_sun, 1e-6)
    else:
        ww_precip = float("nan")
        ww_sun = float("nan")
        rain_shadow_ratio = float("nan")
        sun_ratio = float("nan")

    return {
        "summer_t_max_mean_c": float(np.mean(valia.t_max_c[summer])) if np.any(summer) else float("nan"),
        "summer_t_min_mean_c": float(np.mean(valia.t_min_c[summer])) if np.any(summer) else float("nan"),
        "summer_foehn_hot_days_ge_26c": summer_foehn_hot,
        "summer_all_hot_days_ge_26c": summer_all_hot,
        "winter_t_max_mean_c": float(np.mean(valia.t_max_c[winter])) if np.any(winter) else float("nan"),
        "winter_t_min_mean_c": float(np.mean(valia.t_min_c[winter])) if np.any(winter) else float("nan"),
        "winter_cold_nights_le_m4c": winter_cold_nights,
        "abs_min_ge_c": float(np.min(valia.t_min_c)),
        "summer_diurnal_range_c": float(np.mean(dtr[summer])) if np.any(summer) else float("nan"),
        "winter_diurnal_range_c": float(np.mean(dtr[winter])) if np.any(winter) else float("nan"),
        "annual_precip_mm": annual_precip,
        "windward_annual_precip_mm": ww_precip,
        "wet_days_ge_1mm": wet_days,
        "rain_shadow_ratio": rain_shadow_ratio,
        "winter_snow_days": winter_snow_days,
        "annual_snowfall_cm": annual_snowfall,
        "snow_lying_0900_days": snow_lying_0900,
        "median_snow_persistence_h": med_snow_persist,
        "annual_sunshine_hours": annual_sunshine,
        "windward_annual_sunshine_hours": ww_sun,
        "sunshine_ratio_vs_windward": sun_ratio,
        "mean_wind_10m_ms": mean_wind,
        "driver_mean_wind_10m_ms": drv_wind,
        "wind_bias_vs_driver_ms": mean_wind - drv_wind,
        "wind_ratio_vs_driver": mean_wind / max(drv_wind, 1e-6),
        "gale_gust_days_ge_90kmh": gale_gust_days,
    }


def evaluate_targets(
    metrics: dict[str, float],
    targets_cfg: dict[str, Any],
) -> list[TargetCheck]:
    """Compare measured backtest metrics against config/targets.yml."""
    checks: list[TargetCheck] = []
    for key, spec in targets_cfg["targets"].items():
        val = float(metrics.get(key, float("nan")))
        lo = float(spec["min"])
        hi = float(spec["max"])
        passed = bool(np.isfinite(val) and (lo <= val <= hi))
        checks.append(
            TargetCheck(
                key=key,
                label=str(spec["label"]),
                actual=val,
                target_min=lo,
                target_max=hi,
                unit=str(spec["unit"]),
                passed=passed,
            )
        )
    return checks


def compute_recent_precip_prob_calibration(
    provider: OpenMeteoProvider,
    valia_point: SamplePoint,
    transfer_table: LTOPTransferTable,
    h_ref_m: float = 1250.0,
    lookback_days: int = 21,
    era5_lag_days: int = 7,
) -> dict[str, Any] | None:
    """Evaluate Brier score & 10-bin reliability of recent operational ensemble precip prob.

    Compares downscaled multi-model ensemble precipitation probability (from
    Open-Meteo's `/v1/ensemble` past_days archive) against realized ERA5-downscaled
    precipitation over the overlapping window (excluding the last `era5_lag_days`
    where ERA5 lags real time). Logs a warning and returns None if unavailable.
    """
    try:
        now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        end_dt = (now_utc - timedelta(days=era5_lag_days)).date()
        start_dt = end_dt - timedelta(days=lookback_days - 1)
        start_unix = int(datetime(start_dt.year, start_dt.month, start_dt.day, tzinfo=timezone.utc).timestamp())
        end_unix = int(datetime(end_dt.year, end_dt.month, end_dt.day, 23, tzinfo=timezone.utc).timestamp())
        target_unix = np.arange(start_unix, end_unix + 1, 3600, dtype=np.int64)

        # Fetch ERA5 truth for the window
        era5_ds, _ = provider.fetch_reanalysis(start_dt.isoformat(), end_dt.isoformat(), [valia_point])
        e_pt = era5_ds.sel(point=valia_point.point_id)
        t2_e = e_pt["temp_2m"].to_numpy().astype(np.float64)
        rh_e = np.clip(e_pt["rh_2m"].to_numpy().astype(np.float64), 0.05, 1.0)
        p_e = e_pt["pressure_msl"].to_numpy().astype(np.float64)
        u_e = e_pt["u10"].to_numpy().astype(np.float64)
        v_e = e_pt["v10"].to_numpy().astype(np.float64)
        amb_e = np.maximum(0.0, np.nan_to_num(e_pt["precip"].to_numpy().astype(np.float64), nan=0.0))

        up_e = reconstruct_upstream_from_surface(target_unix, t2_e, rh_e, p_e, u_e, v_e, h_ref_m=h_ref_m)
        cw_e = compute_uplift_sensitivity_cw_array(
            up_e.rho_v0, up_e.gamma_m, up_e.lapse_rate_km, up_e.layer_rh, amb_e
        )
        obs_precip_h, _ = apply_transfer_table_point(
            transfer_table, valia_point.point_id, up_e.wind_dir_deg, up_e.wind_speed, up_e.n_moist, cw_e, amb_e
        )

        # Fetch archived operational ensemble over the same recent past_days window
        total_past = min(90, lookback_days + era5_lag_days + 2)
        ens_ds, _ = provider._fetch_ensemble_cities(
            [valia_point], target_unix=target_unix, past_days=total_past, forecast_days=1
        )
        ens_pt = ens_ds.sel(city=valia_point.point_id)
        t2_m = ens_pt["temp_2m"].to_numpy().astype(np.float64)
        rh_m = np.clip(ens_pt["rh_2m"].to_numpy().astype(np.float64), 0.05, 1.0)
        p_m = ens_pt["pressure_msl"].to_numpy().astype(np.float64)
        u_m = ens_pt["u10"].to_numpy().astype(np.float64)
        v_m = ens_pt["v10"].to_numpy().astype(np.float64)
        amb_m = np.maximum(0.0, ens_pt["precip"].to_numpy().astype(np.float64))

        valid_m = np.isfinite(t2_m) & np.isfinite(u_m) & np.isfinite(v_m) & np.isfinite(amb_m)
        amb_m_safe = np.where(valid_m, amb_m, 0.0)
        up_m = reconstruct_upstream_from_surface(
            target_unix,
            np.where(valid_m, t2_m, 283.15),
            np.where(valid_m, rh_m, 0.80),
            np.where(valid_m, p_m, 101325.0),
            np.where(valid_m, u_m, 5.0),
            np.where(valid_m, v_m, 0.0),
            h_ref_m=h_ref_m,
        )
        cw_m = compute_uplift_sensitivity_cw_array(
            up_m.rho_v0, up_m.gamma_m, up_m.lapse_rate_km, up_m.layer_rh, amb_m_safe
        )
        fcst_precip_m, _ = apply_transfer_table_point(
            transfer_table,
            valia_point.point_id,
            up_m.wind_dir_deg,
            up_m.wind_speed,
            up_m.n_moist,
            cw_m,
            amb_m_safe,
        )
        fcst_precip_m = np.where(valid_m, fcst_precip_m, np.nan)

        # Hourly probability (>= 0.1 mm/h) vs realized ERA5 (>= 0.1 mm/h)
        denom_h = np.sum(np.isfinite(fcst_precip_m), axis=1)
        keep_h = denom_h >= 10
        if int(np.sum(keep_h)) < 48:
            print(
                f"[avw.climatology] Brier calibration skipped: only {int(np.sum(keep_h))} overlapping hours with >=10 members.",
                file=sys.stderr,
                flush=True,
            )
            return None

        prob_h = np.sum(
            np.isfinite(fcst_precip_m) & (fcst_precip_m >= HOURLY_PRECIP_PROB_THRESHOLD_MM), axis=1
        ) / np.maximum(denom_h, 1)
        obs_h = obs_precip_h >= HOURLY_PRECIP_PROB_THRESHOLD_MM

        bs_h = brier_score(prob_h[keep_h], obs_h[keep_h])
        clim_h = float(np.mean(obs_h[keep_h]))
        bss_h = 1.0 - bs_h / max(clim_h * (1.0 - clim_h), 1e-6)
        rel_h = reliability_diagram(prob_h[keep_h], obs_h[keep_h], n_bins=10)

        # Daily probability (>= 0.2 mm/day) over full 24 h UTC blocks
        n_days = target_unix.size // 24
        prob_d_list, obs_d_list = [], []
        for d in range(n_days):
            sl = slice(d * 24, (d + 1) * 24)
            sub = fcst_precip_m[sl, :]
            vm = np.sum(np.isfinite(sub), axis=0) >= 20
            if int(np.sum(vm)) < 10:
                continue
            dsum_m = np.nansum(np.where(np.isfinite(sub[:, vm]), sub[:, vm], 0.0), axis=0)
            prob_d_list.append(float(np.mean(dsum_m >= DAILY_PRECIP_PROB_THRESHOLD_MM)))
            obs_d_list.append(bool(np.sum(obs_precip_h[sl]) >= DAILY_PRECIP_PROB_THRESHOLD_MM))

        prob_d = np.array(prob_d_list, dtype=np.float64)
        obs_d = np.array(obs_d_list, dtype=bool)
        bs_d = brier_score(prob_d, obs_d) if prob_d.size >= 5 else float("nan")
        clim_d = float(np.mean(obs_d)) if obs_d.size >= 5 else float("nan")
        bss_d = (1.0 - bs_d / max(clim_d * (1.0 - clim_d), 1e-6)) if np.isfinite(bs_d) else float("nan")

        return {
            "window": f"{start_dt.isoformat()} to {end_dt.isoformat()}",
            "n_hours": int(np.sum(keep_h)),
            "n_days": int(prob_d.size),
            "n_members": int(fcst_precip_m.shape[1]),
            "hourly_brier": round(bs_h, 4),
            "hourly_bss": round(bss_h, 3),
            "hourly_base_rate": round(clim_h, 3),
            "daily_brier": round(bs_d, 4) if np.isfinite(bs_d) else None,
            "daily_bss": round(bss_d, 3) if np.isfinite(bss_d) else None,
            "hourly_reliability": rel_h,
        }
    except Exception as exc:
        print(f"[avw.climatology] Brier calibration skipped: {exc}", file=sys.stderr, flush=True)
        return None


def _format_monthly_table(bt: PointDailyBacktest) -> list[str]:
    """Build a 12-month + Annual climatology summary table in Markdown."""
    n_years = max(1, int(len(np.unique(bt.year_num))))
    lines = [
        "| Month | Tmax (°C) | Tmin (°C) | DTR (°C) | Precip (mm) | Wet Days (≥1 mm) | Snow (cm) | Sunshine (h) | Wind (m/s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in range(1, 13):
        mask = bt.month_num == m
        if not np.any(mask):
            continue
        tmax = float(np.mean(bt.t_max_c[mask]))
        tmin = float(np.mean(bt.t_min_c[mask]))
        dtr = tmax - tmin
        pmm = float(np.sum(bt.precip_mm[mask])) / n_years
        wd = float(np.sum(bt.precip_mm[mask] >= 1.0)) / n_years
        scm = float(np.sum(bt.snowfall_cm[mask])) / n_years
        sun = float(np.sum(bt.sunshine_hours[mask])) / n_years
        w = float(np.mean(bt.wind_mean_ms[mask]))
        lines.append(
            f"| {MONTH_NAMES[m-1]} | {tmax:.1f} | {tmin:.1f} | {dtr:.1f} | {pmm:.1f} | {wd:.1f} | {scm:.1f} | {sun:.1f} | {w:.2f} |"
        )

    # Annual row
    tmax_a = float(np.mean(bt.t_max_c))
    tmin_a = float(np.mean(bt.t_min_c))
    lines.append(
        f"| **Annual** | **{tmax_a:.1f}** | **{tmin_a:.1f}** | **{tmax_a - tmin_a:.1f}** | "
        f"**{float(np.sum(bt.precip_mm))/n_years:.1f}** | **{float(np.sum(bt.precip_mm >= 1.0))/n_years:.1f}** | "
        f"**{float(np.sum(bt.snowfall_cm))/n_years:.1f}** | **{float(np.sum(bt.sunshine_hours))/n_years:.1f}** | "
        f"**{float(np.mean(bt.wind_mean_ms)):.2f}** |"
    )
    return lines


def render_calibration_report(
    valia: PointDailyBacktest,
    windward: PointDailyBacktest | None,
    metrics: dict[str, float],
    checks: list[TargetCheck],
    calibration_params: dict[str, Any],
    precip_cal: dict[str, Any] | None = None,
) -> str:
    """Format the full Phase 5 `calibration_report.md` document."""
    n_pass = sum(1 for c in checks if c.passed)
    lines: list[str] = [
        f"# Avirian Weather — Phase 5 Calibration Report ({valia.years[0]}–{valia.years[1]} ERA5)",
        "",
        f"- **Valia location:** {valia.lat:.4f}°, {valia.lon:.4f}°, elevation **{valia.elevation_m:.1f} m** (local UTC{valia.utc_offset_seconds // 3600:+d})",
        f"- **Targets passed:** **{n_pass} / {len(checks)}**",
        f"- **Rain-shadow ratio (windward / Valia):** **{metrics['rain_shadow_ratio']:.2f}×** "
        f"({metrics['windward_annual_precip_mm']:.1f} mm vs {metrics['annual_precip_mm']:.1f} mm)",
        f"- **Wind bias vs ERA5 marine driver:** Valia mean **{metrics['mean_wind_10m_ms']:.2f} m/s** vs "
        f"ERA5 ocean driver **{metrics['driver_mean_wind_10m_ms']:.2f} m/s** "
        f"(bias **{metrics['wind_bias_vs_driver_ms']:+.2f} m/s**, ratio **{metrics['wind_ratio_vs_driver']:.2f}×**)",
        f"- **Summer days ≥ 26 °C:** {metrics['summer_all_hot_days_ge_26c']:.1f}/summer total "
        f"({metrics['summer_foehn_hot_days_ge_26c']:.1f}/summer with foehn index ≥ 0.15)",
        "",
        "## Structural Parameters (`config/calibration.yml`)",
        "",
        "| Parameter | Current Value | Allowed Window | Unit |",
        "| :--- | ---: | :--- | :--- |",
    ]
    for pname, spec in sorted(calibration_params.items()):
        lines.append(f"| `{pname}` | {spec['value']} | [{spec['min']}, {spec['max']}] | {spec['unit']} |")

    lines += [
        "",
        "## Section 8 Climate Target Validation (Valia)",
        "",
        "| Target | Actual | Window | Status |",
        "| :--- | ---: | :--- | :---: |",
    ]
    for c in checks:
        status = "PASS" if c.passed else "FAIL"
        lines.append(
            f"| {c.label} | {c.actual:.2f} {c.unit} | [{c.target_min:.1f}, {c.target_max:.1f}] {c.unit} | **{status}** |"
        )

    lines += [
        "",
        "## Monthly Climatology — Valia",
        "",
        *_format_monthly_table(valia),
    ]

    if windward is not None:
        lines += [
            "",
            f"## Monthly Climatology — Windward-Coast Test Point ({windward.lat:.4f}°, {windward.lon:.4f}°, {windward.elevation_m:.1f} m)",
            "",
            *_format_monthly_table(windward),
        ]

    lines += ["", "## Precipitation Probability Calibration (Brier Score & Reliability)", ""]
    if precip_cal is not None:
        lines += [
            f"- **Verification window:** {precip_cal['window']} ({precip_cal['n_hours']} hours, {precip_cal['n_days']} days, {precip_cal['n_members']} ensemble members vs ERA5-downscaled truth)",
            f"- **Hourly (≥ 0.1 mm/h):** Brier score = **{precip_cal['hourly_brier']:.4f}** (base rate {precip_cal['hourly_base_rate']:.3f}, Brier Skill Score = **{precip_cal['hourly_bss']:+.3f}**)",
        ]
        if precip_cal["daily_brier"] is not None:
            lines.append(
                f"- **Daily (≥ 0.2 mm/day):** Brier score = **{precip_cal['daily_brier']:.4f}** (Brier Skill Score = **{precip_cal['daily_bss']:+.3f}**)"
            )
        lines += [
            "",
            "| Forecast Prob Bin | Sample Count | Mean Forecast Prob | Observed Wet Freq |",
            "| :--- | ---: | ---: | ---: |",
        ]
        for row in precip_cal["hourly_reliability"]:
            mf = f"{row['mean_forecast']:.3f}" if np.isfinite(row["mean_forecast"]) else "—"
            of = f"{row['observed_freq']:.3f}" if np.isfinite(row["observed_freq"]) else "—"
            lines.append(f"| {row['bin_low']:.1f}–{row['bin_high']:.1f} | {row['count']} | {mf} | {of} |")
    else:
        lines.append("_Skipped or recent ensemble archive unavailable in this run._")

    return "\n".join(lines) + "\n"
