"""Unit and integration tests for Phase 4: sunCheck, alerts, products, schema & invariants."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr

from avw.airquality.model import compute_air_quality
from avw.alerts.engine import generate_city_alerts, load_alert_rules
from avw.astro.sun import compute_sun_check
from avw.drivers.base import DriverBundle
from avw.io.publisher import stage_validate_and_publish
from avw.physics.engine import CitySimulation, SimulationResult
from avw.physics.uncertainty import EnsembleCityOutput
from avw.physics.upstream import reconstruct_upstream_from_surface
from avw.validate.validator import ValidationError, validate_site_v1


def _make_synthetic_simulation(issued_at: int) -> tuple[dict[str, Any], DriverBundle, SimulationResult]:
    """Build a realistic 289-hour synthetic CitySimulation for Valia."""
    nt = 289
    nm = 20
    ts = issued_at + np.arange(-48, 241, dtype=np.int64) * 3600

    # Smooth diurnal summer temperature cycle around 15 C
    hrs = np.arange(nt, dtype=np.float64)
    temp_c = 15.0 + 5.0 * np.sin(2.0 * np.pi * (hrs - 14.0) / 24.0)
    dew_c = temp_c - 3.5
    rh_pct = np.full(nt, 76.0)
    wind_ms = np.full(nt, 4.2)
    gust_ms = np.full(nt, 7.8)
    wind_dir = np.full(nt, 275.0)
    precip_mm = np.zeros(nt)
    rain_mm = np.zeros(nt)
    snow_we = np.zeros(nt)
    snow_cm = np.zeros(nt)
    ptype = np.full(nt, "none", dtype=object)
    cond = np.full(nt, "partlyCloudy", dtype=object)
    # Add one clean rainy hour in the forecast window
    precip_mm[60] = 2.4
    rain_mm[60] = 2.4
    ptype[60] = "rain"
    cond[60] = "rain"

    is_day = np.sin(2.0 * np.pi * (hrs - 14.0) / 24.0) > -0.1
    ghi = np.where(is_day, 520.0, 0.0)
    uv = np.where(is_day, 6.2, 0.0)
    sun_frac = np.where(is_day, 0.7, 0.0)
    aq = compute_air_quality("valia", ts, wind_ms, precip_mm, ghi, dist_to_coast_km=58.5)

    # Synthetic ensemble cubes (20 members)
    offsets = np.linspace(-1.5, +1.5, nm)[None, :]
    ens = EnsembleCityOutput(
        member_ids=tuple(f"ecmwf:member{i:02d}" for i in range(nm)),
        n_members=nm,
        temp_p10_c=temp_c - 1.2,
        temp_p90_c=temp_c + 1.2,
        precip_p90_mm=precip_mm * 1.4,
        gust_p90_ms=gust_ms + 1.5,
        precip_prob_pct=np.where(precip_mm > 0.1, 80.0, 5.0),
        member_temp_c=temp_c[:, None] + offsets,
        member_apparent_c=(temp_c - 1.0)[:, None] + offsets,
        member_wind_ms=np.tile(wind_ms[:, None], (1, nm)),
        member_gust_ms=np.tile(gust_ms[:, None], (1, nm)),
        member_precip_mm=np.tile(precip_mm[:, None], (1, nm)),
        member_snowfall_cm=np.zeros((nt, nm)),
        member_visibility_m=np.full((nt, nm), 25000.0),
        member_cape_jkg=np.zeros((nt, nm)),
    )

    city_cfg = {
        "id": "valia",
        "isCapital": True,
        "regionId": "lila",
        "names": {"en": "Valia", "pt": "Valia", "orguinian": ""},
        "regionNames": {"en": "Lila", "pt": "Lila", "orguinian": ""},
        "utcOffsetSeconds": -28800,
        "mapUV": [0.514, 0.407],
    }

    sim = CitySimulation(
        city_cfg=city_cfg,
        lat=-45.6914,
        lon=-123.6137,
        elevation_m=236.3,
        iy=337,
        ix=583,
        time_unix=ts,
        temp_c=temp_c,
        apparent_c=temp_c - 1.0,
        dew_c=dew_c,
        rh_pct=rh_pct,
        msl_hpa=np.full(nt, 1014.2),
        station_hpa=np.full(nt, 986.1),
        msl_trend_3h_hpa=np.full(nt, 0.3),
        wind_ms=wind_ms,
        gust_ms=gust_ms,
        wind_dir_deg=wind_dir,
        cloud_pct=np.full(nt, 45.0),
        cloud_low_pct=np.full(nt, 30.0),
        cloud_mid_pct=np.full(nt, 20.0),
        cloud_high_pct=np.full(nt, 15.0),
        precip_mm=precip_mm,
        rain_mm=rain_mm,
        snow_we_mm=snow_we,
        snowfall_cm=snow_cm,
        precip_type=ptype,
        snow_depth_cm=np.zeros(nt),
        visibility_m=np.full(nt, 24500.0),
        uv_index=uv,
        ghi_wm2=ghi,
        sunshine_frac=sun_frac,
        freezing_level_m=np.full(nt, 2400.0),
        cape_jkg=np.zeros(nt),
        foehn_index=np.zeros(nt),
        condition=cond,
        is_day=is_day,
        air_quality=aq,
        ensemble=ens,
    )

    upstream = reconstruct_upstream_from_surface(
        ts, temp_c + 273.15, np.full(nt, 0.76), np.full(nt, 101420.0), np.full(nt, 6.0), np.zeros(nt)
    )
    empty_ds = xr.Dataset()
    bundle = DriverBundle(
        provider_name="test",
        issued_at_utc=issued_at,
        status="ok",
        degraded_reason=None,
        grid_ds=empty_ds,
        cities_ds=empty_ds,
        upwind_probe_ds=empty_ds,
        ensemble_cities_ds=empty_ds,
        ensemble_2d_members=[],
        spinup_cities_ds=empty_ds,
        freshness=[],
        drivers_used=["ecmwf_ifs025", "gfs_seamless", "icon_seamless"],
        input_hashes=["a" * 64],
        request_stats={"http_requests": 0},
        attribution=["Weather data by Open-Meteo.com (CC BY 4.0)."],
    )
    site_cfg = {
        "site": {"model_name": "avw-mesoscale", "model_version": "0.1.0"},
        "terrain": {"version": 1},
    }
    sim_res = SimulationResult(issued_at_utc=issued_at, upstream=upstream, cities={"valia": sim}, compute_seconds=1.23)
    return site_cfg, bundle, sim_res


def test_sun_check_valia_summer_and_winter_daylight() -> None:
    """High-precision astral sunCheck matches 45.7S summer (~15.5 h) and winter (~8.7 h)."""
    dec_ts = int(datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc).timestamp())
    jun_ts = int(datetime(2026, 6, 21, 0, 0, tzinfo=timezone.utc).timestamp())

    sc_dec = compute_sun_check(-45.6914, -123.6137, dec_ts, utc_offset_seconds=-28800, num_days=10)
    sc_jun = compute_sun_check(-45.6914, -123.6137, jun_ts, utc_offset_seconds=-28800, num_days=10)

    assert len(sc_dec) == 10 and len(sc_jun) == 10
    for rec in sc_dec + sc_jun:
        assert rec["civilDawn"] < rec["sunrise"] < rec["solarNoon"] < rec["sunset"] < rec["civilDusk"]

    daylight_dec_h = (int(sc_dec[0]["sunset"]) - int(sc_dec[0]["sunrise"])) / 3600.0
    daylight_jun_h = (int(sc_jun[0]["sunset"]) - int(sc_jun[0]["sunrise"])) / 3600.0
    assert 15.0 < daylight_dec_h < 16.2
    assert 8.2 < daylight_jun_h < 9.2


def test_alerts_all_severities_and_no_expired_history() -> None:
    """Verify advisory (>=50% T1), watch (25-50% T2), warning (>=50% T2), severe (>=50% T3)."""
    issued_at = int(datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc).timestamp())
    _, _, sim_res = _make_synthetic_simulation(issued_at)
    sim = sim_res.cities["valia"]
    rules = load_alert_rules("config/alert_rules.yml")

    # 1. Expired gale at hour 10 (t = -38 h) must NOT be published
    sim.ensemble.member_gust_ms[10, :] = 35.0
    # 2. Wind WATCH at hours 60..62: 35% of members (7/20) reach T2 gust (90 km/h = 25 m/s)
    sim.ensemble.member_gust_ms[60:63, :7] = 26.5
    # 3. Wind SEVERE at hours 90..91: 60% of members (12/20) reach T3 gust (120 km/h = 33.3 m/s)
    sim.ensemble.member_gust_ms[90:92, :12] = 35.0
    # 4. Dense FOG WARNING for 3 consecutive hours 70..72: 75% of members < 200 m
    sim.ensemble.member_visibility_m[70:73, :15] = 120.0
    # 5. Thunder ADVISORY at hour 100: 60% of members CAPE >= 300 J/kg
    sim.ensemble.member_cape_jkg[100, :12] = 450.0
    # 6. Rain WARNING via 24 h >= 50 mm rule: 60% of members get 2.5 mm/h for 24 h (60 mm)
    sim.ensemble.member_precip_mm[120:144, :12] = 2.5
    # 7. Frost WARNING on local day +3: 60% of members hit -6 C
    sim.ensemble.member_temp_c[130, :12] = -6.0

    alerts = generate_city_alerts(sim, issued_at, rules)
    by_kind_sev = {(a["kind"], a["severity"]): a for a in alerts}

    assert ("wind", "watch") in by_kind_sev
    assert ("wind", "severe") in by_kind_sev
    assert ("fog", "warning") in by_kind_sev
    assert ("thunder", "advisory") in by_kind_sev
    assert ("rain", "warning") in by_kind_sev
    assert ("frost", "warning") in by_kind_sev
    # Ensure expired wind event at hour 10 was dropped
    assert all(a["endsAt"] > issued_at for a in alerts)
    # Check localization key format & SI peakUnit
    assert by_kind_sev[("wind", "severe")]["textKey"] == "alert.wind.storm"
    assert by_kind_sev[("wind", "severe")]["peakUnit"] == "m/s"


def test_stage_validate_publish_determinism_and_rollback_safety(tmp_path: Path) -> None:
    """Publish succeeds byte-identically; invalid data fails validation without touching existing site/v1/."""
    issued_at = int(datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc).timestamp())
    site_cfg, bundle, sim_res = _make_synthetic_simulation(issued_at)
    rules = load_alert_rules("config/alert_rules.yml")

    site_dir = tmp_path / "site"
    m1 = stage_validate_and_publish(site_cfg, bundle, sim_res, rules, sequence=7, site_dir=site_dir)
    bytes_run1 = (site_dir / "v1" / "cities" / "valia.json").read_bytes()
    manifest_bytes_run1 = (site_dir / "v1" / "manifest.json").read_bytes()

    # Re-running with identical inputs produces byte-identical JSON
    m2 = stage_validate_and_publish(site_cfg, bundle, sim_res, rules, sequence=7, site_dir=site_dir)
    assert m1 == m2
    assert (site_dir / "v1" / "cities" / "valia.json").read_bytes() == bytes_run1
    assert (site_dir / "v1" / "manifest.json").read_bytes() == manifest_bytes_run1

    # Inspect published bundle structure
    valia_json = json.loads(bytes_run1.decode("utf-8"))
    assert valia_json["current"] == valia_json["hourly"][48]
    assert len(valia_json["hourly"]) == 289
    assert len(valia_json["daily"]) == 13  # -2 .. +10 local days
    assert len(valia_json["sunCheck"]) == 10

    # Mutate a copy to violate physical invariant (dewC > tempC) -> validator MUST reject it
    bad_dir = tmp_path / "bad_v1"
    bad_dir.mkdir()
    (bad_dir / "cities").mkdir()
    (bad_dir / "manifest.json").write_bytes(manifest_bytes_run1)
    (bad_dir / "cities.json").write_bytes((site_dir / "v1" / "cities.json").read_bytes())

    corrupted = json.loads(bytes_run1.decode("utf-8"))
    corrupted["hourly"][10]["dewC"] = corrupted["hourly"][10]["tempC"] + 5.0
    bad_bytes = json.dumps(corrupted, sort_keys=True).encode("utf-8")
    (bad_dir / "cities" / "valia.json").write_bytes(bad_bytes)

    with pytest.raises(ValidationError):
        validate_site_v1(bad_dir)

    # Confirm the original valid `site/v1/` is completely intact
    validate_site_v1(site_dir / "v1")
