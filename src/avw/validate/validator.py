"""Schema + physical-invariant validator for Avirian Weather published site/v1/.

Every hourly CI run validates the staged output directory BEFORE promoting it to
`site/v1/`. Any schema mismatch, NaN/Infinity, broken physical invariant, or
manifest hash discrepancy raises `ValidationError` and aborts deployment.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


class ValidationError(RuntimeError):
    """Raised when staged JSON fails schema or physical-invariant validation."""


def _load_json_strict(path: Path) -> Any:
    """Parse JSON rejecting NaN, Infinity, and -Infinity."""
    def _reject_const(tok: str) -> None:
        raise ValidationError(f"Illegal non-finite JSON token {tok!r} in {path}")

    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(f"Failed to parse JSON {path}: {exc}") from exc


def _load_validator(schema_path: Path) -> Draft202012Validator:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _check_schema(validator: Draft202012Validator, data: Any, label: str) -> list[str]:
    errors: list[str] = []
    for err in sorted(validator.iter_errors(data), key=lambda e: list(e.path)):
        loc = ".".join(str(p) for p in err.path) or "<root>"
        errors.append(f"[schema:{label}] {loc}: {err.message}")
    return errors


def _check_city_bundle_invariants(bundle: dict[str, Any], label: str) -> list[str]:
    """Enforce all physical, mathematical, and consistency invariants on one CityBundle."""
    errs: list[str] = []
    issued_at = int(bundle["issuedAt"])
    hourly = bundle["hourly"]
    daily = bundle["daily"]
    current = bundle["current"]
    aq = bundle["airQuality"]
    sun_check = bundle["sunCheck"]

    # 1. Strictly increasing hourly timestamps (+3600 s) & exact current == issue hour
    times = [int(h["t"]) for h in hourly]
    for i in range(1, len(times)):
        if times[i] - times[i - 1] != 3600:
            errs.append(f"[{label}] hourly timestamps not strictly +3600 s at idx {i}: {times[i-1]} -> {times[i]}")
            break

    if issued_at not in times:
        errs.append(f"[{label}] issuedAt={issued_at} missing from hourly timeline")
    else:
        issue_rec = hourly[times.index(issued_at)]
        if current != issue_rec:
            errs.append(f"[{label}] `current` is not identical to hourly record at issuedAt={issued_at}")

    # 2. Per-hour physical invariants
    for i, h in enumerate(hourly):
        t_c = float(h["tempC"])
        td_c = float(h["dewC"])
        w = float(h["windMs"])
        g = float(h["gustMs"])
        p = float(h["precipMm"])
        r = float(h["rainMm"])
        swe = float(h["snowWeMm"])
        scm = float(h["snowfallCm"])
        ptype = str(h["precipType"])

        if td_c > t_c + 1e-6:
            errs.append(f"[{label}] hour {i}: dewC ({td_c}) > tempC ({t_c})")
        if g < w - 1e-6:
            errs.append(f"[{label}] hour {i}: gustMs ({g}) < windMs ({w})")
        if float(h["tempP10C"]) > float(h["tempP90C"]) + 1e-6:
            errs.append(f"[{label}] hour {i}: tempP10C > tempP90C")

        # Sum consistency: rainMm + snowWeMm == precipMm
        if abs((r + swe) - p) > 0.011:
            errs.append(f"[{label}] hour {i}: rainMm ({r}) + snowWeMm ({swe}) != precipMm ({p})")

        # Precipitation type consistency with amounts and temperature profile
        if ptype == "none":
            if p > 0.0 or r > 0.0 or swe > 0.0 or scm > 0.0:
                errs.append(f"[{label}] hour {i}: precipType='none' but precip/snow non-zero")
        else:
            if p <= 0.0:
                errs.append(f"[{label}] hour {i}: precipType={ptype!r} but precipMm=0")
            if ptype == "snow" and t_c > 5.0:
                errs.append(f"[{label}] hour {i}: precipType='snow' at implausible tempC={t_c}")
            if ptype == "freezingRain" and t_c > 1.0:
                errs.append(f"[{label}] hour {i}: precipType='freezingRain' at tempC={t_c}")
            if ptype == "rain" and swe > 0.0:
                errs.append(f"[{label}] hour {i}: precipType='rain' has non-zero snowWeMm={swe}")

        # Nighttime UV and GHI consistency
        if not bool(h["isDay"]) and (float(h["uvIndex"]) > 0.0 or int(h["ghiWm2"]) > 0):
            errs.append(f"[{label}] hour {i}: non-zero UV or GHI during night (isDay=False)")

    # 3. Daily invariants and strictly increasing dates
    dates = [str(d["date"]) for d in daily]
    if dates != sorted(set(dates)):
        errs.append(f"[{label}] daily dates are not strictly increasing")

    for d in daily:
        dt = d["date"]
        if float(d["tMinC"]) > float(d["tMaxC"]) + 1e-6:
            errs.append(f"[{label}] day {dt}: tMinC > tMaxC")
        if float(d["tMaxP10C"]) > float(d["tMaxP90C"]) + 1e-6:
            errs.append(f"[{label}] day {dt}: tMaxP10C > tMaxP90C")
        if float(d["tMinP10C"]) > float(d["tMinP90C"]) + 1e-6:
            errs.append(f"[{label}] day {dt}: tMinP10C > tMinP90C")
        if float(d["apparentMinC"]) > float(d["apparentMaxC"]) + 1e-6:
            errs.append(f"[{label}] day {dt}: apparentMinC > apparentMaxC")
        if float(d["dewMinC"]) > float(d["dewMaxC"]) + 1e-6:
            errs.append(f"[{label}] day {dt}: dewMinC > dewMaxC")
        if float(d["gustMaxMs"]) < float(d["windMaxMs"]) - 1e-6:
            errs.append(f"[{label}] day {dt}: gustMaxMs < windMaxMs")
        if float(d["rainMm"]) > float(d["precipMm"]) + 0.02:
            errs.append(f"[{label}] day {dt}: rainMm > precipMm")

    # 4. Air quality timeline parity & PM2.5 <= PM10
    aq_times = [int(a["t"]) for a in aq["hourly"]]
    if aq_times != times:
        errs.append(f"[{label}] airQuality.hourly timestamps do not match weather hourly timestamps")
    elif aq["current"] != aq["hourly"][times.index(issued_at)]:
        errs.append(f"[{label}] airQuality.current does not match issue-hour airQuality record")
    for i, a in enumerate(aq["hourly"]):
        if float(a["pm25"]) > float(a["pm10"]) + 1e-6:
            errs.append(f"[{label}] airQuality hour {i}: pm25 > pm10")

    # 5. Alerts chronological validity
    for a in bundle["alerts"]:
        if int(a["endsAt"]) <= int(a["startsAt"]):
            errs.append(f"[{label}] alert {a['id']}: endsAt <= startsAt")
        if int(a["endsAt"]) <= issued_at:
            errs.append(f"[{label}] alert {a['id']}: expired alert published (endsAt <= issuedAt)")

    # 6. sunCheck strict ordering per day
    for s in sun_check:
        order = (int(s["civilDawn"]), int(s["sunrise"]), int(s["solarNoon"]), int(s["sunset"]), int(s["civilDusk"]))
        if not (order[0] < order[1] < order[2] < order[3] < order[4]):
            errs.append(f"[{label}] sunCheck {s['date']}: events not strictly ordered: {order}")

    return errs


def validate_site_v1(
    v1_dir: str | Path,
    schemas_dir: str | Path = "schemas",
) -> None:
    """Validate an entire staged `site/v1/` directory; raises ValidationError on any failure."""
    root = Path(v1_dir)
    sdir = Path(schemas_dir)
    errors: list[str] = []

    v_manifest = _load_validator(sdir / "manifest.schema.json")
    v_cities = _load_validator(sdir / "cities.schema.json")
    v_bundle = _load_validator(sdir / "city_bundle.schema.json")
    v_clim = _load_validator(sdir / "climatology.schema.json")

    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise ValidationError(f"Missing manifest.json in {root}")
    manifest = _load_json_strict(manifest_path)
    errors.extend(_check_schema(v_manifest, manifest, "manifest.json"))

    reg_path = root / str(manifest.get("registryPath", "cities.json"))
    if not reg_path.exists():
        raise ValidationError(f"Missing city registry {reg_path}")
    registry = _load_json_strict(reg_path)
    errors.extend(_check_schema(v_cities, registry, "cities.json"))

    reg_ids = [str(c["id"]) for c in registry.get("cities", [])]
    man_ids = [str(c["id"]) for c in manifest.get("cities", [])]
    if sorted(reg_ids) != sorted(man_ids):
        errors.append(f"City ID mismatch between manifest ({man_ids}) and cities.json ({reg_ids})")

    for entry in manifest.get("cities", []):
        cid = str(entry["id"])
        cpath = root / str(entry["path"])
        if not cpath.exists():
            errors.append(f"Missing city bundle file: {cpath}")
            continue

        raw_bytes = cpath.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if len(raw_bytes) != int(entry["bytes"]):
            errors.append(f"Byte-length mismatch for {cpath}: manifest={entry['bytes']}, actual={len(raw_bytes)}")
        if actual_sha != str(entry["sha256"]):
            errors.append(f"SHA-256 mismatch for {cpath}: manifest={entry['sha256']}, actual={actual_sha}")

        bundle = _load_json_strict(cpath)
        errors.extend(_check_schema(v_bundle, bundle, f"cities/{cid}.json"))
        if not errors:
            errors.extend(_check_city_bundle_invariants(bundle, f"cities/{cid}.json"))

        # Validate climatology file if already generated (Phase 5)
        clim_path = root / str(entry["climatologyPath"])
        if clim_path.exists():
            clim = _load_json_strict(clim_path)
            errors.extend(_check_schema(v_clim, clim, f"climatology/{cid}.json"))

    if errors:
        joined = "\n  - ".join(errors[:25])
        extra = f"\n  ... (+{len(errors) - 25} more errors)" if len(errors) > 25 else ""
        raise ValidationError(f"Validation failed with {len(errors)} error(s):\n  - {joined}{extra}")
