"""Deterministic JSON writer and atomic stage -> validate -> publish pipeline.

Never publishes broken data:
  1. Serializes every JSON file deterministically (`sort_keys=True`, `allow_nan=False`,
     compact separators, trailing newline) into a temporary staging folder.
  2. Copies any existing Phase 5 climatology JSONs from `data/climatology/`.
  3. Runs full JSON Schema + physical-invariant validation on the staging folder.
  4. Only after validation passes with zero errors, swaps `site/v1/` atomically.
     If anything fails, the previous good `site/v1/` remains completely untouched.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from avw.drivers.base import DriverBundle
from avw.physics.engine import SimulationResult
from avw.products.builder import build_city_bundle, build_city_registry, build_manifest
from avw.validate.validator import validate_site_v1


def dump_canonical_json_bytes(obj: Any) -> bytes:
    """Serialize an object to deterministic UTF-8 JSON bytes (sorted keys, no NaN)."""
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    return text.encode("utf-8")


def stage_validate_and_publish(
    site_cfg: dict[str, Any],
    driver_bundle: DriverBundle,
    sim_result: SimulationResult,
    alert_rules: dict[str, Any],
    sequence: int = 1,
    site_dir: str | Path = "site",
    schemas_dir: str | Path = "schemas",
    climatology_src_dir: str | Path = "data/climatology",
) -> dict[str, Any]:
    """Build, validate, and atomically publish `site/v1/` artifacts.

    Returns the validated `manifest` dictionary on success.
    Raises `ValidationError` on failure without modifying existing `site/v1/`.
    """
    site_root = Path(site_dir)
    site_root.mkdir(parents=True, exist_ok=True)
    target_v1 = site_root / "v1"
    clim_src = Path(climatology_src_dir)
    terrain_version = int(site_cfg["terrain"]["version"])

    stage_parent = Path(tempfile.mkdtemp(prefix=".avw_stage_", dir=site_root))
    stage_v1 = stage_parent / "v1"
    try:
        (stage_v1 / "cities").mkdir(parents=True, exist_ok=True)
        (stage_v1 / "climatology").mkdir(parents=True, exist_ok=True)

        # 1. Write cities.json registry
        registry = build_city_registry(sim_result)
        (stage_v1 / "cities.json").write_bytes(dump_canonical_json_bytes(registry))

        # 2. Write each city bundle + collect SHA-256 and byte counts
        city_artifacts: list[dict[str, Any]] = []
        for cid in sorted(sim_result.cities.keys()):
            sim = sim_result.cities[cid]
            bundle = build_city_bundle(
                sim=sim,
                driver_bundle=driver_bundle,
                alert_rules=alert_rules,
                terrain_version=terrain_version,
                compute_seconds=sim_result.compute_seconds,
            )
            raw_bytes = dump_canonical_json_bytes(bundle)
            rel_path = f"cities/{cid}.json"
            (stage_v1 / rel_path).write_bytes(raw_bytes)

            # Copy precomputed Phase 5 climatology file if present
            clim_rel = f"climatology/{cid}.json"
            clim_file = clim_src / f"{cid}.json"
            if clim_file.exists():
                (stage_v1 / clim_rel).write_bytes(clim_file.read_bytes())

            city_artifacts.append(
                {
                    "id": cid,
                    "path": rel_path,
                    "climatologyPath": clim_rel,
                    "bytes": len(raw_bytes),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                }
            )

        # 3. Write manifest.json
        manifest = build_manifest(
            site_cfg=site_cfg,
            driver_bundle=driver_bundle,
            sequence=sequence,
            city_artifacts=city_artifacts,
        )
        (stage_v1 / "manifest.json").write_bytes(dump_canonical_json_bytes(manifest))

        # 4. Validate staged directory BEFORE touching live `site/v1/`
        validate_site_v1(stage_v1, schemas_dir=schemas_dir)

        # 5. Atomic promotion: swap staged v1 into site/v1/
        backup_v1 = stage_parent / "v1_prev_backup"
        if target_v1.exists():
            target_v1.rename(backup_v1)
        try:
            stage_v1.rename(target_v1)
        except Exception:
            if backup_v1.exists() and not target_v1.exists():
                backup_v1.rename(target_v1)
            raise
        # Write .nojekyll and a lightweight index landing page at site/ root
        (site_root / ".nojekyll").write_text("", encoding="utf-8")
        index_html = (
            "<!doctype html>\n"
            "<html lang='en'><head><meta charset='utf-8'>"
            "<title>Avirian Weather Data</title></head>"
            "<body style='font-family:system-ui,sans-serif;max-width:680px;margin:2rem auto;padding:0 1rem'>"
            "<h1>Avirian Weather — Static Data Endpoint (Schema 1)</h1>"
            f"<p>Sequence: <strong>{manifest['sequence']}</strong> · "
            f"Status: <strong>{manifest['status']}</strong></p>"
            "<ul>"
            "<li><a href='v1/manifest.json'>v1/manifest.json</a></li>"
            "<li><a href='v1/cities.json'>v1/cities.json</a></li>"
            "</ul></body></html>\n"
        )
        (site_root / "index.html").write_text(index_html, encoding="utf-8")

        return manifest
    finally:
        if stage_parent.exists():
            shutil.rmtree(stage_parent, ignore_errors=True)
