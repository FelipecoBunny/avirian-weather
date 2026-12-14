# Avirian Weather — Server-Side Simulation Pipeline

**Avirian Weather** is a deterministic, physics-based mesoscale weather simulation pipeline for **Avirian**, a fictional mid-sized South Pacific archipelago near Point Nemo (45°S, 123.4°W).

Instead of inventing scripted storms or random weather, the pipeline fetches live global atmospheric models (ECMWF IFS, NOAA GFS, DWD ICON, and their 122 ensemble members) from free open data and physically downscales them onto Avirian's 1 km terrain every hour. Static Schema 1 JSON files are validated and published to GitHub Pages so client apps do **zero** weather math and every device displays byte-identical numbers.

---

## Live Endpoints (Schema 1)

Base URL: `https://felipecobunny.github.io/avirian-weather/v1/`

| File | URL | Purpose |
| :--- | :--- | :--- |
| Manifest | `v1/manifest.json` | Issue time, `sequence` (cache-buster), `status`, file hashes, and attribution |
| City Registry | `v1/cities.json` | All configured cities, localized names, coordinates, elevation, and timezone |
| City Forecast | `v1/cities/valia.json` | `current`, 289 hourly records (`-48 h` to `+240 h`), 13 daily summaries, air quality, alerts, `sunCheck`, and `provenance` |
| Daily Normals | `v1/climatology/valia.json` | 366-day ERA5 (2005–2024) normals (`tMax`/`tMin` mean & P10/P90, precipitation, snow probability) |

**Client cache-busting:** Fetch `manifest.json` without caching, read `sequence`, then fetch `cities/valia.json?s=<sequence>` and `climatology/valia.json?s=<sequence>`.

---

## Repository Layout

```text
avirian-weather/
├── .github/workflows/
│   ├── publish.yml          # Hourly (:17 UTC) simulation, validation & GitHub Pages deploy
│   ├── climatology.yml      # Manual 2005–2024 ERA5 reanalysis & calibration job
│   ├── tests.yml            # Pytest + frozen terrain SHA-256 verification on push/PR
│   └── keepalive.yml        # Twice-monthly Actions API timer refresh (prevents 60-day pause)
├── config/
│   ├── site.yml             # Map scale/anchor, frozen terrain SHA-256, driver settings
│   ├── cities.yml           # City definitions (add new cities here — zero code changes)
│   ├── alert_rules.yml      # Declarative T1/T2/T3 alert rules and localization keys
│   ├── calibration.yml      # Structural parameters and allowed calibration windows
│   └── targets.yml          # Validation-only climate targets for Valia
├── data/
│   ├── borders_map.png      # Source 180°-rotated coastline & region borders map
│   ├── terrain/             # Frozen terrain_v1.npz, rivers.geojson, stats.md, preview/*.png
│   └── climatology/         # Validated 2005–2024 climatology JSONs & calibration_report.md
├── schemas/                 # JSON Schema Draft 2020-12 contracts for all published files
├── src/avw/                 # Typed Python 3.12 simulation package
│   ├── geo.py               # 180°-rotated map projection & grid frame
│   ├── rng.py               # SplitMix64 deterministic hashing & procedural terrain noise
│   ├── terrain/             # Mask extraction, DEM synthesis, hydrology, land cover, derivatives
│   ├── drivers/             # Swappable DriverProvider interface, OpenMeteoProvider, disk cache
│   ├── physics/             # Modules A–J, L–M, and unified engine.py
│   ├── airquality/          # Module K pristine marine air quality & revised EEA EAQI
│   ├── astro/               # High-precision 10-day sunCheck via astral
│   ├── alerts/              # Ensemble-driven alert generator
│   ├── products/            # Schema 1 JSON assembly & rounding
│   ├── validate/            # JSON Schema + physical-invariant validator
│   ├── io/                  # Canonical JSON serializer & atomic staging publisher
│   ├── climatology/         # Year-chunked ERA5 reanalysis backtest & calibration report
│   └── run.py               # End-to-end production CLI
├── tests/                   # Offline unit tests for every module
└── docs/
    ├── science.md           # Plain-language guide to every physics module & references
    └── add_a_city.md        # Step-by-step guide to adding new cities
```

---

## Local Quickstart (macOS / Linux)

Requires **Python 3.12+**.

```bash
# 1. Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install the package and test dependencies
pip install -e ".[dev]"

# 3. Run the offline unit test suite (no internet required)
pytest

# 4. Run a full live forecast and publish locally to site/v1/
python -m avw.run

# 5. Double-check schema and physical invariants on site/v1/
python -m avw.validate site/v1
```

Other useful commands:
* `python -m avw.climatology.run` — Rebuild 2005–2024 ERA5 daily normals and `data/climatology/calibration_report.md` (uses `.cache/climatology/era5/` after the first download).
* `python -m avw.terrain.build` — Regenerate terrain previews/stats (only used when authoring a new terrain version; `terrain_v1.npz` is frozen by SHA-256).

---

## Key Guarantees

1. **Deterministic & auditable:** Identical inputs produce byte-identical JSON files. All pseudo-randomness uses SplitMix64 keyed by integers (never `random`, `numpy.random`, or `hash()`), and every raw upstream API payload is SHA-256 logged in `provenance.inputHashes`.
2. **Frozen terrain integrity:** The pipeline verifies `data/terrain/terrain_v1.npz` against the SHA-256 stored in `config/site.yml` on every run and refuses to execute if it does not match.
3. **Never publishes broken data:** Outputs are written to a staging directory and checked against JSON Schema **and** physical invariants (`dewC <= tempC`, `gustMs >= windMs`, `rainMm + snowWeMm == precipMm`, strictly increasing hourly timestamps, no `NaN`/`Infinity`) before swapping into `site/v1/`. In CI, GitHub Pages only deploys if the entire build and validation job succeeds.
4. **Tune causes, never effects:** Structural parameters in `config/calibration.yml` are validated against declared windows; outputs are never clipped or bias-corrected to hit a target.

---

## Troubleshooting

### `TerrainIntegrityError: Terrain SHA-256 mismatch`
* **Cause:** `data/terrain/terrain_v1.npz` is missing, corrupted, or was regenerated without updating `config/site.yml`.
* **Fix:** Restore the committed `data/terrain/terrain_v1.npz` (`git checkout -- data/terrain/terrain_v1.npz`). Never overwrite a frozen terrain version in place—if you intentionally redesign terrain, bump `terrain.version` to `2` (`terrain_v2.npz`) and document the migration.

### `HTTP 429` rate-limit messages from Open-Meteo
* **Cause:** Open-Meteo's free tier allows 600 call-units/minute and 10,000/day. Running multiple cold-cache fetches back-to-back (or a fresh 20-year ERA5 download) can briefly hit the per-minute cap.
* **Fix:** `CachedHttpClient` automatically waits with deterministic SplitMix64 backoff and retries up to 5 times. On cold ERA5 downloads, keep `--pace-seconds 9.0` (the default) or run a smaller year chunk via `--start-year` / `--end-year`.

### `manifest.json` reports `"status": "degraded"`
* **Cause:** Either one of the three deterministic models (`ecmwf_ifs025`, `gfs_seamless`, `icon_seamless`) failed to respond during the run, or the newest upstream model initialization is older than `stale_after_hours` (18 h).
* **Fix:** Check the `degradedReason` field in `manifest.json` and the **Publish Avirian Weather** Actions logs. Usually resolves automatically on the next hourly run once the upstream NWP center finishes its delayed cycle.

### `git push` rejected with `without 'workflow' scope`
* **Cause:** GitHub requires the `workflow` permission on Personal Access Tokens whenever a commit modifies files inside `.github/workflows/`.
* **Fix:** On GitHub, go to **Settings → Developer settings → Personal access tokens**, enable the **`workflow`** scope (or **Workflows: Read and write** for fine-grained tokens), save, and run `git push` again.

### Scheduled hourly runs stopped after 2 months of no commits
* **Cause:** GitHub automatically pauses `cron` workflows after 60 days with no repository activity.
* **Fix:** `.github/workflows/keepalive.yml` refreshes the timer twice monthly via `gh workflow enable`. If GitHub still paused the schedule, open the **Actions** tab → **Publish Avirian Weather** → click **Enable workflow**.

### `ValidationError` during `avw.run` or `avw.validate`
* **Cause:** A schema mismatch or broken physical invariant was caught in staging before publishing.
* **Fix:** Read the exact field and hour index printed by `[avw.validate] FAILED`. Existing live data on GitHub Pages remains untouched until the issue is fixed.

---

## Further Reading

* [Plain-Language Science & Module Guide (`docs/science.md`)](docs/science.md)
* [How to Add a New City (`docs/add_a_city.md`)](docs/add_a_city.md)
* [Phase 5 Calibration Report (`data/climatology/calibration_report.md`)](data/climatology/calibration_report.md)

## Data Attribution

Weather data by [Open-Meteo.com](https://open-meteo.com/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (non-commercial free tier), incorporating ECMWF IFS/ENS, NOAA GFS/GEFS, DWD ICON/ICON-EPS, and Copernicus ERA5 reanalysis.