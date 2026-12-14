# How to Add a New City (Zero Code Changes)

Adding a new Avirian city requires **only editing `config/cities.yml`** and regenerating its 2005–2024 climatology file. No Python code changes are needed.

---

## Step 1 — Pick the city's `(u, v)` coordinates on `borders_map.png`

Remember Avirian's 180°-rotated map convention:
* `u` runs from `0.0` (left / **East**) to `1.0` (right / **West**).
* `v` runs from `0.0` (top / **South**) to `1.0` (bottom / **North**).

Open `data/terrain/preview/hillshade.png` or `data/borders_map.png` to measure the pixel position `(px, py)` and divide by image size (`2816 × 1940` for `borders_map.png`):
* `u = px / 2816`
* `v = py / 1940`

Quick check in Python (from the repo root) to verify your point sits on land and check its elevation:

```bash
python -c "
import yaml
from PIL import Image
from avw.geo import GeoFrame
from avw.terrain.io import load_verified_terrain

u, v = 0.620, 0.410   # <-- put your candidate (u, v) here
t = load_verified_terrain('config/site.yml')
cfg = yaml.safe_load(open('config/site.yml'))['map']
w, h = Image.open(cfg['borders_image']).size
frame = GeoFrame.from_image_size(w, h, cfg['map_width_km'], cfg['center_lat'], cfg['center_lon'], cfg['grid_spacing_km'])
iy, ix = frame.uv_to_index(u, v)
print('on_land:', bool(t['land_mask'][iy, ix]), 'elev_m:', round(float(t['dem_m'][iy, ix]), 1), 'lat/lon:', frame.uv_to_latlon(u, v))
"
```

Confirm `on_land: True` before continuing.

---

## Step 2 — Add the entry to `config/cities.yml`

Append a new item under `cities:` using lowercase alphanumeric/underscore IDs (matching `^[a-z0-9_\-]+$` in the JSON schema):

```yaml
  - id: "westport"
    isCapital: false
    regionId: "lila"
    names:
      en: "Westport"
      pt: "Westport"
      es: "Westport"
      fr: "Westport"
      it: "Westport"
      ru: ""
      el: ""
      ja: ""
      zh: ""
      ko: ""
      orguinian: ""
    regionNames:
      en: "Lila"
      pt: "Lila"
      es: "Lila"
      fr: "Lila"
      it: "Lila"
      ru: "Лила"
      el: ""
      ja: ""
      zh: ""
      ko: ""
      orguinian: ""
    utcOffsetSeconds: -28800
    mapUV: [0.620, 0.410]
    urbanRadiusKm: 4.0
```

> **Note on `urbanRadiusKm`:** `terrain_v1.npz` is frozen, so adding a city uses the existing land cover at `(u, v)` without altering the frozen terrain hash. Only if you intentionally create `terrain_v2.npz` will `urbanRadiusKm` paint a new urban patch onto the land-cover raster.

---

## Step 3 — Generate the new city's 2005–2024 climatology

Run the climatology script locally (or trigger **Climatology & Calibration** from GitHub Actions and download the artifact):

```bash
python -m avw.climatology.run
```

This writes and validates `data/climatology/<id>.json` (366 daily normals).

---

## Step 4 — Test locally, commit, and push

```bash
pytest
python -m avw.run
python -m avw.validate site/v1
```

Confirm `site/v1/cities/<id>.json` and `site/v1/climatology/<id>.json` were generated and validated. Then commit and push:

```bash
git add config/cities.yml data/climatology/
git commit -m "Add city: <id>"
git push
```

The next hourly run (or a manual **Run workflow** on **Publish Avirian Weather**) will automatically publish the new city in `v1/manifest.json`, `v1/cities.json`, `v1/cities/<id>.json`, and `v1/climatology/<id>.json`.

*(Heads-up on Open-Meteo's free tier: adding up to ~10 cities stays comfortably inside the free API budget because all cities are batched into single multi-coordinate requests.)*