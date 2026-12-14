# Avirian Terrain v1 — Phase 1 Statistics

## Map & Grid Frame

- **Source image size:** 2816 × 1940 px
- **Pixel-to-km scale:** 0.4261 km/px (width = 1200.0 km, height = 826.7 km)
- **1 km simulation grid:** 1200 × 827 cells (cell area = 0.9996 km²)
- **Full map bounding box:** -48.717° to -41.283° lat, -131.031° to -115.769° lon
- **Archipelago land bounding box:** -48.209° to -41.755° lat, -130.020° to -117.658° lon
- **Terrain seed:** `0x4156495249414E31`
- **`terrain_v1.npz` SHA-256:** `d6c09e0df05afb7e4fd0d246b1881eff8092025a12577d64c9626d7bdd0fc93a`

## Landmass Areas

- **Total land area (native pixels):** 326,765.2 km²
- **Total land area (1 km grid):** 326,569.3 km² across 21 islands

| Island ID | Role | Area (km²) | Centroid Lat | Centroid Lon | Centroid (u, v) |
| ---: | :--- | ---: | ---: | ---: | :--- |
| 1 | Mainland | 199,697.6 | -44.426° | -122.732° | (0.456, 0.577) |
| 2 | Island | 72,336.1 | -45.224° | -128.161° | (0.812, 0.470) |
| 3 | Island | 28,630.8 | -45.813° | -118.935° | (0.207, 0.391) |
| 4 | Island | 12,082.7 | -45.649° | -121.005° | (0.343, 0.413) |
| 5 | Island | 4,550.4 | -45.301° | -126.953° | (0.733, 0.460) |
| 6 | Island | 2,428.1 | -44.670° | -121.998° | (0.408, 0.544) |
| 7 | Island | 1,378.5 | -41.994° | -120.143° | (0.287, 0.904) |
| 8 | Island | 1,235.6 | -42.924° | -124.295° | (0.559, 0.779) |
| 9 | Island | 964.7 | -46.959° | -119.224° | (0.226, 0.237) |
| 10 | Island | 901.7 | -45.481° | -118.157° | (0.156, 0.435) |
| 11 | Island | 658.8 | -45.374° | -120.191° | (0.290, 0.450) |
| 12 | Island | 439.8 | -47.235° | -125.245° | (0.621, 0.199) |

## Relief & Elevation Bands

- **Highest peak:** 2292.0 m at (-46.519°, -124.360°) / map (u=0.563, v=0.296)

| Elevation Band (m) | Area (km²) | Share of Land (%) |
| :--- | ---: | ---: |
| 0–200 m | 167,440.2 | 51.3% |
| 200–500 m | 113,303.5 | 34.7% |
| 500–1000 m | 28,450.8 | 8.7% |
| 1000–1600 m | 10,893.1 | 3.3% |
| 1600–2500 m | 6,481.7 | 2.0% |

## Land Cover Breakdown

| Class | Area (km²) | Share of Land (%) |
| :--- | ---: | ---: |
| pasture_grass | 218,591.9 | 66.9% |
| temperate_forest | 80,478.2 | 24.6% |
| tussock_alpine | 12,069.7 | 3.7% |
| bare_rock | 6,420.7 | 2.0% |
| wetland | 8,887.8 | 2.7% |
| urban | 121.0 | 0.0% |

## Valia Verification

- **On land / on mainland:** True / True
- **Detected region touches mainland west coast (Lila check):** True (region label 4)
- **Coordinates:** -45.6914°, -123.6137°
- **Elevation:** 236.3 m
- **Distance to nearest coast:** 58.5 km
- **Distance to mainland west coast (due west):** 127.0 km
- **Distance to coastal-range crest (due west):** 79.0 km (upwind crest height: 1463.0 m)
