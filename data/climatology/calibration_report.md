# Avirian Weather — Phase 5 Calibration Report (2005–2024 ERA5)

- **Valia location:** -45.6922°, -123.6099°, elevation **236.3 m** (local UTC-8)
- **Targets passed:** **10 / 20**
- **Rain-shadow ratio (windward / Valia):** **4.92×** (5083.1 mm vs 1032.4 mm)
- **Wind bias vs ERA5 marine driver:** Valia mean **5.17 m/s** vs ERA5 ocean driver **9.58 m/s** (bias **-4.41 m/s**, ratio **0.54×**)
- **Summer days ≥ 26 °C:** 0.0/summer total (0.0/summer with foehn index ≥ 0.15)

## Structural Parameters (`config/calibration.yml`)

| Parameter | Current Value | Allowed Window | Unit |
| :--- | ---: | :--- | :--- |
| `coastal_range_crest_distance_km` | 48.0 | [35.0, 60.0] | km |
| `coastal_range_crest_height_m` | 1250.0 | [900.0, 1500.0] | m |
| `fetch_time_scale_s` | 14400.0 | [7200.0, 28800.0] | s |
| `foehn_mixing_efficiency` | 0.55 | [0.3, 0.8] | 1 |
| `map_center_lat` | -45.0 | [-47.5, -42.5] | deg |
| `thermal_inertia_scale` | 1.0 | [0.7, 1.3] | 1 |
| `valia_target_elevation_m` | 220.0 | [150.0, 300.0] | m |

## Section 8 Climate Target Validation (Valia)

| Target | Actual | Window | Status |
| :--- | ---: | :--- | :---: |
| Summer (Dec-Feb) mean daily max | 15.02 °C | [19.0, 22.0] °C | **FAIL** |
| Summer (Dec-Feb) mean daily min | 10.28 °C | [8.0, 10.0] °C | **FAIL** |
| Summer foehn-warmed days with max >= 26 °C | 0.00 days/summer | [3.0, 10.0] days/summer | **FAIL** |
| Winter (Jun-Aug) mean daily max | 7.78 °C | [7.0, 10.0] °C | **PASS** |
| Winter (Jun-Aug) mean daily min | 4.57 °C | [-2.0, 1.0] °C | **FAIL** |
| Winter nights with min <= -4 °C | 0.00 nights/winter | [3.0, 12.0] nights/winter | **FAIL** |
| 20-year absolute minimum (>= -8 °C) | -1.15 °C | [-8.5, 5.0] °C | **PASS** |
| Summer mean diurnal temperature range | 4.74 °C | [10.0, 13.0] °C | **FAIL** |
| Winter mean diurnal temperature range | 3.21 °C | [7.0, 10.0] °C | **FAIL** |
| Annual precipitation | 1032.42 mm/yr | [600.0, 900.0] mm/yr | **FAIL** |
| Days per year with >= 1 mm precipitation | 123.75 days/yr | [90.0, 130.0] days/yr | **PASS** |
| Windward-coast / Valia precipitation ratio | 4.92 x | [1.8, 10.0] x | **PASS** |
| Light snow days per winter (Jun-Aug) | 0.55 days/winter | [4.0, 12.0] days/winter | **FAIL** |
| Mean seasonal snowfall (< 30 cm) | 0.26 cm/yr | [0.0, 30.0] cm/yr | **PASS** |
| Snow lying >= 1 cm at 09:00 local (< 8 days/yr) | 0.00 days/yr | [0.0, 8.0] days/yr | **PASS** |
| Median snow-cover episode persistence (<= 24 h) | 0.00 hours | [0.0, 24.0] hours | **PASS** |
| Annual bright sunshine hours | 1970.45 h/yr | [1700.0, 2100.0] h/yr | **PASS** |
| Valia / windward-coast sunshine ratio (markedly sunnier) | 1.62 x | [1.1, 5.0] x | **PASS** |
| Mean 10 m wind speed | 5.17 m/s | [3.0, 5.0] m/s | **FAIL** |
| Days per year with gusts >= 90 km/h (25 m/s) | 1.00 days/yr | [1.0, 15.0] days/yr | **PASS** |

## Monthly Climatology — Valia

| Month | Tmax (°C) | Tmin (°C) | DTR (°C) | Precip (mm) | Wet Days (≥1 mm) | Snow (cm) | Sunshine (h) | Wind (m/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jan | 15.3 | 10.5 | 4.8 | 62.6 | 8.4 | 0.0 | 237.0 | 4.95 |
| Feb | 14.9 | 10.5 | 4.4 | 84.8 | 8.8 | 0.0 | 183.7 | 5.03 |
| Mar | 13.3 | 9.5 | 3.8 | 67.0 | 8.6 | 0.0 | 172.4 | 5.09 |
| Apr | 11.3 | 7.9 | 3.4 | 98.2 | 10.7 | 0.0 | 126.2 | 5.12 |
| May | 9.5 | 6.3 | 3.2 | 99.7 | 11.1 | 0.0 | 115.4 | 5.41 |
| Jun | 8.1 | 5.1 | 3.1 | 103.1 | 12.2 | 0.0 | 88.1 | 5.29 |
| Jul | 7.7 | 4.4 | 3.2 | 122.0 | 14.3 | 0.1 | 102.0 | 5.26 |
| Aug | 7.5 | 4.2 | 3.3 | 101.1 | 11.2 | 0.2 | 136.8 | 5.25 |
| Sep | 8.8 | 5.2 | 3.6 | 81.0 | 10.5 | 0.0 | 159.6 | 5.43 |
| Oct | 10.8 | 6.5 | 4.2 | 66.2 | 9.2 | 0.0 | 203.5 | 5.42 |
| Nov | 12.6 | 8.0 | 4.6 | 76.3 | 9.2 | 0.0 | 204.2 | 4.97 |
| Dec | 14.8 | 9.8 | 5.0 | 70.4 | 9.6 | 0.0 | 241.6 | 4.78 |
| **Annual** | **11.2** | **7.3** | **3.9** | **1032.4** | **123.8** | **0.3** | **1970.4** | **5.17** |

## Monthly Climatology — Windward-Coast Test Point (-45.6922°, -125.0343°, 234.7 m)

| Month | Tmax (°C) | Tmin (°C) | DTR (°C) | Precip (mm) | Wet Days (≥1 mm) | Snow (cm) | Sunshine (h) | Wind (m/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jan | 13.1 | 9.3 | 3.8 | 518.1 | 23.2 | 0.0 | 148.3 | 4.26 |
| Feb | 13.0 | 9.4 | 3.6 | 477.4 | 20.9 | 0.0 | 116.5 | 4.30 |
| Mar | 11.7 | 8.3 | 3.3 | 455.0 | 22.1 | 0.0 | 96.7 | 4.35 |
| Apr | 10.4 | 7.1 | 3.3 | 386.6 | 20.5 | 0.0 | 80.1 | 4.31 |
| May | 8.7 | 5.6 | 3.1 | 411.3 | 22.0 | 0.3 | 70.1 | 4.57 |
| Jun | 7.5 | 4.4 | 3.1 | 365.0 | 19.1 | 0.7 | 54.4 | 4.40 |
| Jul | 7.1 | 3.8 | 3.3 | 361.0 | 22.0 | 1.6 | 69.0 | 4.39 |
| Aug | 6.9 | 3.5 | 3.4 | 318.9 | 18.8 | 2.0 | 92.3 | 4.38 |
| Sep | 7.7 | 4.4 | 3.3 | 370.3 | 21.9 | 0.7 | 101.8 | 4.64 |
| Oct | 9.0 | 5.5 | 3.5 | 461.5 | 24.1 | 0.2 | 120.2 | 4.68 |
| Nov | 10.6 | 6.8 | 3.8 | 451.3 | 22.9 | 0.0 | 122.0 | 4.24 |
| Dec | 12.3 | 8.4 | 3.9 | 506.8 | 24.7 | 0.0 | 144.0 | 4.12 |
| **Annual** | **9.8** | **6.4** | **3.5** | **5083.1** | **262.4** | **5.5** | **1215.6** | **4.39** |

## Precipitation Probability Calibration (Brier Score & Reliability)

_Skipped or recent ensemble archive unavailable in this run._
