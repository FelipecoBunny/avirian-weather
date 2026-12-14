# Avirian Weather — Plain-Language Science Guide

Global weather models (ECMWF IFS, NOAA GFS, DWD ICON) see the South Pacific around Point Nemo (45°S, 123.4°W) as flat open ocean. **Avirian Weather** takes those real, live atmospheric fields and physically simulates how a real 1,200 km mountainous archipelago would reshape wind, rainfall, temperature, snow, fog, clouds, and UV radiation.

Every module uses pure SI-unit physics, is tested against known analytic cases, and never invents scripted storms or bias-corrects outputs.

---

## 1. Geography & Frozen Terrain (`src/avw/geo.py`, `src/avw/terrain/`)

* **Coordinate frame:** Avirian's source map (`borders_map.png`) is rotated 180° (South at top, West at right). Internally, all rasters use standard meteorological axes ($x$ increasing East, $y$ increasing North) on a local equirectangular 1 km grid (1,200 × 827 cells) anchored at 45.0°S, 123.4°W with longitude scaled by $\cos(45^\circ)$.
* **Procedural geology (`rng.py`, `dem.py`):** Synthesized deterministically from `TERRAIN_SEED = 0x4156495249414E31` using SplitMix64-keyed fractional Brownian motion and ridged multifractals:
  * **Western Coastal Range** along Lila's windward west coast: crest ~48 km inland, heights 900–1,500 m (1,463 m directly upwind of Valia), steeper windward slopes, and passes every ~75 km.
  * **Valia Basin:** a sheltered leeward basin (Valia at 236.3 m, 127 km inland from the west coast) opening toward eastern coastal plains.
  * **Central Highlands:** poleward plateau rising to a 2,292 m volcanic-arc summit.
  * **Outer islands:** area-scaled hills of 100–600 m.
* **Hydrology (`hydrology.py`):** Priority-Flood depression filling (Barnes, Lehman & Mulla 2014) identifies closed basins as lakes and guarantees every land cell drains via D8 flow accumulation to the sea.
* **Derived rasters (`landcover.py`, `derivatives.py`):** Assigns aerodynamic roughness $z_0$, snow-free albedo, thermal inertia, and initial soil wetness across 6 land classes, plus slope, aspect, multi-radius Topographic Position Index (TPI at 3, 15, and 45 km), distance to coast, 16-sector over-land upwind fetch, and horizon-based Sky-View Factor (Dozier & Frew 1990).

---

## 2. Atmospheric Drivers (`src/avw/drivers/`)

* **Multi-model deterministic blend:** Fetches `ecmwf_ifs025`, `gfs_seamless`, and `icon_seamless` over a 5×5 synoptic grid (`land_bbox + 3°`), every city, and a dynamic **400 km upwind probe** positioned each hour upstream along the 850 hPa wind vector (snapped to 16 compass sectors). Scalar fields use the elementwise median; winds are blended in $(u, v)$ vector space to prevent 359°/1° wrap-around errors, while inter-model standard deviation is preserved as extra uncertainty.
* **Ensembles & history:** Fetches all available ensemble members from ECMWF ENS (51), GFS ENS (31), and ICON-EPS (40) = 122 members, marine Sea-Surface Temperature (SST), and a 21-day archived forecast history for stateless soil/snow spin-up.
* **Swappable design:** Physics consumes only `DriverBundle` (`xarray.Dataset`s in SI units on a common hourly UTC axis), so another provider can be plugged in without modifying any physics code.

---

## 3. Mesoscale Physics Modules (`src/avw/physics/` & `src/avw/airquality/`)

### Module A — Upstream Synoptic State (`upstream.py`)
Summarizes the undisturbed marine air mass at the 400 km upwind probe before it reaches Avirian:
* **Steering wind ($U, V$):** Pressure-weighted mean wind across 1000–700 hPa.
* **Moist static stability ($N_m$):** Uses dry Brunt–Väisälä frequency $N_d$ when air is unsaturated, transitioning smoothly to the Durran & Klemp (1982) saturated form when humid (condensation releases latent heat, making air vertically softer).
* **Moisture scale height ($H_w$):** Exponential vertical decay scale fitted to water-vapor density $\rho_v(z)$.
* **Froude number ($Fr = U / (N_m h_{\text{ref}})$):** Measures whether incoming flow has enough kinetic energy to ride over the Western Coastal Range ($Fr \ge 1$) or gets partially blocked and deflected around it ($Fr < 1$).

### Module B — Orographic Precipitation (`orographic.py`)
Solves the **Smith & Barstad (2004)** linear mountain-wave precipitation equation in 2-D Fourier space on the 1 km DEM every hour:

$$\hat{P}(k, l) = \frac{C_w \, i \sigma \, \hat{h}_{\text{eff}}(k, l)}{(1 - i m H_w)(1 + i \sigma \tau_c)(1 + i \sigma \tau_f)}$$

* **Why it matters:** Rising air on the windward west coast cools and condenses; cloud droplets take $\tau_c \approx 1000\text{ s}$ to convert into precipitation and $\tau_f \approx 1000\text{ s}$ to fall out, drifting slightly downwind. Descending air on the leeward side warms and evaporates cloud water, producing Valia's rain shadow (~4.9× drier than the windward slope in 20-year ERA5 tests).
* **Blocking & conservation:** When $Fr < 1$, dividing-streamline attenuation smoothly reduces effective barrier height; excess rain integrated over land is strictly bounded by the incoming water-vapor flux.
* **Ensemble speed-up:** A cached transfer table $T(\text{city}; 16\text{ sectors} \times 6\text{ speeds} \times 5\ N_m\text{ bins})$ is built using exact separable 1-D DFT contractions on the full 1 km grid so all 122 ensemble members evaluate in milliseconds.

### Module C — 10 m Wind & Gusts (`wind.py`)
Transforms open-ocean 10 m wind into local land wind through six physical steps:
1. **Roughness change:** Internal boundary-layer logarithmic scaling from $z_{0,\text{sea}} = 0.0002\text{ m}$ to local land-cover $z_0$, relaxing over upwind fetch.
2. **Topography:** Jackson–Hunt-style speed-up over ridges (`TPI > 0`) and sheltering in basins (`TPI < 0`) and lee slopes.
3. **Valley channelling:** Smooth steering along local terrain contours, strengthened in valleys and under low-$Fr$ blocking.
4. **Stability & diurnal mixing:** Daytime sunshine mixes stronger winds aloft down to 10 m; calm clear nights decouple surface air.
5. **Southern Hemisphere friction turning:** At 45°S, surface friction weakens the leftward Coriolis force, deflecting wind clockwise toward low pressure (`+10°` to `+19°` in wind-FROM azimuth).
6. **Gusts:** Derived from boundary-layer turbulence intensity (roughness, stability, mean speed), synoptic gust ratios, and convective CAPE downdrafts, guaranteeing $\text{gust} \ge \text{mean wind}$.

### Module D — Temperature & Surface Energy Balance (`temperature.py`)
Open ocean barely cools at night or heats in the afternoon; inland valleys do both. Module D derives local 2 m temperature purely from physics:
1. **Profile elevation adjustment:** Interpolates the upwind probe's actual vertical temperature sounding (`pl_geopotential_m`, `pl_temp`) to local elevation—preserving real inversions rather than assuming a fixed lapse rate.
2. **Coupled 2×2 SEB:** Solves an implicit-Euler energy balance coupling ground skin temperature and a boundary-layer air column (deep convective mixed layer by day, shallow nocturnal layer by night), driven by absorbed shortwave radiation (with snow-albedo feedback), Brutsaert (1975) sky longwave emissivity with cloud layers and sky-view factor, sensible & latent heat fluxes, and land-cover thermal inertia.
3. **Fetch relaxation:** Blends marine air toward land equilibrium over the upwind land fetch:
   $$T = T_{\text{up}} + (T_{\text{eq}} - T_{\text{up}})\bigl(1 - e^{-\text{fetch} / (U \tau)}\bigr)$$
4. **Cold-air pooling:** Adds TPI-based nocturnal drainage cooling in concave basins under clear, calm skies.

### Module E — Foehn & Lee Warming (`foehn.py`)
Traces the highest upwind mountain barrier along 16 compass rays from the 1 km DEM. When moist marine air climbs over Lila's 1,463 m Western Coastal Range, it cools dry-adiabatically to its Lifting Condensation Level (LCL), then moist-adiabatically to the crest; Module B's orographic rainout removes condensed moisture, so the parcel descends dry-adiabatically (9.8 K/km) into Valia Basin and mixes with lee air via `foehn_mixing_efficiency`, arriving noticeably warmer and drier.

### Module F — Humidity, Clouds & Radiation Fog (`humidity.py`)
Conserves water-vapor mixing ratio along the parcel trajectory (subtracting foehn/precipitation rainout and adding wet-ground evaporation), recalculates RH and dew point ($\le T$) from the final local temperature, and adjusts driver cloud layers (adding upslope windward low cloud and clearing leeward low cloud during foehn). Radiation fog grows sequentially during clear, calm, high-RH nights (enhanced in concave basins) and burns off progressively after sunrise as sunlight and wind mixing return.

### Module G — Precipitation Phase, Snowfall & Visibility (`precip_vis.py`)
* **Phase & snowfall:** Computes exact Newton-iterated wet-bulb temperature (seeded with Stull 2011) and scans the upper-air profile for warm noses above sub-freezing surface air (detecting `freezingRain` and `sleet`). Otherwise, a smooth transition across wet-bulb 0.0–1.5 °C splits precipitation into `rainMm + snowWeMm = precipMm`, converting SWE to cm via a temperature- and wind-dependent snow-to-liquid ratio.
* **Visibility:** Uses Koschmieder's law combining clean Rayleigh + hygroscopic marine sea-salt aerosol, Kunkel (1984) fog liquid-water extinction, raindrop extinction, and Rasmussen et al. (1999) snow extinction, capped at 50 km.

### Module H — Stateless Two-Layer Soil & Snowpack (`soil_snow.py`)
Nothing is persisted between hourly CI runs. Every run re-simulates a **21-day spin-up** from archived driver history, integrating a coupled 2×2 implicit-Euler two-layer soil temperature model (10 cm topsoil + 60 cm subsoil), a leaky-bucket soil-moisture store, and a snowpack (SWE, depth, aging albedo, density compaction) melted by net radiation, sensible heat, rain-on-snow heat, and upward ground heat flux from warm topsoil. When snowpack exceeds 0.5 cm, a second pass couples snow albedo and thermal insulation back into Module D.

### Module I — Station Pressure & Apparent Temperature (`pressure_apparent.py`)
Converts MSLP to station pressure via the WMO hypsometric equation (using column mean virtual temperature) and computes exact 3-hour MSLP tendency. Apparent temperature uses the Canadian/JAG-TI wind chill formula when $T \le 10^\circ\text{C}$ (with Environment Canada's linear light-wind ramp below 4.8 km/h) and Steadman/Australian BoM apparent temperature when warm, joined by a smooth $C^1$ cubic Hermite blend across 10–16 °C.

### Module J — Solar Position, GHI & UV Index (`radiation_uv.py`)
Uses NOAA/Meeus orbital geometry, Kasten & Young (1989) air mass, Ineichen & Perez (2002) clear-sky irradiance (maritime Linke turbidity 2.35), Kasten & Czeplak (1980) cloud modification, and Madronich (2007) erythemal UV driven by a 45°S seasonal ozone climatology (~293–357 DU), cloud transmission, +6% per km altitude gain, and snow-albedo multiple scattering.

### Module K — Pristine Marine Air Quality (`airquality/model.py`)
Models clean South Pacific background air (`PM2.5` 1–6, `PM10` 3–25 growing with wind-lofted sea salt, `O3` 20–45 with a 45°S winter/spring peak, `NO2` < 3, `SO2` < 1 µg/m³), wet washout during rain, and deterministic SplitMix64 variability keyed on `(cityId, hour, pollutant)`. Classifies hourly **European AQI (1–6)** and `dominant` pollutant using the revised EEA hourly breakpoints (ETC HE Report 2024/17, 2025).

### Module L — Member-Wise Uncertainty (`uncertainty.py`)
Runs Modules B (via cached transfer table) and C–I vectorized across all 122 ensemble members at each city, producing hourly `tempP10C`/`tempP90C`, `precipP90Mm`, `gustP90Ms`, hourly `precipProbPct` ($\ge 0.1\text{ mm/h}$), daily `tMax`/`tMin` P10/P90, daily `precipProbPct` ($\ge 0.2\text{ mm/day}$), and full member cubes for Section 7 alert likelihoods.

### Module M — Deterministic Condition Code Priority Table (`condition.py`)
Each hour receives the **first** matching code from top to bottom:

| Priority | ConditionCode | Trigger Rule |
| :---: | :--- | :--- |
| 1 | `thunderstorms` | CAPE $\ge 300$ J/kg & precip $\ge 0.2$ mm/h, or CAPE $\ge 800$ J/kg & cloud $\ge 60\%$ |
| 2 | `freezingRain` | `precipType == 'freezingRain'` & precip $\ge 0.05$ mm/h |
| 3 | `sleet` | `precipType in ('sleet', 'mixed')` & precip $\ge 0.05$ mm/h |
| 4 | `heavySnow` / `snowShowers` / `snow` / `lightSnow` / `flurries` | `precipType == 'snow'` & (precip $\ge 0.05$ mm/h or snowfall $\ge 0.05$ cm/h), split at 3.0 / 0.8 / 0.2 cm/h (or showery signal) |
| 5 | `heavyRain` / `showers` / `rain` / `lightRain` / `drizzle` | `precipType == 'rain'` & precip $\ge 0.05$ mm/h, split at 7.5 / 2.0 / 0.4 mm/h (or showery signal) |
| 6 | `fog` | Visibility $< 1,000$ m |
| 7 | `windy` | 10 m mean wind $\ge 13.9$ m/s (50 km/h) or gust $\ge 20.8$ m/s (75 km/h) |
| 8 | `clear` / `mostlyClear` / `partlyCloudy` / `mostlyCloudy` / `cloudy` | Cloud cover $< 12\%$ / $< 35\%$ / $< 62\%$ / $< 85\%$ / $\ge 85\%$ |

---

## 4. Phase 5 Climatology Notes (Honest Physical Limits at 45.7°S)

Running the exact Phase 3 physics across 20 years of ERA5 reanalysis (2005–2024) produced a strong, realistic maritime rain-shadow climate for Valia (**1,032 mm/yr** vs **5,083 mm/yr** on the windward west coast — a **4.92×** rain shadow, **124 wet days/yr**, **1,970 h/yr** bright sunshine, and **5.17 m/s** mean wind vs **9.58 m/s** over the open ocean).

Because Point Nemo sits in the middle of the unfrozen Southern Ocean with zero warm continental upwind landmass, ERA5 marine summer air averages ~12 °C and winter air ~6–8 °C. Consequently, the original continental-style temperature targets (summer mean max 19–22 °C, $\ge 26^\circ\text{C}$ foehn days, winter mean min $-2$ to $+1^\circ\text{C}$, and 10–13 °C summer diurnal ranges) are physically unreachable at 45.7°S, 123.6°W without relocating the archipelago equatorward or bias-correcting outputs—which this pipeline strictly forbids.

---

## 5. Key References

* Barnes, R., Lehman, C., & Mulla, D. (2014). *Priority-Flood: An optimal depression-filling and watershed-labeling algorithm for digital elevation models.* Computers & Geosciences, 62, 117–127.
* Bolton, D. (1980). *The computation of equivalent potential temperature.* Monthly Weather Review, 108(7), 1046–1053.
* Brutsaert, W. (1975). *On a derivable formula for long-wave radiation from clear skies.* Water Resources Research, 11(5), 742–744.
* Dozier, J., & Frew, J. (1990). *Rapid calculation of terrain parameters for radiation modeling from digital elevation data.* IEEE Trans. Geosci. Remote Sens., 28(5), 963–969.
* Durran, D. R., & Klemp, J. B. (1982). *On the effects of moisture on the Brunt–Väisälä frequency.* J. Atmos. Sci., 39(10), 2152–2158.
* EEA / ETC HE Report 2024/17 (2025). *Revision of the European Air Quality Index (EAQI).*
* Ineichen, P., & Perez, R. (2002). *A new airmass independent formulation for the Linke turbidity coefficient.* Solar Energy, 73(3), 151–157.
* Kasten, F., & Czeplak, G. (1980). *Solar and terrestrial radiation dependent on the amount and type of cloud.* Solar Energy, 24(2), 177–189.
* Kasten, F., & Young, A. T. (1989). *Revised optical air mass tables and approximation formula.* Applied Optics, 28(22), 4735–4738.
* Kunkel, B. A. (1984). *Parameterization of droplet terminal velocity and extinction coefficient in fog models.* J. Climate Appl. Meteor., 23, 34–41.
* Madronich, S. (2007). *Analytic formula for the clear-sky UV index.* Photochemistry and Photobiology, 83(6), 1537–1538.
* Meeus, J. (1998). *Astronomical Algorithms* (2nd ed.). Willmann-Bell.
* Rasmussen, R. M., et al. (1999). *The estimation of snowfall rate using visibility.* J. Appl. Meteor., 38(10), 1542–1563.
* Smith, R. B., & Barstad, I. (2004). *A linear theory of orographic precipitation.* J. Atmos. Sci., 61(12), 1377–1391.
* Steadman, R. G. (1994). *Norms of apparent temperature in Australia.* Aust. Meteor. Mag., 43, 1–16.
* Stull, R. (2011). *Wet-bulb temperature from relative humidity and air temperature.* J. Appl. Meteor. Climatol., 50(11), 2267–2269.