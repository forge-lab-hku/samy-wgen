# Multiscale weather generation

The generator fits daily temperature regimes, then generates daily and hourly weather using separate conditional regressions. The climate reference lets the same stationary sequence carry different CMIP6 signals. Regional performance and long-term transfer still require validation, especially for joint hot and humid extremes.

## Prepare the input

Supply a CSV with whole consecutive calendar years in fixed local standard time. A 20-year training period is recommended. Include one row per hour, including February 29. Use a consistent minute within the hour. Keep missing values as empty cells and retain the timestamp. Select the training period before filling gaps or calibrating solar data.

| Column | Meaning | Unit |
|---|---|---|
| `DATE` | Timezone-naive local standard time | YYYY-MM-DD HH:MM:SS |
| `temp`, `dewpoint` | Air and dewpoint temperature | °C |
| `pressure` | Sea-level pressure | hPa |
| `wind_speed` | Wind speed | m/s |
| `GHI`, `DNI`, `DHI` | Global horizontal, direct normal, diffuse horizontal irradiance | W/m² |

The model screens solar consistency, handles small dewpoint exceedances and interpolates bounded meteorological gaps up to six hours. For sites with sparse pressure records, prepare a quality-controlled sea-level pressure series upstream. Sparse or degenerate inputs may fail the fit.

## Fit and reuse a site model

```sh
samy-run --city Miami --observations data/Miami_1991_2010.csv \
  --latitude 25.7617 --longitude -80.1918 --elevation 1.4 \
  --stream-id 1 --start 2025 --end 2030 --seed 42 --out-dir output/Miami

samy-run --city Miami --model output/Miami/weather_model.npz \
  --start 2025 --end 2030 --seed 42 --ssp ssp585 --out-dir output/Miami/ssp585
```

The site stream defaults to the stable catalog city ID. The archive stores numeric parameters, fit diagnostics, the observation file fingerprint, site metadata and climate reference. Calibration computes seasonal quantiles on a separate 60-year stationary simulation using the [packaged settings](../src/samy_wgen/config/config.yaml).

For paired scenarios, keep the model, seed, start year and end year identical. Each invocation initializes the random streams and simulates a warm-up year. Generate the entire period together before slicing it into years.

CMIP6 files follow the existing city-directory convention. Provide historical and scenario daily files with `tas`, `tasmin`, `tasmax` in K, `psl` in Pa and `huss` in kg/kg. Monthly files supply `rsds` in W/m². Supply `sfcWind` in m/s at daily or monthly resolution. The climate series must cover the training period and all 20-year target windows. For year Y the window runs from Y−10 to Y+9, capped at 2081–2100. Daily temperature trends are aligned to Y.

Each run writes `weather.csv` and `run.json`. Hourly output adds `relative_humidity` in percent and `specific_humidity` in kg/kg. CSV pressure remains sea-level hPa. The EPW and DDY exporters convert to station pressure. EPW omits February 29. For a fixed fractional time offset, an observation at the matching minute represents the local hour containing that observation. Future DDY files use the available portions of the configured design periods.

## Python use

```python
import pandas as pd

from samy_wgen import ClimateForcing, Site, fit_weather, load_model, save_model

observations = pd.read_csv("data/Miami_1991_2010.csv", parse_dates=["DATE"], index_col="DATE")
site = Site(25.7617, -80.1918, elevation_m=1.4, stream_id=1, city="Miami")
model = fit_weather(observations, site)
save_model("output/Miami_python.npz", model, include_reference=True)

model, reference = load_model("output/Miami_python.npz")
weather = model.generate(2025, 2030, seed=42)
```

For scenario weather, prepare `forcing = ClimateForcing.from_cmip6(daily, monthly)` using time-indexed climate frames in native units. Then call `reference.project(weather, forcing)`. The stationary weather and reference must come from the same model.

## Verification scope

A local comparison on 24 December 2026 used the archived research implementation at commit `3907bd1` as the numerical reference. The comparison covered 18 sites, the 1991–2010 training calendar, and the 2021–2024 generation calendar. The three seeds were 42, 123 and 2026.

| Check | Inputs held fixed | Result |
|---|---|---|
| Refit daily and hourly regressions | Training anomalies, profiles, regime estimates and posterior weights | Identical coefficients and Cholesky factors in all 18 cities |
| Regenerate stationary paths | Same inputs plus archived solar calibration | All 54 paths matched element by element |
| Reconstruct climate-conditioned paths | Archived stationary paths and reference quantiles, MPI-ESM1-2-LR and CNRM-ESM2-1 under SSP2-4.5 | Maximum absolute difference below 3.1 × 10⁻¹¹ over 108 paths in native output units |

For Miami, a separate input check compared the parsed station fields and recalibrated ERA5-Land radiation with the reference observations. With matched coordinates, solar source and NSRDB time basis, all seven fields had identical missing-value masks over 175,320 hours. The largest absolute difference in any native unit was below 2.3 × 10⁻¹³.

A separate Miami fit started from hourly station observations and aligned training solar data. The portable regime likelihood uses statsmodels. Small optimizer differences can affect draws, including the sampled regime sequence. For seed 42 the maximum absolute temperature and dewpoint differences in the stationary replay were 0.00133 °C and 0.00247 °C respectively, rounded upward. This test covers one site. Repeating the same simulation with the new fit reproduced its output exactly.

The command-line checks covered Miami in 2024–2025 under SSP2-4.5 and 2099–2100 under SSP5-8.5. These checks establish file generation and radiation closure for those windows. Broader retraining and long-term scenario validation remain open.

Run `pytest -m "not slow"` for the fast checks and `pytest -m slow tests/test_multiscale_weather.py` for the synthetic fit and reload test. The offline Miami test uses the local ISD, NSRDB and CMIP6 datasets and an ERA5-Land radiation file covering the training period. Set `SAMY_TEST_ERA5_LAND` to its path if stored outside `data/ERA5_Land/Miami/`, then run `pytest tests/test_miami_pipeline_poc.py`.
