# Historical validation

[Protocol v2](../validation/historical/protocol.json) runs the current model with
seed 42. Each site uses one fit on 1991–2010, one 60-year climate reference
and separate full projections for 2011–2020 (development) and 2021–2024
(independent validation). Both projections use MPI-ESM1-2-LR historical
forcing followed by SSP245. Solar calibration ends in 2010.

## Run

From the repository root with the editable package and pyarrow installed,
run the first command for routine checks or the second for model comparisons.

```sh
python validation/historical/run.py
python validation/historical/run.py --all
```

Use `--workers 2` on memory-limited machines. The defaults write to
`tests/output/historical/` or `tests/output/historical_all/`. Repeating
a run replaces the two summary files. Use `--output DIR` to retain a run.

The eight sites cover dry heat (Phoenix), humid heat (Miami and Singapore),
cold winters (Montreal), strong seasonality (Beijing), the Southern
Hemisphere (Buenos Aires), the single-regime fallback (Niamey) and the
12-hour gap allowance (Madrid). The other stations use six hours.
Use all 18 cities to assess model changes. In a retrospective comparison
of the previous hourly dewpoint correction at seed 42, the independent
RH W₁ change was +0.022 pp across eight sites and −0.114 pp across 18.
The smaller set can change the sign of a comparison. A single seed
does not quantify simulation uncertainty.

## Inputs

- Local `tests/output/candidate_b/frozen_v1/<city>/` supplies `inputs.json`,
  `screened.parquet` and `solar_test.parquet`. The independent window uses
  the two Parquet files under `tests/output/candidate_b/frozen_v3_tdlag/independent/<city>/`.
- `SAMY_DATA_PUB` defaults to the sibling `data_pub` checkout. It supplies
  CMIP6 forcing and, on first use, ERA5-Land, NSRDB and station manifests
  under `output/mpi_reproduction_full_7066708`.
- On first use, the runner extracts the pinned preparation code at
  `3907bd1` from local git history. It checks solar fit metadata and both
  validation windows against the frozen archive. The reusable input cache
  defaults to `tests/output/historical_cache`. Set `SAMY_VALIDATION_CACHE`
  to a fresh directory when changing source inputs. An existing v1 run
  with the same training data can also supply this cache.

## Outputs

The console shows equal-city averages per window. `scores.csv` has one
row per city and window. `run.json` records settings, regime counts and
source and input hashes. Hourly paths and fitted models stay in memory.
Physical violations or missing metrics stop the run.

All 11 scores compare projected weather against available observations.
Lower is better. W₁ uses empirical distributions at the same valid times.

| Scores | Interpretation |
|---|---|
| W1_T, W1_Td, W1_RH | Hourly temperature and dewpoint (°C), relative humidity (percentage points) |
| W1_TN | Daily minimum temperature for complete days (°C) |
| acf1_err | Absolute error in 1 h autocorrelation of temperature anomalies from month-hour means |
| hot5_hour_Td | Td W₁ for hours at or above each series' own T P95 (°C) |
| Td_P99.6_err | Absolute error in hourly Td P99.6 (°C) |
| near_pct_err | Absolute error in the share of hours with T−Td below 0.5 K (percentage points) |
| hotwet_err | Absolute error in hours above both training T P90 and Td P99, scaled to 8,766 h/year |
| W1_wind, W1_GHI | Wind speed (m/s) and calibrated global horizontal irradiance (W/m²) with solar zenith cosine above 0.05 for irradiance |

Joint moisture scores and Td P99.6 require paired T and Td. The standalone
Td distribution uses all available Td. Thresholds are in [cuts.csv](../validation/historical/calibration/cuts.csv).

The [archived v1 comparison](historical_validation_results_2026-12-25.md)
covers the former five-arm, three-seed experiment. Its B arm corresponds
to the current generator. Refit schema 3 models after the rollback.
The current package reads and writes schema 2.
