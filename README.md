# samy-wgen

Building energy simulation needs hourly weather at a specific site. Climate projections are usually supplied at coarser spatial and temporal scales, while a typical meteorological year combines selected historical months into one representative year. This leaves a gap for studies of long, continuous future weather sequences.

The scenario-conditioned Actual Meteorological Year (sAMY) workflow learns local weather dynamics from historical observations. The 0.3 development branch fits daily temperature regimes and coupled daily and hourly regressions. It transfers changes in seasonal distributions from CMIP6 to one continuous weather sequence per city. Use [the model guide](docs/multiscale_weather.md) for input units, archive reuse and numerical checks.

**Development status:** This package is under active development. The core functionality has been implemented, but comprehensive testing and validation are still ongoing. APIs and outputs may change before the first stable release.

**Documentation:** [samy-wgen documentation](https://forge-lab-hku.github.io/samy-wgen/) · [Changelog](docs/CHANGELOG.md)

**Citation:** Guo, H. & He, K. (2026). Scenario-conditioned actual meteorological years (sAMY): A stochastic weather generator using multi-decadal observations. *Energy and Buildings*, **364**, 117508. [doi:10.1016/j.enbuild.2026.117508](https://doi.org/10.1016/j.enbuild.2026.117508)

---

## Installation

Use Python 3.10 or newer. We recommend Python 3.11. To create an environment with conda:

```bash
conda create -n samy-wgen python=3.11
conda activate samy-wgen
```

From the root of the development checkout, refresh the package and console scripts.

```bash
python -m pip install -e ".[dev]"
```

This branch replaces the previous generation API. Use `samy-download` to manage data and `samy-run` to generate weather. Previous forecast spreadsheets cannot serve as fitted model archives.

## Credentials and API setup

Configure external data access once after installation.

**NOAA ISD** — no registration required (public HTTPS archive).

**NREL NSRDB** (solar irradiance)

1. Register for a free API key at [developer.nlr.gov/signup](https://developer.nlr.gov/signup/)
2. Save credentials once via the interactive prompt:
   ```bash
   samy-download config
   #   NSRDB API key : your_key_here
   #   NSRDB email   : your@email.com
   ```

**Copernicus CDS** (ERA5-Land, CMIP6, and CORDEX-CMIP5)

1. Register at [cds.climate.copernicus.eu](https://cds.climate.copernicus.eu)
2. Accept the licence for each CDS dataset you plan to download: *ERA5-Land hourly time-series*, *CMIP6 climate projections*, and/or *CORDEX regional climate projections*
3. Create `~/.cdsapirc`:
   ```ini
   # ~/.cdsapirc
   url: https://cds.climate.copernicus.eu/api
   key: <your-CDS-API-key>
   ```

---

## Generate weather

```bash
samy-run --city Miami --start 2025 --end 2050 --seed 42 --epw-years 2030,2050
```

The default baseline is 1991–2010. The raw workflow reads `data/ISD/<City>/`, `data/NSRDB/`, `data/ERA5_Land/<City>/` and `data/CMIP6/<City>/`. It can retrieve missing inputs. Use `--skip-download` for offline processing. Supply `--elevation` in metres if the ISD station history is unavailable. The [input guide](docs/workflow/prepare.rst) covers prepared CSVs and solar time conventions.

```bash
# Prepare observations without fitting or reading climate projections.
samy-run --city Miami --prepare-only

# Reuse the fit with the same random seed and a different scenario.
samy-run --city Miami --model output/Miami/weather_model.npz --ssp ssp585 \
  --start 2025 --end 2050 --seed 42 --epw-years 2030,2050 --out-dir output/Miami/ssp585
```

Each completed run writes `weather.csv`, `run.json`, selected yearly EPW files and design days for available periods. Use separate output directories to retain multiple runs. The fitted archive is independent of the projection, forecast period and weather seed. See [CLI options](docs/cli/run.rst) and [output conventions](docs/workflow/output.rst).

## Historical validation

Run `python validation/historical/run.py` for eight cities or add `--all` for 18.
The [protocol](docs/historical_validation.md) uses one seed and scores full
projections for 2011–2020 and 2021–2024.
