"""Exercise the installed generation path with cached Miami source datasets."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from samy_wgen.pipeline.run_pipeline import main


@pytest.mark.slow
def test_miami_cmip6_ssp245_full_pipeline(miami_data, tmp_output, overwrite):
    station = miami_data["isd_dir"]
    solar = miami_data["nsrdb_csv"]
    climate = miami_data["cmip6_dir"]
    if not (station.is_dir() and solar.is_file() and climate.is_dir()):
        pytest.skip("Local Miami ISD, NSRDB and CMIP6 datasets required")

    output = tmp_output / "miami_weather"
    era = os.environ.get("SAMY_TEST_ERA5_LAND")
    era_dir = station.parents[2] / "ERA5_Land" / "Miami"
    if not era and not list(era_dir.glob("*.nc")):
        pytest.skip("Set SAMY_TEST_ERA5_LAND to an offline Miami SSRD file")
    # Calibrate NSRDB on its overlap with the training calendar.
    args = [
        "--city",
        "Miami",
        "--isd-dir",
        str(station),
        "--nsrdb",
        str(solar),
        "--cmip6-dir",
        str(climate.parent),
        "--skip-download",
        "--elevation",
        "1.4",
        "--baseline-start",
        "1991",
        "--baseline-end",
        "2010",
        "--start",
        "2024",
        "--end",
        "2025",
        "--epw-years",
        "2024,2025",
        "--out-dir",
        str(output),
        "--seed",
        "42",
    ]
    if era:
        args.extend(["--era5-land", str(Path(era))])
    main(args + (["--overwrite"] if overwrite else []))
    weather = pd.read_csv(output / "weather.csv", parse_dates=["DATE"], index_col="DATE")
    assert weather.index.equals(pd.date_range("2024-01-01", "2025-12-31 23:00", freq="h"))
    assert np.isfinite(weather.values).all()
    assert (weather.dewpoint <= weather.temp + 1e-8).all()
    assert weather.relative_humidity.between(0, 100.000001).all()
    assert (weather[["wind_speed", "GHI", "DNI", "DHI"]] >= 0).all().all()
    for year in [2024, 2025]:
        epw = output / "EPW" / f"Miami_ssp245_{year}.epw"
        assert len(epw.read_text().splitlines()) == 8768
    assert (output / "DDY/Miami_baseline_1991_2010.ddy").is_file()
    inputs = json.loads((output / "run.json").read_text())["inputs"]
    assert inputs["baseline"] == [1991, 2010]
    assert inputs["seed"] == 42
    archive = output / "weather_model.npz"
    stamp = archive.stat().st_mtime_ns
    generated = (output / "weather.csv").stat().st_mtime_ns
    main(args)
    assert archive.stat().st_mtime_ns == stamp
    assert (output / "weather.csv").stat().st_mtime_ns == generated
