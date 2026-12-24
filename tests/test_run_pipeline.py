from __future__ import annotations

import gzip
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest


def _write_cmip6_inputs(
    city_dir: Path,
    *,
    model: str = "mpi_esm1_2_lr",
    ssp: str = "ssp245",
    historical_daily_years=range(1991, 2015),
    scenario_daily_years=range(2015, 2101),
    historical_monthly_years=range(1991, 2015),
    scenario_monthly_years=range(2015, 2101),
) -> None:
    """Write a small but coverage-complete CMIP6 fixture for pipeline checks."""
    city_dir.mkdir(parents=True, exist_ok=True)

    def daily(years):
        times = pd.DatetimeIndex([]).append(
            [pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D") for year in years]
        )
        return pd.DataFrame(
            {
                "time": times,
                "tas": 300.0,
                "tasmin": 295.0,
                "tasmax": 305.0,
                "psl": 101000.0,
                "huss": 0.01,
                "sfcWind": 2.0,
            }
        )

    def monthly(years):
        times = pd.to_datetime(
            [f"{year}-{month:02d}-16" for year in years for month in range(1, 13)]
        )
        return pd.DataFrame({"time": times, "rsds": 200.0})

    daily(historical_daily_years).to_csv(city_dir / f"{model}_historical.csv", index=False)
    daily(scenario_daily_years).to_csv(city_dir / f"{model}_{ssp}.csv", index=False)
    monthly(historical_monthly_years).to_csv(
        city_dir / f"{model}_historical_monthly.csv", index=False
    )
    monthly(scenario_monthly_years).to_csv(city_dir / f"{model}_{ssp}_monthly.csv", index=False)


def _write_nsrdb_fixture(path: Path) -> None:
    times = pd.date_range("2001-01-01", periods=8760, freq="h")
    pd.DataFrame(
        {
            "Year": times.year,
            "Month": times.month,
            "Day": times.day,
            "Hour": times.hour,
            "GHI": 1.0,
            "DNI": 1.0,
            "DHI": 1.0,
        }
    ).to_csv(path, index=False)


class TestDownloadDefaults:
    def test_preflight_selects_the_requested_gcm(self, tmp_path):
        from samy_wgen.pipeline import run_pipeline

        _write_cmip6_inputs(tmp_path / "Miami", model="cnrm_esm2_1")
        for selection in (["--cmip6-models", "cnrm_esm2_1"], ["--gcm", "CNRM-ESM2-1"]):
            args = run_pipeline._build_parser().parse_args(["--city", "Miami", *selection])
            assert run_pipeline._pipeline_cmip6_models(args) == ["cnrm_esm2_1"]
            assert run_pipeline._cmip6_coverage_issues("Miami", tmp_path, args) == []

    def test_daily_preflight_reports_a_missing_date(self, tmp_path):
        from samy_wgen.pipeline.run_pipeline import _cmip6_coverage_issues, _build_parser

        _write_cmip6_inputs(tmp_path / "Miami")
        path = tmp_path / "Miami/mpi_esm1_2_lr_ssp245.csv"
        frame = pd.read_csv(path)
        frame.loc[frame.time != "2030-01-31"].to_csv(path, index=False)
        args = _build_parser().parse_args(["--city", "Miami"])
        issues = _cmip6_coverage_issues("Miami", tmp_path, args)
        assert len(issues) == 1 and "2030-01-31" in issues[0]

    def test_source_selection_rejects_empty_station_and_thin_solar_csv(self, tmp_path):
        from samy_wgen.pipeline.observation_inputs import _find_isd_dir, _find_nsrdb_csv

        (tmp_path / "ISD" / "Miami" / "722020-12839").mkdir(parents=True)
        nsrdb = tmp_path / "NSRDB"
        nsrdb.mkdir()
        (nsrdb / "nsrdb_miami_recent.csv").write_text(
            "Year,Month,Day,Hour,GHI,DNI,DHI\n2020,1,1,0,0,0,0\n"
        )
        with pytest.raises(SystemExit, match="No usable ISD archives"):
            _find_isd_dir("Miami", tmp_path)
        with pytest.raises(SystemExit, match="usable hourly solar coverage"):
            _find_nsrdb_csv("Miami", tmp_path)

    def test_cmip6_baseline_can_cross_historical_scenario_boundary(self, tmp_path):
        from samy_wgen.pipeline.input_checks import cmip6_coverage_issues

        _write_cmip6_inputs(tmp_path / "Miami")
        assert (
            cmip6_coverage_issues(
                "Miami",
                tmp_path,
                "ssp245",
                ["mpi_esm1_2_lr"],
                forecast_years=[2030],
                baseline_years=range(2011, 2021),
            )
            == []
        )

    def test_cmip6_download_experiments_follow_ssp(self):
        from samy_wgen.pipeline.run_pipeline import _cmip6_download_experiments

        assert _cmip6_download_experiments("ssp245") == ["historical", "ssp2_4_5"]
        assert _cmip6_download_experiments("ssp585") == ["historical", "ssp5_8_5"]

    def test_cmip6_download_experiments_reject_unknown_ssp(self):
        from samy_wgen.pipeline.run_pipeline import _cmip6_download_experiments

        with pytest.raises(SystemExit, match="unsupported SSP"):
            _cmip6_download_experiments("ssp999")

    def test_find_nsrdb_csv_matches_underscored_city_slug(self, tmp_path):
        from samy_wgen.pipeline.observation_inputs import _find_nsrdb_csv

        nsrdb_dir = tmp_path / "NSRDB"
        nsrdb_dir.mkdir(parents=True, exist_ok=True)
        target = nsrdb_dir / "nsrdb_los_angeles_1998-2024.csv"
        _write_nsrdb_fixture(target)

        found = _find_nsrdb_csv("Los_Angeles", tmp_path)

        assert found == target

    def test_has_required_cmip6_data_accepts_underscored_city_dir(self, tmp_path):
        from samy_wgen.pipeline.run_pipeline import _has_required_cmip6_data

        city_dir = tmp_path / "CMIP6" / "Los_Angeles"
        _write_cmip6_inputs(city_dir)

        assert _has_required_cmip6_data(
            "Los_Angeles", tmp_path / "CMIP6", "ssp245", ["mpi_esm1_2_lr"]
        )

    def test_has_required_cmip6_data_rejects_incomplete_monthly_coverage(self, tmp_path):
        from samy_wgen.pipeline.run_pipeline import _has_required_cmip6_data

        city_dir = tmp_path / "CMIP6" / "Miami"
        _write_cmip6_inputs(
            city_dir,
            historical_daily_years=range(2005, 2015),
            scenario_daily_years=[2050],
            historical_monthly_years=range(2005, 2015),
            scenario_monthly_years=[2050],
        )

        assert not _has_required_cmip6_data(
            "Miami",
            tmp_path / "CMIP6",
            "ssp245",
            ["mpi_esm1_2_lr"],
            forecast_years=range(2025, 2101),
            baseline_years=range(1991, 2011),
        )

    def test_has_required_cmip6_data_rejects_january_only_months(self, tmp_path):
        from samy_wgen.pipeline.run_pipeline import _has_required_cmip6_data

        city_dir = tmp_path / "CMIP6" / "Miami"
        _write_cmip6_inputs(city_dir)
        january_only = pd.DataFrame(
            {
                "time": pd.to_datetime([f"{year}-01-16" for year in range(2015, 2101)]),
                "rsds": 200.0,
            }
        )
        january_only.to_csv(city_dir / "mpi_esm1_2_lr_ssp245_monthly.csv", index=False)

        assert not _has_required_cmip6_data(
            "Miami", tmp_path / "CMIP6", "ssp245", ["mpi_esm1_2_lr"]
        )

    def test_has_required_cmip6_data_rejects_january_only_daily(self, tmp_path):
        from samy_wgen.pipeline.run_pipeline import _has_required_cmip6_data

        city_dir = tmp_path / "CMIP6" / "Miami"
        _write_cmip6_inputs(city_dir)
        january_only = pd.DataFrame(
            {
                "time": pd.to_datetime([f"{year}-01-16" for year in range(1991, 2015)]),
                "tas": 300.0,
                "psl": 101000.0,
            }
        )
        january_only.to_csv(city_dir / "mpi_esm1_2_lr_historical.csv", index=False)

        assert not _has_required_cmip6_data(
            "Miami", tmp_path / "CMIP6", "ssp245", ["mpi_esm1_2_lr"]
        )


class TestEnsurePipelineInputs:
    def test_downloads_missing_inputs_with_defaults(self, tmp_path):
        from samy_wgen.pipeline.observation_inputs import _ensure_pipeline_inputs

        data_dir = tmp_path / "data"
        captured: dict[str, object] = {}

        def fake_download_isd(
            station_id: str, city: str, years: list[int], output_dir: str
        ) -> None:
            captured["isd"] = {
                "station_id": station_id,
                "years": (years[0], years[-1]),
                "output_dir": output_dir,
            }
            station_dir = Path(output_dir) / city / f"{station_id}_AUTO"
            station_dir.mkdir(parents=True, exist_ok=True)
            (station_dir / f"{station_id}-2000.gz").write_bytes(gzip.compress(b"ok"))

        def fake_download_nsrdb(
            city: str, lat: float, lon: float, years: list[int], output_dir: str
        ) -> dict:
            captured["nsrdb"] = {
                "lat": lat,
                "lon": lon,
                "years": (years[0], years[-1]),
                "output_dir": output_dir,
            }
            nsrdb_dir = Path(output_dir)
            nsrdb_dir.mkdir(parents=True, exist_ok=True)
            path = nsrdb_dir / "nsrdb_miami_1998-2024.csv"
            _write_nsrdb_fixture(path)
            return {"success": [{"path": str(path)}]}

        city_dir = data_dir / "CMIP6" / "Miami"
        _write_cmip6_inputs(city_dir)

        args = Namespace(
            city=["Miami"],
            isd_dir=None,
            nsrdb=None,
            cmip6_dir=None,
            skip_download=False,
            download_data=["isd", "nsrdb", "cmip6"],
            download_years=None,
            isd_station=None,
            isd_radius=50.0,
            ssp="ssp245",
            cmip6_models=["mpi_esm1_2_lr"],
            cmip6_experiments=None,
            cmip6_years=None,
        )

        with (
            patch(
                "samy_wgen.pipeline.download_data.select_best_isd_station",
                return_value="722020-12839",
            ) as station_mock,
            patch(
                "samy_wgen.pipeline.download_data._city_meta",
                return_value={
                    "lat": 25.7617,
                    "lon": -80.1918,
                    "country_iso2": "US",
                    "cordex_domain": "NAM-22",
                },
            ),
            patch("samy_wgen.pipeline.download_data.download_isd", side_effect=fake_download_isd),
            patch(
                "samy_wgen.pipeline.download_data.download_nsrdb", side_effect=fake_download_nsrdb
            ),
        ):
            isd_dir, nsrdb_csv = _ensure_pipeline_inputs(args, data_dir, "Miami")

        station_mock.assert_called_once_with(
            city="Miami",
            radius_km=50.0,
            cache_dir=str(data_dir / "ISD"),
        )
        assert isd_dir.name == "722020-12839_AUTO"
        assert nsrdb_csv.name == "nsrdb_miami_1998-2024.csv"
        assert captured["isd"]["years"] == (1970, 2024)
        assert captured["nsrdb"]["years"] == (1998, 2024)

    def test_ensure_pipeline_inputs_uses_city_specific_isd_station_mapping(self, tmp_path):
        from samy_wgen.pipeline.observation_inputs import _ensure_pipeline_inputs

        data_dir = tmp_path / "data"
        captured: dict[str, object] = {}

        def fake_download_isd(
            station_id: str, city: str, years: list[int], output_dir: str
        ) -> None:
            captured["station_id"] = station_id
            station_dir = Path(output_dir) / city / f"{station_id}_AUTO"
            station_dir.mkdir(parents=True, exist_ok=True)
            (station_dir / f"{station_id}-2000.gz").write_bytes(gzip.compress(b"ok"))

        def fake_download_nsrdb(
            city: str, lat: float, lon: float, years: list[int], output_dir: str
        ) -> dict:
            nsrdb_dir = Path(output_dir)
            nsrdb_dir.mkdir(parents=True, exist_ok=True)
            path = nsrdb_dir / "nsrdb_miami_1998-2024.csv"
            _write_nsrdb_fixture(path)
            return {"success": [{"path": str(path)}]}

        city_dir = data_dir / "CMIP6" / "Miami"
        _write_cmip6_inputs(city_dir)

        args = Namespace(
            city=["Miami", "Los_Angeles"],
            isd_dir=None,
            nsrdb=None,
            cmip6_dir=None,
            skip_download=False,
            download_data=["isd", "nsrdb", "cmip6"],
            download_years=None,
            isd_station=["Miami=722020-12839", "Los_Angeles=722950-23174"],
            isd_radius=50.0,
            ssp="ssp245",
            cmip6_models=["mpi_esm1_2_lr"],
            cmip6_experiments=None,
            cmip6_years=None,
        )

        with (
            patch("samy_wgen.pipeline.download_data.select_best_isd_station") as station_mock,
            patch(
                "samy_wgen.pipeline.download_data._city_meta",
                return_value={
                    "lat": 25.7617,
                    "lon": -80.1918,
                    "country_iso2": "US",
                    "cordex_domain": "NAM-22",
                },
            ),
            patch("samy_wgen.pipeline.download_data.download_isd", side_effect=fake_download_isd),
            patch(
                "samy_wgen.pipeline.download_data.download_nsrdb", side_effect=fake_download_nsrdb
            ),
        ):
            _ensure_pipeline_inputs(args, data_dir, "Miami")

        station_mock.assert_not_called()
        assert captured["station_id"] == "722020-12839"

    def test_batch_cmip6_downloads_missing_cities_once(self, tmp_path):
        from samy_wgen.pipeline.run_pipeline import _ensure_batch_cmip6_inputs

        data_dir = tmp_path / "data"
        existing = data_dir / "CMIP6" / "Miami"
        _write_cmip6_inputs(existing)

        captured: dict[str, object] = {}

        def fake_download_cmip6_for_cities(
            cities, models, experiments, year_range, output_dir, variables=None
        ):
            captured["cities"] = cities
            captured["models"] = models
            captured["experiments"] = experiments
            captured["year_range"] = year_range
            captured["output_dir"] = output_dir
            for city in cities:
                _write_cmip6_inputs(Path(output_dir) / city)

        args = Namespace(
            city=["Miami", "Los_Angeles"],
            cmip6_dir=None,
            skip_download=False,
            download_data=["cmip6"],
            ssp="ssp245",
            cmip6_models=["mpi_esm1_2_lr"],
            cmip6_experiments=None,
            cmip6_years=None,
        )

        with patch(
            "samy_wgen.pipeline.download_data.download_cmip6_for_cities",
            side_effect=fake_download_cmip6_for_cities,
        ):
            cmip6_dir = _ensure_batch_cmip6_inputs(args, data_dir, ["Miami", "Los_Angeles"])

        assert cmip6_dir == data_dir / "CMIP6"
        assert captured["cities"] == ["Los_Angeles"]
        assert captured["models"] == ["mpi_esm1_2_lr"]
        assert captured["experiments"] == ["historical", "ssp2_4_5"]
        assert captured["year_range"] == (1991, 2100)

    def test_batch_cmip6_reports_missing_coverage_when_download_disabled(self, tmp_path):
        from samy_wgen.pipeline.run_pipeline import _ensure_batch_cmip6_inputs

        data_dir = tmp_path / "data"
        _write_cmip6_inputs(
            data_dir / "CMIP6" / "Miami",
            historical_daily_years=range(2005, 2015),
            scenario_daily_years=[2050],
            historical_monthly_years=range(2005, 2015),
            scenario_monthly_years=[2050],
        )
        args = Namespace(
            city=["Miami"],
            cmip6_dir=None,
            skip_download=True,
            download_data=["cmip6"],
            ssp="ssp245",
            cmip6_models=["mpi_esm1_2_lr"],
            cmip6_experiments=None,
            cmip6_years=None,
        )

        with pytest.raises(SystemExit) as excinfo:
            _ensure_batch_cmip6_inputs(args, data_dir, ["Miami"])

        message = str(excinfo.value)
        assert "CMIP6 inputs are incomplete" in message
        assert "Incomplete D climate forcing" in message
        assert "first missing 1991-01-01" in message


class TestTrainingCoverageGate:
    def test_counts_an_absent_year_and_deduplicates_hours(self):
        from samy_wgen.pipeline.input_checks import report_training_coverage

        dates = pd.date_range("2011-01-01", "2013-12-31 23:00", freq="h")
        edges = dates[dates.year != 2012]
        jan = dates[(dates.year == 2012) & (dates.month == 1)]
        for index in (edges, edges.append(jan.repeat(12))):
            with pytest.raises(SystemExit, match="2012"):
                report_training_coverage(
                    pd.DataFrame({"temp": 20.0}, index=index), key="temp", context="test"
                )

    def test_exempts_partial_edge_years(self):
        from samy_wgen.pipeline.input_checks import report_training_coverage

        idx = pd.date_range("2000-01-01", "2002-02-28 23:00", freq="h")
        frame = pd.DataFrame({"temp": 10.0}, index=idx)

        # 2002 is a partial edge year (~16%); it must not abort the run.
        report_training_coverage(frame, key="temp", context="test")

    def test_fails_on_thin_interior_year(self):
        from samy_wgen.pipeline.input_checks import report_training_coverage

        idx = pd.date_range("2000-01-01", "2003-12-31 23:00", freq="h")
        frame = pd.DataFrame({"temp": 10.0}, index=idx)
        keep = ~((frame.index.year == 2001) & (frame.index.month != 1))
        frame = frame.loc[keep]  # 2001 keeps only January (~8%)

        with pytest.raises(SystemExit, match="2001"):
            report_training_coverage(frame, key="temp", context="test")

    def test_warns_on_thin_interior_year(self, capsys):
        from samy_wgen.pipeline.input_checks import report_training_coverage

        idx = pd.date_range("2000-01-01", "2003-12-31 23:00", freq="h")
        frame = pd.DataFrame({"temp": 10.0}, index=idx)
        keep = ~((frame.index.year == 2001) & (frame.index.month > 6))
        frame = frame.loc[keep]  # 2001 keeps Jan–Jun (~50%)

        report_training_coverage(frame, key="temp", context="test")

        assert "warning" in capsys.readouterr().out

    def test_from_csv_loads_date_column(self, tmp_path):
        from samy_wgen.pipeline.input_checks import report_training_coverage_from_csv

        csv_path = tmp_path / "observations.csv"
        idx = pd.date_range("2000-01-01", "2000-01-02 23:00", freq="h")
        pd.DataFrame({"temp": 10.0, "GHI": 0.0}, index=idx).rename_axis("DATE").to_csv(csv_path)

        # A single short year is an edge case and must not abort.
        report_training_coverage_from_csv(csv_path, context="test")

    def test_from_csv_fails_on_thin_interior_year(self, tmp_path):
        from samy_wgen.pipeline.input_checks import report_training_coverage_from_csv

        csv_path = tmp_path / "observations.csv"
        idx = pd.date_range("2000-01-01", "2003-12-31 23:00", freq="h")
        frame = pd.DataFrame({"temp": 10.0}, index=idx)
        keep = ~((frame.index.year == 2001) & (frame.index.month != 1))
        frame = frame.loc[keep].rename_axis("DATE")
        frame.to_csv(csv_path)

        with pytest.raises(SystemExit, match="2001"):
            report_training_coverage_from_csv(csv_path, context="test")


class TestWeatherArtifacts:
    def test_output_historical_epw_skips_incomplete_year(self, tmp_path, capsys):
        from samy_wgen.pipeline.weather_output import _output_historical_epw

        merged_csv = tmp_path / "observations.csv"
        df = pd.DataFrame(
            {
                "DATE": pd.date_range("1999-01-01", periods=24, freq="h"),
                "temp": [1.0] * 24,
                "dewpoint": [0.0] * 24,
            }
        )
        df.to_csv(merged_csv, index=False)

        assert (
            _output_historical_epw(
                merged_csv=merged_csv,
                city="Miami",
                meta={"lat": 1.0, "lon": 2.0, "tz": -5.0, "country": "US", "elevation_m": 0.0},
                out_dir=tmp_path,
                overwrite=True,
            )
            is None
        )
        assert "no complete historical year" in capsys.readouterr().out

    def test_output_ddy_files_uses_expected_period_slices(self, tmp_path):
        from samy_wgen.pipeline.weather_output import _output_ddy_files

        merged_csv = tmp_path / "observations.csv"
        historical = pd.DataFrame(
            {
                "DATE": pd.date_range("1991-01-01", "2010-12-31 23:00:00", freq="h"),
                "temp": 20.0,
                "dewpoint": 15.0,
                "pressure": 101325.0,
                "wind_speed": 3.0,
            }
        )
        historical.to_csv(merged_csv, index=False)

        future_index = pd.date_range("2021-01-01", "2090-12-31 23:00:00", freq="h")
        future_df = pd.DataFrame(
            {
                "temp": 28.0,
                "dewpoint": 22.0,
                "pressure": 101325.0,
                "wind_speed": 4.0,
            },
            index=future_index,
        )

        written = _output_ddy_files(
            merged_csv=merged_csv,
            output_df=future_df,
            city="Miami",
            ssp="ssp245",
            meta={"lat": 25.76, "lon": -80.19, "tz": -5.0, "country": "US", "elevation_m": 2.0},
            baseline_start=1991,
            baseline_end=2010,
            out_dir=tmp_path,
            overwrite=True,
        )

        names = {path.name for path in written}
        assert names == {
            "Miami_baseline_1991_2010.ddy",
            "Miami_ssp245_2030_2021_2040.ddy",
            "Miami_ssp245_2050_2041_2060.ddy",
            "Miami_ssp245_2080_2071_2090.ddy",
        }


class TestEPWHumidityFallback:
    def test_epw_writer_uses_dewpoint_when_rh_missing(self, tmp_path):
        from samy_wgen.pipeline.gen_samy import _write_epw_for_year

        index = pd.date_range("2001-01-01 00:00:00", periods=8760, freq="h")
        df = pd.DataFrame(
            {
                "temp": 30.0,
                "dewpoint": 20.0,
                "pressure": 101325.0,
                "wind_speed": 2.0,
                "GHI": 0.0,
                "DNI": 0.0,
                "DHI": 0.0,
            },
            index=index,
        )

        out_path = tmp_path / "fallback.epw"
        _write_epw_for_year(df, 2001, out_path)

        first_row = out_path.read_text().splitlines()[8].split(",")
        assert float(first_row[7]) == pytest.approx(20.0, abs=0.2)
        assert 50.0 < float(first_row[8]) < 60.0


def test_samy_run_only_accepts_single_path_generation():
    from samy_wgen.pipeline.run_pipeline import _build_parser

    parser = _build_parser()
    args = parser.parse_args(["--city", "Miami", "--seed", "9"])
    assert args.seed == 9
    for flag in ("--mode", "--members", "--regime-mode", "--rsvar-input"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--city", "Miami", flag, "1"])


def test_download_window_matches_transfer_and_caps_at_2100():
    from samy_wgen.pipeline.run_pipeline import _build_parser, _cmip6_download_range

    for year, expected in [(2025, 2034), (2099, 2100)]:
        args = _build_parser().parse_args(["--city", "Miami", "--end", str(year)])
        assert _cmip6_download_range(args) == (1991, expected)


def test_raw_merge_preserves_missing_rows_and_fractional_time(tmp_path):
    from samy_wgen.pipeline.observation_inputs import _merge_solar

    dates = pd.date_range("2000-01-01 00:30", periods=8784, freq="h")
    isd = pd.DataFrame({"temp": 24.0}, index=dates.delete(100))
    solar = pd.DataFrame({"GHI": 5.0, "DNI": 2.0, "DHI": 4.0}, index=dates.delete(90))
    path = tmp_path / "solar.csv"
    solar.to_csv(path, index_label="DATE")
    merged = _merge_solar(isd, path, tmp_path, True, baseline=(2000, 2000))
    frame = pd.read_csv(merged, parse_dates=["DATE"], index_col="DATE")
    assert frame.index.equals(dates)
    assert pd.isna(frame.temp.iloc[100])
    assert pd.isna(frame.GHI.iloc[90])
    assert frame.GHI.iloc[91] == 5


def test_fit_cache_uses_observations_site_and_baseline(tmp_path, monkeypatch):
    from samy_wgen.pipeline import run_pipeline

    frame = pd.DataFrame(
        {"DATE": pd.date_range("2000-01-01", "2002-12-31", freq="D"), "temp": 25.0}
    )
    source = tmp_path / "prepared.csv"
    frame.to_csv(source, index=False)
    calls = []

    def fit(data, site):
        calls.append((data.index.year.max(), site.stream_id, data.temp.iloc[0]))

    def save(path, model, *, include_reference, observations_sha256):
        assert include_reference
        path.write_text(observations_sha256)

    monkeypatch.setattr(run_pipeline, "fit_weather", fit)
    monkeypatch.setattr(run_pipeline, "save_model", save)

    def run(end=2001, stream_id=1):
        site = run_pipeline.Site(25.7, -80.2, 2.0, stream_id, "Miami")
        return run_pipeline._fit_archive(source, site, (2000, end), tmp_path, False)

    run()
    run()
    run(2002)
    run(2002, 2)
    frame.loc[0, "temp"] = 27.0
    frame.to_csv(source, index=False)
    run(2002, 2)
    assert calls == [(2001, 1, 25), (2002, 1, 25), (2002, 2, 25), (2002, 2, 27)]


def test_project_reuses_only_matching_seed_scenario_and_climate_files(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from samy_wgen.pipeline import run_pipeline

    calls = []
    archive = tmp_path / "archive.npz"
    archive.write_bytes(b"fit")
    site = run_pipeline.Site(25.7, -80.2, 2.0, 1, "Miami")
    model = SimpleNamespace(
        dynamics=SimpleNamespace(site=site),
        baseline=(1991, 2010),
        generate=lambda start, end, seed: seed,
    )
    reference = SimpleNamespace(project=lambda seed, forcing: calls.append((seed, forcing)))

    def write_weather(*args, **kwargs):
        out = tmp_path / "weather.csv"
        out.write_text("weather")
        return [out]

    monkeypatch.setattr(run_pipeline, "load_model", lambda path: (model, reference))
    monkeypatch.setattr(run_pipeline, "load_forcing", lambda root, city, ssp, gcm: ssp)
    monkeypatch.setattr(run_pipeline, "write_weather", write_weather)
    (tmp_path / "Miami").mkdir()
    for ssp in ("ssp245", "ssp585"):
        for path in run_pipeline.forcing_files(tmp_path, "Miami", ssp, "MPI"):
            path.write_text("climate")

    def project(seed=42, ssp="ssp245"):
        args = run_pipeline._build_parser().parse_args(
            ["--city", "Miami", "--seed", str(seed), "--ssp", ssp]
        )
        args.epw_years = [2030]
        run_pipeline._project(args, "Miami", tmp_path, tmp_path, archive, None, {})

    project()
    project()
    project(43)
    project(43, "ssp585")
    path.write_text("updated")
    project(43, "ssp585")
    assert calls == [(42, "ssp245"), (43, "ssp245"), (43, "ssp585"), (43, "ssp585")]
