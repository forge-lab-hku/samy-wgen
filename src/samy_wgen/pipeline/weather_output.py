"""Write observation and scenario weather files for building simulation."""

from pathlib import Path

import pandas as pd

from .defaults import BASELINE_START, BASELINE_END


FUTURE_DDY_PERIODS = {
    2030: (2021, 2040),
    2050: (2041, 2060),
    2080: (2071, 2090),
}


def _load_hourly_csv(csv_path: Path, datetime_col: str) -> pd.DataFrame:
    return pd.read_csv(csv_path, parse_dates=[datetime_col]).set_index(datetime_col)


def _output_historical_epw(
    merged_csv: Path,
    city: str,
    meta: dict,
    out_dir: Path,
    overwrite: bool,
    baseline_start: int = BASELINE_START,
    baseline_end: int = BASELINE_END,
) -> Path | None:
    """Prefer 2000, then try the latest exportable year in the fit baseline."""
    from samy_wgen.pipeline.gen_samy import _write_epw_for_year

    historical_df = _load_hourly_csv(merged_csv, "DATE")
    epw_dir = out_dir / "EPW"
    epw_dir.mkdir(parents=True, exist_ok=True)
    years = historical_df.index.year.unique()
    candidates = sorted(
        (year for year in years if baseline_start <= year <= baseline_end),
        key=lambda year: (year == 2000, year),
        reverse=True,
    )
    for year in candidates:
        epw_path = epw_dir / f"{city}_historical_{year}.epw"
        if epw_path.exists() and not overwrite:
            print(f"  [EPW] Cache hit: {epw_path.name}")
            return epw_path
        try:
            _write_epw_for_year(
                df=historical_df,
                year=year,
                out_path=epw_path,
                location=f"{city}-{meta.get('country', 'XX')}",
                lat=meta["lat"],
                lon=meta["lon"],
                tz=meta["tz"],
                elevation_m=meta.get("elevation_m", 0.0),
                pressure_reference="sea_level",
            )
        except ValueError as exc:
            print(f"  [EPW] WARNING: historical {year} skipped ({exc})")
            continue
        print(f"  [EPW] {epw_path.name}")
        return epw_path
    print("  [EPW] WARNING: no complete historical year available for export")
    return None


def _output_epw(
    output_df: pd.DataFrame,
    epw_years: list[int],
    city: str,
    ssp: str,
    meta: dict,
    out_dir: Path,
    overwrite: bool,
) -> list[Path]:
    """Write one EPW per requested year → EPW/<city>_<ssp>_<year>.epw."""
    from samy_wgen.pipeline.gen_samy import _write_epw_for_year

    print("Write EPW")
    epw_dir = out_dir / "EPW"
    epw_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for year in epw_years:
        epw_path = epw_dir / f"{city}_{ssp}_{year}.epw"
        if epw_path.exists() and not overwrite:
            print(f"  [EPW] Cache hit: {epw_path.name}")
            written.append(epw_path)
            continue
        if (output_df.index.year == year).sum() == 0:
            print(f"  [EPW] WARNING: no data for {year}, skipping")
            continue
        _write_epw_for_year(
            df=output_df,
            year=year,
            out_path=epw_path,
            location=f"{city}-{meta.get('country', 'XX')}",
            lat=meta["lat"],
            lon=meta["lon"],
            tz=meta["tz"],
            elevation_m=meta.get("elevation_m", 0.0),
            pressure_reference="sea_level",
        )
        print(f"  [EPW] {epw_path.name}")
        written.append(epw_path)
    return written


def _output_ddy_files(
    merged_csv: Path | None,
    output_df: pd.DataFrame,
    city: str,
    ssp: str,
    meta: dict,
    baseline_start: int,
    baseline_end: int,
    out_dir: Path,
    overwrite: bool,
) -> list[Path]:
    """Write baseline and future DDYs from their multi-year period slices."""
    from samy_wgen.utils.create_epw_ddy import write_ddy_from_dataframe

    ddy_dir = out_dir / "DDY"
    ddy_dir.mkdir(parents=True, exist_ok=True)

    period_specs = []
    if merged_csv is not None:
        historical_df = _load_hourly_csv(merged_csv, "DATE")
        period_specs.append(
            (
                "baseline",
                baseline_start,
                baseline_end,
                historical_df,
                f"{city} baseline {baseline_start}-{baseline_end}",
            )
        )
    for rep_year, (start_year, end_year) in FUTURE_DDY_PERIODS.items():
        label = f"{city} {ssp} {rep_year}"
        period_specs.append((str(rep_year), start_year, end_year, output_df, label))

    written: list[Path] = []
    for key, start_year, end_year, df, label in period_specs:
        period_df = df[(df.index.year >= start_year) & (df.index.year <= end_year)].copy()
        if period_df.empty:
            print(f"  [DDY] WARNING: no data for {key} period {start_year}-{end_year}, skipping")
            continue

        # A short forecast must not be labelled as a complete design period.
        start_year, end_year = period_df.index.year.min(), period_df.index.year.max()
        if key == "baseline":
            ddy_path = ddy_dir / f"{city}_baseline_{start_year}_{end_year}.ddy"
        else:
            label = f"{city} {ssp} {start_year}-{end_year}"
            ddy_path = ddy_dir / f"{city}_{ssp}_{key}_{start_year}_{end_year}.ddy"

        if ddy_path.exists() and not overwrite:
            print(f"  [DDY] Cache hit: {ddy_path.name}")
            written.append(ddy_path)
            continue

        write_ddy_from_dataframe(
            period_df,
            ddy_path,
            city=city,
            country=meta.get("country", "XX"),
            lat=meta["lat"],
            lon=meta["lon"],
            tz=meta["tz"],
            elevation_m=meta.get("elevation_m", 0.0),
            label=label,
            pressure_reference="sea_level",
        )
        print(f"  [DDY] {ddy_path.name}")
        written.append(ddy_path)

    return written


def write_weather(
    weather: pd.DataFrame,
    observations: Path | None,
    out_dir: Path,
    *,
    city: str,
    ssp: str,
    meta: dict,
    baseline: tuple[int, int],
    epw_years: list[int],
) -> list[Path]:
    """Refresh the full set together after the run manifest has been invalidated."""
    csv = out_dir / "weather.csv"
    weather.to_csv(csv, index_label="DATE")
    outputs = [csv]
    if observations is not None:
        historical = _output_historical_epw(observations, city, meta, out_dir, True, *baseline)
        if historical:
            outputs.append(historical)
    outputs.extend(_output_epw(weather, epw_years, city, ssp, meta, out_dir, True))
    outputs.extend(
        _output_ddy_files(observations, weather, city, ssp, meta, *baseline, out_dir, True)
    )
    return outputs
