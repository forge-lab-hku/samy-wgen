"""Select and align station observations and calibrated radiation in fixed LST."""

import math
from pathlib import Path
import tempfile
from typing import Iterable

import pandas as pd

from .cache import _file_signature, _cache_matches, _save_cache
from .defaults import BASELINE_START, BASELINE_END, DEFAULT_ISD_YEAR_RANGE, DEFAULT_NSRDB_YEAR_RANGE
from .input_checks import report_training_coverage
from samy_wgen.model.observations import hourly_index


def _station_elevation(station_dir: Path, history_path: Path, override: float | None) -> float:
    """Resolve selected ISD station elevation, with an explicit CLI override."""
    if override is not None:
        return override
    station_id = station_dir.name.split("_", 1)[0]
    if not history_path.exists():
        raise SystemExit(f"ERROR: {history_path} is unavailable; pass --elevation")
    try:
        usaf, wban = station_id.split("-", 1)
        history = pd.read_csv(history_path, dtype={"USAF": str, "WBAN": str})
        match = history.loc[(history["USAF"] == usaf) & (history["WBAN"] == wban)]
        elevation = float(match.iloc[0]["ELEV(M)"])
    except (ValueError, IndexError, KeyError) as exc:
        raise SystemExit(
            f"ERROR: no elevation for ISD station {station_id}; pass --elevation"
        ) from exc
    if not math.isfinite(elevation) or not -1000 <= elevation < 9999.9:
        raise SystemExit(f"ERROR: invalid elevation for ISD station {station_id}; pass --elevation")
    return elevation


def _find_isd_dir(city: str, base: Path, station_id: str | None = None) -> Path:
    """Find a station directory with usable ISD archives."""
    from samy_wgen.pipeline.download_data import _usable_isd_archive

    city_dir = base / "ISD" / city
    if not city_dir.exists():
        raise SystemExit(f"ERROR: ISD directory not found: {city_dir}")
    stations = [
        path
        for path in sorted(city_dir.iterdir())
        if path.is_dir()
        and (station_id is None or path.name.split("_", 1)[0] == station_id)
        and any(_usable_isd_archive(archive) for archive in path.glob("*.gz"))
    ]
    if not stations:
        raise SystemExit(f"ERROR: No usable ISD archives for {station_id or city} under {city_dir}")
    if len(stations) > 1:
        print(f"  [info] Multiple ISD stations found, using: {stations[0].name}")
    return stations[0]


def _find_nsrdb_csv(city: str, base: Path, required_years: Iterable[int] = ()) -> Path:
    """Select a local solar CSV by usable coverage."""
    nsrdb_dir = base / "NSRDB"
    if not nsrdb_dir.exists():
        raise SystemExit(f"ERROR: NSRDB directory not found: {nsrdb_dir}")
    city_slug = city.lower().replace(" ", "_")
    pattern = f"nsrdb_{city_slug}*.csv"
    required = set(required_years)
    candidates = []
    for path in sorted(nsrdb_dir.glob(pattern)):
        try:
            solar = _load_solar_hourly(path).dropna()
        except (OSError, KeyError, ValueError):
            continue
        # NSRDB downloads omit Feb 29 by request, even in leap years.
        hours = solar.index[~((solar.index.month == 2) & (solar.index.day == 29))]
        counts = hours.to_series().groupby(hours.year).size()
        complete = set(counts.index[counts == 8760])
        if complete and required.issubset(complete):
            candidates.append((len(complete), path))
    if not candidates:
        raise SystemExit(
            f"ERROR: No NSRDB CSV with usable hourly solar coverage for '{city}' in {nsrdb_dir}.\n"
            f"  Expected pattern: {pattern}, required years: {sorted(required)}"
        )
    return max(candidates)[1]


def _load_solar_hourly(path: Path) -> pd.DataFrame:
    columns = ["GHI", "DNI", "DHI"]
    source = pd.read_csv(
        path, usecols=lambda col: col in {*columns, "DATE", "Year", "Month", "Day", "Hour"}
    )
    if "DATE" in source:
        times = pd.to_datetime(source["DATE"])
    else:
        times = pd.to_datetime(source[["Year", "Month", "Day", "Hour"]].rename(columns=str.lower))
    solar = source[columns].apply(pd.to_numeric, errors="coerce")
    solar.index = pd.DatetimeIndex(times, name="DATE")
    return solar.where(solar.abs().lt(float("inf"))).resample("h").mean()


def _solar_months(path: Path) -> pd.PeriodIndex:
    frame = pd.read_csv(
        path,
        usecols=lambda col: col in {"DATE", "Year", "Month", "GHI", "DNI", "DHI"},
    )
    solar = ["GHI", "DNI", "DHI"]
    if not set(solar).issubset(frame):
        return pd.PeriodIndex([], freq="M")
    frame = frame.dropna(subset=solar)
    if "DATE" in frame:
        dates = pd.to_datetime(frame["DATE"], errors="coerce")
    elif {"Year", "Month"}.issubset(frame):
        dates = pd.to_datetime(
            {"year": frame["Year"], "month": frame["Month"], "day": 1},
            errors="coerce",
        )
    else:
        return pd.PeriodIndex([], freq="M")
    return pd.PeriodIndex(dates.dropna(), freq="M").unique().sort_values()


def _resolve_solar_for_baseline(
    args, city: str, data_dir: Path, out_dir: Path, nsrdb_csv: Path, meta: dict
) -> Path:
    """Calibrate the hourly ERA5-Land grid at actual NSRDB observation times."""
    from samy_wgen.pipeline.download_data import _era5_land_file_covers_request, download_era5_land
    from samy_wgen.utils.solar_calibration import calibrate_era5_land_solar

    expected = pd.period_range(f"{args.baseline_start}-01", f"{args.baseline_end}-12", freq="M")
    if "DATE" in pd.read_csv(nsrdb_csv, nrows=0).columns:
        # A pre-aligned LST file provides the complete radiation input.
        return nsrdb_csv

    # The fixed-LST baseline needs one extra UTC day at each edge.
    start = expected[0].start_time - pd.Timedelta(days=1)
    end = expected[-1].end_time.normalize() + pd.Timedelta(days=1)
    era_dir = data_dir / "ERA5_Land"
    variable = "surface_solar_radiation_downwards"
    era_path = args.era5_land
    for candidate in sorted((era_dir / city).glob(f"era5_land_{city.lower()}_{variable}_*.nc")):
        if era_path is not None:
            break
        try:
            first, last = map(pd.Timestamp, candidate.stem.rsplit("_", 1)[-1].split("-"))
        except ValueError:
            continue
        if (
            first <= start
            and last >= end
            and _era5_land_file_covers_request(candidate, variable, first, last)
        ):
            era_path = candidate
            break
    if era_path is None:
        if args.skip_download or "era5-land" not in args.download_data:
            raise SystemExit(
                f"ERROR: ERA5-Land radiation is required for the {args.baseline_start}–{args.baseline_end} baseline for {city}. "
                "Supply --era5-land, a calibrated LST CSV via --nsrdb, or allow ERA5-Land download."
            )
        print("Download ERA5-Land Solar")
        (era_path,) = download_era5_land(
            city,
            lat=meta["lat"],
            lon=meta["lon"],
            start_date=start.date().isoformat(),
            end_date=end.date().isoformat(),
            output_dir=str(era_dir),
            variables=[variable],
        )

    output = out_dir / "solar_calibrated_lst.csv"
    cache_path = out_dir / ".solar_calibrated_lst.json"
    cache_inputs = {
        "baseline": [args.baseline_start, args.baseline_end],
        "nsrdb_time_basis": args.nsrdb_time_basis,
        "screening": "joint_solar",
        "era5": _file_signature(era_path),
        "nsrdb": _file_signature(nsrdb_csv),
        "lat": meta["lat"],
        "longitude": meta["lon"],
        "tz": meta["tz"],
    }
    if not args.overwrite and _cache_matches(cache_path, cache_inputs, output):
        return output

    print("Calibrate ERA5-Land With NSRDB")
    cache_path.unlink(missing_ok=True)
    solar = calibrate_era5_land_solar(
        era_path,
        nsrdb_csv,
        latitude=meta["lat"],
        longitude=meta["lon"],
        utc_offset_hours=meta["tz"],
        nsrdb_time_basis=args.nsrdb_time_basis,
        min_overlap_samples=100,
        training_years=(args.baseline_start, args.baseline_end),
    )
    solar.to_csv(output)
    if not expected.isin(_solar_months(output)).all():
        raise SystemExit(
            f"ERROR: Calibrated solar still misses baseline months for {city}: {output}"
        )
    _save_cache(cache_path, cache_inputs, output)
    return output


def _ensure_pipeline_inputs(args, data_dir: Path, city: str) -> tuple[Path, Path]:
    from samy_wgen.pipeline.download_data import (
        _city_meta,
        _parse_isd_station_args,
        _resolve_nsrdb_source,
        download_isd,
        download_nsrdb,
        select_best_isd_station,
    )

    station_map = _parse_isd_station_args(args.isd_station, args.city)
    station_id = (station_map or {}).get(city)
    if args.isd_dir:
        isd_station_dir = Path(args.isd_dir)
    else:
        try:
            isd_station_dir = _find_isd_dir(city, data_dir, station_id)
        except SystemExit:
            if args.skip_download or "isd" not in set(args.download_data):
                raise
            print("Download ISD")
            yr_start, yr_end = (
                args.download_years if args.download_years else DEFAULT_ISD_YEAR_RANGE
            )
            station_id = station_id or select_best_isd_station(
                city=city,
                radius_km=args.isd_radius,
                cache_dir=str(data_dir / "ISD"),
            )
            download_isd(
                station_id=station_id,
                city=city,
                years=list(range(yr_start, yr_end + 1)),
                output_dir=str(data_dir / "ISD"),
            )
            isd_station_dir = _find_isd_dir(city, data_dir, station_id)

    if args.nsrdb:
        nsrdb_csv = Path(args.nsrdb)
    else:
        yr_start, yr_end = args.download_years or DEFAULT_NSRDB_YEAR_RANGE
        requested_years = list(range(yr_start, yr_end + 1))
        baseline = set(
            range(
                getattr(args, "baseline_start", BASELINE_START),
                getattr(args, "baseline_end", BASELINE_END) + 1,
            )
        )
        try:
            static_sources = _resolve_nsrdb_source(city)
        except ValueError:
            static_sources = []
        required = {
            year
            for _, first, last in static_sources
            for year in requested_years
            if year in baseline and first <= year <= last
        }
        try:
            nsrdb_csv = _find_nsrdb_csv(city, data_dir, required)
        except SystemExit:
            if args.skip_download or "nsrdb" not in set(args.download_data):
                raise
            print("Download NSRDB")
            meta = _city_meta(city)
            result = download_nsrdb(
                city=city,
                lat=meta["lat"],
                lon=meta["lon"],
                years=requested_years,
                output_dir=str(data_dir / "NSRDB"),
            )
            if not result["success"]:
                raise SystemExit(
                    f"ERROR: NSRDB download did not produce complete data for {city}: {result}"
                )
            nsrdb_csv = Path(result["success"][0]["path"])

    return isd_station_dir, nsrdb_csv


def _parse_station(isd_station_dir: Path) -> pd.DataFrame:
    """Parse ISD .gz files → raw UTC DataFrame (not written to disk)."""
    from samy_wgen.utils.parse_ISD import process_station_directory

    print(f"Parsing ISD .gz from: {isd_station_dir.name}")
    with tempfile.TemporaryDirectory() as tmp:
        result_path = process_station_directory(str(isd_station_dir), tmp)
        if result_path is None:
            raise SystemExit(f"ERROR: could not read weather records from {isd_station_dir}")
        raw = pd.read_csv(result_path, parse_dates=["datestamp"], low_memory=False)
    print(f"  parsed {len(raw):,} records")
    return raw


def _hourly_station_weather(
    isd_raw: pd.DataFrame, city: str, lat: float, lon: float, out_dir: Path
) -> pd.DataFrame:
    """Aggregate station fields by UTC hour before converting to fixed local time."""
    from samy_wgen.utils.parse_ISD import remap_isd_columns, resample_isd_hourly
    from samy_wgen.utils.time_utils import utc_to_lst

    csv_path = out_dir / "station_lst.csv"
    print("Remapping ISD columns + UTC→LST")
    raw = isd_raw.dropna(subset=["datestamp"]).set_index("datestamp").sort_index()
    df = remap_isd_columns(raw)

    key_cols = [c for c in ["temp", "dewpoint", "pressure", "wind_speed"] if c in df.columns]
    df = df.dropna(subset=key_cols, how="all")
    df = utc_to_lst(resample_isd_hourly(df), city=city, latitude=lat, longitude=lon)

    yr_min, yr_max = df.index.year.min(), df.index.year.max()
    print(f"  {len(df):,} hourly rows, {yr_min}–{yr_max}")
    df.index.name = "DATE"
    df.to_csv(csv_path)
    print(f"  saved: {csv_path.name}")
    return df


def _merge_solar(
    isd_lst: pd.DataFrame,
    nsrdb_csv: Path,
    out_dir: Path,
    overwrite: bool,
    *,
    isd_csv: Path | None = None,
    baseline: tuple[int, int] | None = None,
) -> Path:
    """Merge ISD LST + NSRDB solar (GHI/DNI/DHI) → observations.csv."""
    csv_path = out_dir / "observations.csv"
    cache_path = out_dir / ".observations.json"
    cache_inputs = (
        {
            "baseline": list(baseline) if baseline else None,
            "isd": _file_signature(isd_csv),
            "solar": _file_signature(nsrdb_csv),
        }
        if isd_csv is not None
        else None
    )
    if (
        not overwrite
        and cache_inputs is not None
        and _cache_matches(cache_path, cache_inputs, csv_path)
    ):
        print(f"Cache hit: {csv_path.name}")
        return csv_path

    cache_path.unlink(missing_ok=True)
    print(f"Merging aligned solar data: {nsrdb_csv.name}")
    if "DATE" in pd.read_csv(nsrdb_csv, nrows=0).columns:
        solar = pd.read_csv(nsrdb_csv, parse_dates=["DATE"], index_col="DATE")[
            ["GHI", "DNI", "DHI"]
        ]
        if solar.index.has_duplicates or not (solar.index.minute == isd_lst.index[0].minute).all():
            raise ValueError("Solar timestamps must be unique and aligned to the ISD local hour")
    else:
        solar = _load_solar_hourly(nsrdb_csv)
        solar.index += pd.Timedelta(minutes=isd_lst.index[0].minute)
    # Keep missing rows. Screening and bounded interpolation belong to the model.
    index = hourly_index(*baseline, isd_lst.index[0].minute) if baseline else isd_lst.index
    merged = isd_lst.reindex(index).join(solar, how="left")

    report_training_coverage(merged, key="temp", context="ISD+NSRDB training series")

    yr_min, yr_max = merged.index.year.min(), merged.index.year.max()
    print(f"  {len(merged):,} hourly rows, {yr_min}–{yr_max}")
    merged.index.name = "DATE"
    merged.to_csv(csv_path)
    if cache_inputs is not None:
        _save_cache(cache_path, cache_inputs, csv_path)
    print(f"  saved: {csv_path.name}")
    return csv_path


def prepare_observations_csv(args, city: str, data_dir: Path, out_dir: Path, meta: dict) -> Path:
    isd_station_dir, nsrdb_csv = _ensure_pipeline_inputs(args, data_dir, city)
    if not args.prepare_only:
        meta["elevation_m"] = _station_elevation(
            isd_station_dir, data_dir / "ISD" / "isd-history.csv", args.elevation
        )

    ow = args.overwrite
    isd_lst_cache = out_dir / "station_lst.csv"
    isd_manifest = out_dir / ".station_lst.json"
    isd_inputs = {
        "resample": "utc_hour",
        "station": str(isd_station_dir.resolve()),
        "files": [_file_signature(path) for path in sorted(isd_station_dir.glob("*.gz"))],
        "city": city,
        "lat": meta["lat"],
        "longitude": meta["lon"],
        "tz": meta["tz"],
    }
    if not ow and _cache_matches(isd_manifest, isd_inputs, isd_lst_cache):
        print("Cache hit: station_lst.csv  (skipping ISD parse)")
        isd_lst = pd.read_csv(isd_lst_cache, parse_dates=["DATE"]).set_index("DATE")
    else:
        isd_manifest.unlink(missing_ok=True)
        isd_raw = _parse_station(isd_station_dir)
        isd_lst = _hourly_station_weather(
            isd_raw,
            city,
            meta["lat"],
            meta["lon"],
            out_dir,
        )
        _save_cache(isd_manifest, isd_inputs, isd_lst_cache)

    nsrdb_csv = _resolve_solar_for_baseline(args, city, data_dir, out_dir, nsrdb_csv, meta)
    return _merge_solar(
        isd_lst,
        nsrdb_csv,
        out_dir,
        overwrite=ow,
        isd_csv=isd_lst_cache,
        baseline=(args.baseline_start, args.baseline_end),
    )
