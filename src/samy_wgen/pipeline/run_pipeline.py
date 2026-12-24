"""Prepare observations, fit a weather model and project a single hourly path."""

import argparse
from dataclasses import asdict
import tempfile
from pathlib import Path
from typing import Iterable

import pandas as pd

from samy_wgen import __version__
from samy_wgen.model import Site, fit_weather
from samy_wgen.model.climate import projection_window
from samy_wgen.model.config import DEFAULTS
from samy_wgen.pipeline.cache import _cached_outputs, _cache_matches, _fingerprint, _save_cache
from samy_wgen.pipeline.defaults import (
    BASELINE_START,
    BASELINE_END,
    FORECAST_START,
    FORECAST_END,
    DEFAULT_EPW_YEARS,
    DEFAULT_SSP,
    DEFAULT_DOWNLOAD_DATA,
    DEFAULT_CMIP6_MODEL,
    DEFAULT_ISD_RADIUS_KM,
)
from samy_wgen.pipeline.observation_inputs import prepare_observations_csv
from samy_wgen.pipeline.weather_output import write_weather
from samy_wgen.pipeline.climate_inputs import cmip6_model_stem, forcing_files, load_forcing
from samy_wgen.pipeline.weather_model import load_model, save_model
from samy_wgen.utils.city_utils import resolve_city, resolve_city_codes
from samy_wgen.utils.file_lock import file_lock
from samy_wgen.utils.time_utils import get_utc_offset

from samy_wgen.pipeline.input_checks import (
    CMIP6_SCENARIO_START_YEAR,
    cmip6_coverage_issues,
    format_cmip6_issues,
)


SSP_TO_CMIP6_EXPERIMENT = {
    "ssp126": "ssp1_2_6",
    "ssp245": "ssp2_4_5",
    "ssp370": "ssp3_7_0",
    "ssp585": "ssp5_8_5",
}


def _print_title(title: str) -> None:
    print(f"\n{'-' * 12} {title} {'-' * 12}")


def _load_city_meta(city: str) -> dict:
    """Return lat, lon, tz_offset for an ASCII city code."""
    record = resolve_city(city)
    lat = record.latitude
    lon = record.longitude
    tz = get_utc_offset(city=record.city_ascii, latitude=lat, longitude=lon)
    return {
        "lat": lat,
        "lon": lon,
        "tz": tz,
        "country": record.country_iso2,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="One-click SAMY weather generation pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--city",
        required=True,
        nargs="+",
        help="ASCII city code(s) matching cities_config.csv, e.g. 'Miami' 'Los_Angeles'",
    )

    parser.add_argument(
        "--data-dir", default="data", help="Root data directory (ISD/, NSRDB/, CMIP6/ live here)"
    )
    parser.add_argument(
        "--isd-dir",
        default=None,
        help="ISD station directory (overrides auto-detect under data-dir/ISD/<city>/)",
    )
    parser.add_argument(
        "--nsrdb", default=None, help="NSRDB measurements or aligned LST solar CSV with DATE"
    )
    parser.add_argument(
        "--nsrdb-time-basis",
        choices=["utc", "lst", "auto"],
        default="lst",
        help="Time basis of raw NSRDB records",
    )
    parser.add_argument("--era5-land", type=Path, help="ERA5-Land SSRD NetCDF or UTC CSV")
    parser.add_argument(
        "--cmip6-dir", default=None, help="CMIP6 root directory (overrides data-dir/CMIP6)"
    )
    parser.add_argument(
        "--gcm",
        default=None,
        help="CMIP6 GCM used for coverage, download, and generation. Overrides --cmip6-models.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--observations", type=Path, help="Prepared hourly LST CSV with DATE")
    source.add_argument(
        "--model", type=Path, help="Reuse a fitted weather archive with climate reference"
    )
    parser.add_argument(
        "--stream-id", type=int, help="Stable site identifier (defaults to city ID)"
    )
    parser.add_argument("--latitude", type=float, help="Latitude for prepared observations")
    parser.add_argument("--longitude", type=float, help="Longitude for prepared observations")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: output/<city>)")
    parser.add_argument(
        "--elevation",
        type=float,
        default=None,
        help="Station elevation in metres; defaults to selected station in ISD history",
    )

    parser.add_argument(
        "--baseline-start", type=int, default=BASELINE_START, help="Baseline period start year"
    )
    parser.add_argument(
        "--baseline-end", type=int, default=BASELINE_END, help="Baseline period end year"
    )

    parser.add_argument("--start", default=FORECAST_START, help="Forecast start date")
    parser.add_argument("--end", default=FORECAST_END, help="Forecast end date")

    parser.add_argument(
        "--ssp",
        default=DEFAULT_SSP,
        choices=sorted(SSP_TO_CMIP6_EXPERIMENT),
        help="CMIP6 SSP scenario (e.g. ssp245, ssp585)",
    )

    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare hourly LST weather and solar CSVs without fitting or CMIP6",
    )
    parser.add_argument(
        "--epw-years", default=DEFAULT_EPW_YEARS, help="Comma-separated years for EPW output"
    )

    parser.add_argument("--seed", type=int, default=0, help="Base random seed")

    parser.add_argument(
        "--download-data",
        nargs="+",
        choices=["isd", "nsrdb", "era5-land", "cmip6"],
        default=DEFAULT_DOWNLOAD_DATA,
        help="Auto-download these datasets when required inputs are missing",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Disable automatic download of missing input data",
    )
    parser.add_argument(
        "--isd-station",
        nargs="+",
        default=None,
        help="Override automatic ISD station selection. Single-city mode accepts USAF-WBAN; multi-city mode accepts City=USAF-WBAN mappings",
    )
    parser.add_argument(
        "--isd-radius",
        type=float,
        default=DEFAULT_ISD_RADIUS_KM,
        help="Radius in km for automatic ISD station selection",
    )
    parser.add_argument(
        "--download-years",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        default=None,
        help="Year range for automatic ISD/NSRDB downloads",
    )
    parser.add_argument(
        "--cmip6-models",
        nargs="+",
        default=[DEFAULT_CMIP6_MODEL],
        help="Ordered CMIP6 model list. The pipeline uses the first when --gcm is omitted.",
    )
    parser.add_argument(
        "--cmip6-experiments",
        nargs="+",
        default=None,
        help="CMIP6 CDS experiments for automatic downloads (default: historical + selected SSP)",
    )
    parser.add_argument(
        "--cmip6-years",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        default=None,
        help="Year range for automatic CMIP6 downloads (extended as needed to cover the baseline and centered climate windows)",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore cached intermediate files and rerun all stages",
    )
    return parser


def _cmip6_download_experiments(ssp: str, requested: Iterable[str] | None = None) -> list[str]:
    if requested:
        return list(requested)
    cds_experiment = SSP_TO_CMIP6_EXPERIMENT.get(ssp)
    if cds_experiment is None:
        raise SystemExit(
            f"ERROR: unsupported SSP '{ssp}' for auto-download. "
            f"Expected one of: {sorted(SSP_TO_CMIP6_EXPERIMENT)}"
        )
    return ["historical", cds_experiment]


def _forecast_years(args) -> list[int]:
    start_date = str(getattr(args, "start", FORECAST_START))
    end_date = str(getattr(args, "end", FORECAST_END))
    start = pd.Timestamp(start_date).year
    end = pd.Timestamp(end_date).year
    if start_date not in (str(start), f"{start}-01-01", f"{start}-01-01 00:00"):
        raise ValueError("--start must be a year or January 1")
    if end_date not in (str(end), f"{end}-12-31", f"{end}-12-31 23:00"):
        raise ValueError("--end must be a year or December 31")
    return list(range(start, end + 1))


def _baseline_years(args) -> list[int]:
    start = int(getattr(args, "baseline_start", BASELINE_START))
    end = int(getattr(args, "baseline_end", BASELINE_END))
    return list(range(start, end + 1))


def _cmip6_coverage_issues(city: str, cmip6_dir: Path, args) -> list[str]:
    return cmip6_coverage_issues(
        city,
        cmip6_dir,
        args.ssp,
        _pipeline_cmip6_models(args),
        forecast_years=_forecast_years(args),
        baseline_years=_baseline_years(args),
    )


def _pipeline_cmip6_models(args) -> list[str]:
    return [cmip6_model_stem(getattr(args, "gcm", None) or args.cmip6_models[0])]


def _has_required_cmip6_data(
    city: str,
    cmip6_dir: Path,
    ssp: str,
    models: Iterable[str],
    *,
    forecast_years: Iterable[int] | None = None,
    baseline_years: Iterable[int] | None = None,
) -> bool:
    """Check climate coverage for both training and projection windows."""
    if forecast_years is None:
        forecast_years = range(int(FORECAST_START[:4]), int(FORECAST_END[:4]) + 1)
    if baseline_years is None:
        baseline_years = range(BASELINE_START, BASELINE_END + 1)
    return not cmip6_coverage_issues(
        city,
        cmip6_dir,
        ssp,
        models,
        forecast_years=forecast_years,
        baseline_years=baseline_years,
    )


def _normalize_city_args(requested: list[str]) -> list[str]:
    return resolve_city_codes(requested)


def _cmip6_download_range(args) -> tuple[int, int]:
    baseline = _baseline_years(args)
    forecast = _forecast_years(args)
    start = min(min(baseline), projection_window(min(forecast))[0], CMIP6_SCENARIO_START_YEAR - 1)
    end = max(max(baseline), projection_window(max(forecast))[1], CMIP6_SCENARIO_START_YEAR)
    requested = getattr(args, "cmip6_years", None)
    if requested:
        start = min(start, int(requested[0]))
        end = max(end, int(requested[1]))
    return start, end


def _ensure_batch_cmip6_inputs(args, data_dir: Path, cities: list[str]) -> Path:
    from samy_wgen.pipeline.download_data import download_cmip6_for_cities

    cmip6_dir = Path(args.cmip6_dir) if args.cmip6_dir else data_dir / "CMIP6"
    issues_by_city = {}
    for city in cities:
        issues = _cmip6_coverage_issues(city, cmip6_dir, args)
        if issues:
            issues_by_city[city] = issues
    if not issues_by_city:
        return cmip6_dir

    details = format_cmip6_issues(issues_by_city)
    if args.skip_download or "cmip6" not in set(args.download_data):
        raise SystemExit(
            "ERROR: CMIP6 inputs are incomplete:\n"
            f"{details}\n"
            "Provide --cmip6-dir, pre-download the files, or allow auto-download."
        )

    _print_title("Download CMIP6")
    missing_cities = list(issues_by_city)
    print(f"[batch] CMIP6 inputs are incomplete for: {', '.join(missing_cities)}")
    print(details)
    download_start, download_end = _cmip6_download_range(args)
    print(
        f"[batch] Requesting CMIP6 years {download_start}-{download_end} "
        "(includes baseline and centered climate windows)"
    )
    download_cmip6_for_cities(
        cities=missing_cities,
        models=_pipeline_cmip6_models(args),
        experiments=_cmip6_download_experiments(args.ssp, args.cmip6_experiments),
        year_range=(download_start, download_end),
        output_dir=str(cmip6_dir),
    )

    remaining = {}
    for city in missing_cities:
        issues = _cmip6_coverage_issues(city, cmip6_dir, args)
        if issues:
            remaining[city] = issues
    if remaining:
        raise SystemExit(
            "ERROR: CMIP6 download did not fill the required coverage:\n"
            f"{format_cmip6_issues(remaining)}\n"
            "Check the download log and retry, or provide complete files via --cmip6-dir."
        )
    return cmip6_dir


def _city_out_dir(args, city: str) -> Path:
    if args.out_dir is None:
        return Path("output") / city
    base = Path(args.out_dir)
    if len(args.city) == 1:
        return base
    return base / city


def _fit_archive(
    observations: Path, site: Site, baseline: tuple[int, int], out_dir: Path, overwrite: bool
) -> Path:
    """The same fit and calibration can serve different seeds, horizons and scenarios."""
    path = out_dir / "weather_model.npz"
    manifest = out_dir / ".weather_model.json"
    inputs = dict(
        version=__version__,
        observations=_fingerprint(observations),
        baseline=list(baseline),
        site=asdict(site),
        settings=asdict(DEFAULTS),
    )
    if not overwrite and _cache_matches(manifest, inputs, path):
        print(f"Using fitted model: {path}")
        return path
    frame = pd.read_csv(observations, parse_dates=["DATE"], index_col="DATE")
    frame = frame.loc[(frame.index.year >= baseline[0]) & (frame.index.year <= baseline[1])]
    if frame.empty or (frame.index[0].year, frame.index[-1].year) != baseline:
        raise ValueError("Observations must cover the requested baseline")
    _print_title("Fit daily and hourly weather dynamics")
    model = fit_weather(frame, site)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        archive = Path(tmp) / path.name
        save_model(
            archive, model, include_reference=True, observations_sha256=inputs["observations"]
        )
        archive.replace(path)
    _save_cache(manifest, inputs, path)
    return path


def _project(
    args,
    city: str,
    cmip6_dir: Path,
    out_dir: Path,
    path: Path,
    observations: Path | None,
    meta: dict,
) -> None:
    model, reference = load_model(path)
    site = model.dynamics.site
    if site.city != city or model.baseline != (args.baseline_start, args.baseline_end):
        raise ValueError(f"Model fitted for {site.city} {model.baseline}, check city and baseline")
    if reference is None:
        raise ValueError("Projection requires a model saved with include_reference=True")
    meta.update(
        lat=site.latitude,
        lon=site.longitude,
        elevation_m=site.elevation_m,
        tz=get_utc_offset(latitude=site.latitude, longitude=site.longitude),
    )
    gcm = _pipeline_cmip6_models(args)[0]
    files = forcing_files(cmip6_dir, city, args.ssp, gcm)
    years = _forecast_years(args)
    epw_years = args.epw_years
    inputs = dict(
        version=__version__,
        site=asdict(site),
        baseline=list(model.baseline),
        start=years[0],
        end=years[-1],
        seed=args.seed,
        scenario=args.ssp,
        gcm=gcm,
        model_sha256=_fingerprint(path),
        climate_sha256={f.name: _fingerprint(f) for f in files},
        epw_years=epw_years,
        historical=observations is not None,
    )
    manifest = out_dir / "run.json"
    if not args.overwrite and _cached_outputs(manifest, inputs):
        print(f"Using cached weather: {out_dir}")
        return
    _print_title("Generate and project hourly weather")
    forcing = load_forcing(cmip6_dir, city, args.ssp, gcm)
    weather = reference.project(model.generate(years[0], years[-1], seed=args.seed), forcing)
    manifest.unlink(missing_ok=True)
    outputs = write_weather(
        weather,
        observations,
        out_dir,
        city=city,
        ssp=args.ssp,
        meta=meta,
        baseline=model.baseline,
        epw_years=epw_years,
    )
    _save_cache(manifest, inputs, *outputs)


def _run_city_pipeline(args, city: str, data_dir: Path, cmip6_dir: Path) -> None:
    out_dir = _city_out_dir(args, city)
    meta = _load_city_meta(city)
    observations = args.observations
    path = args.model
    if path is None:
        if observations is None:
            observations = prepare_observations_csv(args, city, data_dir, out_dir, meta)
        else:
            meta["elevation_m"] = args.elevation
            if args.latitude is not None:
                meta.update(lat=args.latitude, lon=args.longitude)
        if args.prepare_only:
            print(f"Prepared hourly input: {observations}")
            return
        stream_id = args.stream_id if args.stream_id is not None else resolve_city(city).city_id
        site = Site(meta["lat"], meta["lon"], meta["elevation_m"], stream_id, city)
        path = _fit_archive(
            observations, site, (args.baseline_start, args.baseline_end), out_dir, args.overwrite
        )
    _project(args, city, cmip6_dir, out_dir, path, observations, meta)


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.baseline_start >= args.baseline_end and not args.prepare_only:
        parser.error("Training requires at least two baseline years")
    if args.baseline_start > args.baseline_end:
        parser.error("Invalid baseline years")
    args.city = _normalize_city_args(args.city)
    if len(args.city) > 1 and any(
        (args.isd_dir, args.nsrdb, args.era5_land, args.stream_id is not None)
    ):
        parser.error("Use single-city runs for site-specific files or a stream override")
    if args.observations or args.model:
        if (
            len(args.city) != 1
            or args.prepare_only
            or args.isd_dir
            or args.nsrdb
            or args.isd_station
            or args.era5_land
        ):
            parser.error(
                "Prepared inputs require a single city and cannot be combined with raw inputs"
            )
    if args.observations and args.elevation is None:
        parser.error("Supply --elevation in metres for prepared observations")
    if args.model and (args.stream_id is not None or args.elevation is not None):
        parser.error("A fitted archive already specifies site and stream")
    if (args.latitude is None) != (args.longitude is None) or (
        args.latitude is not None and not args.observations
    ):
        parser.error("Use --latitude and --longitude together with --observations")
    if args.seed < 0 or (args.stream_id is not None and args.stream_id < 0):
        parser.error("Seed and stream ID must be nonnegative")
    if (
        args.observations
        and args.observations.resolve()
        == (_city_out_dir(args, args.city[0]) / "weather.csv").resolve()
    ):
        parser.error("Use a separate output directory to preserve the input weather.csv")
    data_dir = Path(args.data_dir)
    if args.prepare_only:
        cmip6_dir = data_dir / "CMIP6"
    else:
        try:
            args.epw_years = sorted({int(y) for y in args.epw_years.split(",") if y.strip()})
            years = _forecast_years(args)
            if not years or years[-1] > 2100:
                parser.error("Expected an ordered forecast through 2100")
            cmip6_dir = _ensure_batch_cmip6_inputs(args, data_dir, args.city)
        except ValueError as exc:
            parser.error(str(exc))
    for city in args.city:
        out_dir = _city_out_dir(args, city)
        out_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(out_dir / ".samy-run.lock"):
            _run_city_pipeline(args, city, data_dir, cmip6_dir)


if __name__ == "__main__":
    main()
