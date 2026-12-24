"""Preflight checks for climate and observation inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from samy_wgen.model.climate import projection_window
from samy_wgen.pipeline.climate_inputs import load_forcing

CMIP6_SCENARIO_START_YEAR = 2015

# Hourly coverage thresholds for the ISD+NSRDB training series.  A year is
# "thin" below WARN (reported) and cannot train below FAIL (aborts).  Edge
# years (first/last of the series) are exempt because a station record
# legitimately starts or stops mid-year.
TRAINING_COVERAGE_WARN = 0.70
TRAINING_COVERAGE_FAIL = 0.30


def _format_int_ranges(values: list[int]) -> str:
    """Render sorted integers as compact ranges (``1991-2010, 2025``)."""
    values = sorted({int(value) for value in values})
    if not values:
        return "none"
    parts: list[str] = []
    start = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        parts.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    parts.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(parts)


def _format_missing_months(pairs: set[tuple[int, int]]) -> str:
    """Summarize missing (year, month) pairs by year."""
    by_year: dict[int, set[int]] = {}
    for year, month in pairs:
        by_year.setdefault(year, set()).add(month)
    full_years = sorted(year for year, months in by_year.items() if len(months) == 12)
    partial_years = {year: sorted(months) for year, months in by_year.items() if len(months) < 12}
    parts: list[str] = []
    if full_years:
        parts.append(f"{_format_int_ranges(full_years)} (all months)")
    for year in sorted(partial_years):
        parts.append(f"{year} (month(s) {_format_int_ranges(partial_years[year])})")
    return ", ".join(parts)


def cmip6_coverage_issues(
    city: str,
    cmip6_dir: Path,
    ssp: str,
    models: Iterable[str],
    *,
    forecast_years: Iterable[int],
    baseline_years: Iterable[int],
) -> list[str]:
    baseline = list(baseline_years)
    forecast = list(forecast_years)
    windows = [
        (min(baseline), max(baseline)),
        (projection_window(min(forecast))[0], projection_window(max(forecast))[1]),
    ]
    issues = []
    for model in models:
        try:
            forcing = load_forcing(cmip6_dir, city, ssp, model)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            issues.append(f"{model}: {exc}")
            continue
        for start, end in windows:
            try:
                forcing.validated_period(start, end)
            except ValueError as exc:
                issues.append(f"{model}: {exc}")
    return issues


def format_cmip6_issues(issues_by_city: dict[str, list[str]]) -> str:
    """Render a city → issues mapping as an indented, human-readable block."""
    lines: list[str] = []
    for city, issues in issues_by_city.items():
        lines.append(f"  {city}:")
        lines.extend(f"    - {issue}" for issue in issues)
    return "\n".join(lines)


def report_training_coverage(
    frame: pd.DataFrame,
    *,
    key: str,
    context: str,
    baseline_years: Iterable[int] | None = None,
    required_columns: Iterable[str] = (),
) -> None:
    """Report per-year hourly coverage of the ISD+NSRDB training series.

    The merged series is resampled to one row per hour, so coverage is
    ``present hours / (days_in_year * 24)``.  Interior years below
    ``TRAINING_COVERAGE_WARN`` are reported; interior years below
    ``TRAINING_COVERAGE_FAIL`` abort, since such thin years cannot train a
    stable weather generator (for example a file that only contains January).
    Edge years are exempt: a station record legitimately starts or stops
    mid-year.
    """
    columns = [key, *required_columns]
    missing = set(columns) - set(frame.columns)
    if missing:
        raise SystemExit(
            f"ERROR: {context}: missing coverage columns: {', '.join(sorted(missing))}."
        )
    present = np.isfinite(frame[columns].apply(pd.to_numeric, errors="coerce")).all(axis=1)
    hours = present.groupby(frame.index.floor("h")).any()
    if not hours.any():
        raise SystemExit(f"ERROR: {context}: empty series, no coverage to report.")
    first, last = hours.index[0].year, hours.index[-1].year
    counts = hours.groupby(hours.index.year).sum()
    per_year = {
        year: counts.get(year, 0) / (pd.Timestamp(year, 12, 31).dayofyear * 24)
        for year in range(first, last + 1)
    }
    overall = sum(per_year.values()) / len(per_year)
    print(
        f"  [coverage] {context}: overall {overall:.0%} across "
        f"{min(per_year)}-{max(per_year)} ({len(per_year)} year(s))"
    )

    if baseline_years is not None:
        requested = sorted(set(baseline_years))
        if not any(per_year.get(year, 0) > 0 for year in requested):
            raise SystemExit(
                f"ERROR: {context}: no observations in baseline {_format_int_ranges(requested)}."
            )
        thin_baseline = [
            year for year in requested if per_year.get(year, 0) < TRAINING_COVERAGE_WARN
        ]
        if thin_baseline:
            print(
                f"  [warning] {context}: baseline years below {TRAINING_COVERAGE_WARN:.0%} "
                f"coverage: {_format_int_ranges(thin_baseline)}"
            )
        available = hours.index[hours.to_numpy()].to_period("M").unique()
        requested_months = {(year, month) for year in requested for month in range(1, 13)}
        missing_months = requested_months - set(zip(available.year, available.month))
        if missing_months:
            print(
                f"  [warning] {context}: no usable observations for baseline months "
                f"{_format_missing_months(missing_months)}"
            )

    edge_years = {min(per_year), max(per_year)}
    interior = {y: r for y, r in per_year.items() if y not in edge_years}
    critical = {y: r for y, r in interior.items() if r < TRAINING_COVERAGE_FAIL}
    thin = {y: r for y, r in interior.items() if r < TRAINING_COVERAGE_WARN}

    if critical:
        lines = "\n".join(f"    - {y}: {r:.0%}" for y, r in sorted(critical.items()))
        raise SystemExit(
            f"ERROR: {context}: {len(critical)} year(s) below "
            f"{TRAINING_COVERAGE_FAIL:.0%} hourly coverage:\n{lines}\n"
            "Check the ISD/NSRDB inputs or extend the download year range."
        )
    if thin:
        lines = "\n".join(f"    - {y}: {r:.0%}" for y, r in sorted(thin.items()))
        print(
            f"  [warning] {context}: {len(thin)} year(s) below "
            f"{TRAINING_COVERAGE_WARN:.0%} hourly coverage:\n{lines}"
        )


def report_training_coverage_from_csv(
    csv_path: str | Path,
    *,
    context: str,
    datetime_col: str = "DATE",
    key: str = "temp",
    baseline_years: Iterable[int] | None = None,
    required_columns: Iterable[str] = (),
) -> None:
    """Load a merged ISD+NSRDB CSV and run :func:`report_training_coverage`."""
    frame = pd.read_csv(csv_path, parse_dates=[datetime_col]).set_index(datetime_col)
    report_training_coverage(
        frame,
        key=key,
        context=context,
        baseline_years=baseline_years,
        required_columns=required_columns,
    )
