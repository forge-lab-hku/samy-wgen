"""Read one matching set of CMIP6 historical and scenario files in native units."""

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from samy_wgen.model import ClimateForcing


MODEL_NAME_TO_STEM = {
    "MPI-ESM1-2-LR": "mpi_esm1_2_lr",
    "CNRM-ESM2-1": "cnrm_esm2_1",
    "MRI-ESM2-0": "mri_esm2_0",
}


def cmip6_model_stem(label: str) -> str:
    """Resolve a display name, file stem, or short CMIP6 alias."""
    key = label.lower().replace("-", "_")
    for name, stem in MODEL_NAME_TO_STEM.items():
        if key in {stem, name.split("-")[0].lower()}:
            return stem
    raise ValueError(
        f"Unsupported CMIP6 model '{label}'. Choose from {', '.join(MODEL_NAME_TO_STEM)}."
    )


@lru_cache(maxsize=512)
def _calendar_days(year: int, calendar: str) -> pd.DatetimeIndex:
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    if calendar == "360_day":
        return dates[np.rint(np.linspace(0, len(dates) - 1, 360)).astype(int)]
    if calendar == "noleap":
        return dates[~((dates.month == 2) & (dates.day == 29))]
    return dates


def cmip6_daily_calendar(times: pd.DatetimeIndex) -> str:
    """Infer the source calendar from complete annual patterns in legacy CSVs."""
    dates = times.normalize().unique().sort_values()
    if not len(dates):
        return "gregorian"
    groups = {year: dates[dates.year == year] for year in dates.year.unique()}
    for calendar in ("360_day", "noleap"):
        if all(
            not days.difference(_calendar_days(year, calendar)).size
            for year, days in groups.items()
        ) and any(
            days.equals(_calendar_days(year, calendar))
            and len(days) < len(_calendar_days(year, "gregorian"))
            for year, days in groups.items()
        ):
            return calendar
    return "gregorian"


def cmip6_missing_days(
    times: pd.DatetimeIndex, valid_times: pd.DatetimeIndex, years: Iterable[int]
) -> pd.DatetimeIndex:
    calendar = cmip6_daily_calendar(times)
    actual = valid_times.normalize()
    parts = [_calendar_days(year, calendar).difference(actual) for year in sorted(set(years))]
    return pd.DatetimeIndex([]).append(parts)


def cmip6_calendar_gaps(times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return only date labels absent by design from the inferred calendar."""
    calendar = cmip6_daily_calendar(times)
    if calendar == "gregorian" or times.empty:
        return pd.DatetimeIndex([])
    parts = [
        _calendar_days(year, "gregorian").difference(_calendar_days(year, calendar))
        for year in range(times.min().year, times.max().year + 1)
    ]
    return pd.DatetimeIndex([]).append(parts)


def _cmip6_daily_view(frame: pd.DataFrame) -> pd.DataFrame:
    """Interpolate structural calendar gaps only. Leave missing observations missing."""
    frame = frame.copy()
    frame.index = frame.index.normalize()
    if frame.index.has_duplicates:
        raise ValueError("Duplicate CMIP6 daily dates")
    gaps = cmip6_calendar_gaps(frame.index)
    if len(gaps):
        frame = frame.reindex(pd.date_range(frame.index.min(), frame.index.max(), freq="D"))
        gaps = gaps.intersection(frame.index)
        neighbors = (frame.shift(1) + frame.shift(-1)) / 2.0
        frame.loc[gaps] = neighbors.loc[gaps]
    return frame


def forcing_files(root: Path, city: str, ssp: str, gcm: str) -> list[Path]:
    stem = cmip6_model_stem(gcm)
    return [
        root / city / f"{stem}_{scenario}{suffix}.csv"
        for suffix in ("", "_monthly")
        for scenario in ("historical", ssp)
    ]


def _read_pair(historical: Path, scenario: Path) -> pd.DataFrame:
    frames = []
    for path in (historical, scenario):
        frame = pd.read_csv(path, index_col="time")
        frame.index = pd.to_datetime(frame.index, errors="raise")
        if frame.empty or frame.index.hasnans:
            raise ValueError(f"Missing climate timestamps in {path.name}")
        frames.append(frame)
    return pd.concat(frames).sort_index()


def load_forcing(root: Path, city: str, ssp: str, gcm: str) -> ClimateForcing:
    daily_hist, daily_ssp, monthly_hist, monthly_ssp = forcing_files(root, city, ssp, gcm)
    daily = _cmip6_daily_view(_read_pair(daily_hist, daily_ssp))
    monthly = _read_pair(monthly_hist, monthly_ssp)
    return ClimateForcing.from_cmip6(daily, monthly)
