"""Prepare fixed-local-time observations for joint daily and hourly training."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logit

from samy_wgen.utils.solar_latent import SOLAR_COLUMNS, encode_solar, solar_geometry

from .climatology import Climatology, lookup, profiles


@dataclass(frozen=True)
class Site:
    latitude: float
    longitude: float
    elevation_m: float
    stream_id: int
    city: str | None = None

    def __post_init__(self):
        if not (
            -90 <= self.latitude <= 90
            and -180 <= self.longitude <= 180
            and np.isfinite(self.elevation_m)
        ):
            raise ValueError("Invalid site coordinates or elevation")
        if not isinstance(self.stream_id, int) or self.stream_id < 0:
            raise ValueError("Provide a stable nonnegative integer stream_id for this site")


def hourly_index(start: int, end: int, minute: int) -> pd.DatetimeIndex:
    """Inclusive whole years, preserving the observation minute within each hour."""
    if not 0 <= minute < 60:
        raise ValueError("Invalid observation minute")
    if start > end:
        raise ValueError("Start year must precede or equal end year")
    return pd.date_range(
        f"{start}-01-01", f"{end+1}-01-01", freq="h", inclusive="left", name="DATE"
    ) + pd.Timedelta(minutes=minute)


def _screen(frame: pd.DataFrame, max_gap_hours: int) -> np.ndarray:
    """Fill only bounded gaps whose two endpoints belong to the supplied training period."""
    if not isinstance(max_gap_hours, int) or max_gap_hours < 0:
        raise ValueError("max_gap_hours must be a nonnegative integer")
    values = frame[["temp", "pressure", "wind_speed", "dewpoint"]].to_numpy(dtype=float, copy=True)
    values[~np.isfinite(values)] = np.nan
    t, p, w, td = values.T
    p[(p < 850) | (p > 1100)] = np.nan
    w[w < 0] = np.nan
    t[td > t + 0.5] = np.nan
    minor = td > t
    td[minor] = t[minor]
    for column in values.T:
        good = np.flatnonzero(np.isfinite(column))
        gaps = np.diff(good)
        for left in np.flatnonzero((gaps > 1) & (gaps <= max_gap_hours + 1)):
            i, j = good[left : left + 2]
            column[i + 1 : j] = np.linspace(column[i], column[j], j - i + 1)[1:-1]
    np.minimum(t, td, out=td, where=np.isfinite(t))
    return values


@dataclass(frozen=True)
class TrainingData:
    daily: Climatology
    hourly: Climatology
    daily_anomalies: np.ndarray
    hourly_anomalies: np.ndarray
    calm: np.ndarray
    cos_zenith: np.ndarray
    valid_hours: np.ndarray
    solar_targets: np.ndarray


def prepare_observations(frame: pd.DataFrame, site: Site, max_gap_hours: int) -> TrainingData:
    """Fit profiles on training years only. Pressure must be sea-level hPa."""
    ix = frame.index
    if (
        not isinstance(ix, pd.DatetimeIndex)
        or ix.empty
        or ix.hasnans
        or ix.tz is not None
        or not ix.equals(hourly_index(ix[0].year, ix[-1].year, ix[0].minute))
    ):
        raise ValueError("Expected complete hourly calendar years in timezone-naive fixed LST")
    required = {"temp", "pressure", "wind_speed", "dewpoint", *SOLAR_COLUMNS}
    if not required.issubset(frame.columns) or not frame.columns.is_unique:
        raise ValueError(f"Expected unique observation columns including {sorted(required)}")
    weather = _screen(frame, max_gap_hours)
    if not np.isfinite(weather[:, 1]).any():
        raise ValueError("Expected sea-level pressure in hPa")
    solar = frame[list(SOLAR_COLUMNS)].astype(float)
    encoded, _ = encode_solar(solar, site.latitude, site.longitude)
    valid = encoded.notna().all(axis=1).to_numpy()
    cos, _, toa = solar_geometry(ix, site.latitude, site.longitude)
    daylight = cos > 0.05
    state = np.column_stack([weather, encoded])
    state[~daylight, 4:] = np.nan
    mu, sd = profiles(state, ix)
    state[:, 4:] = encoded.to_numpy()
    z = (state - lookup(mu, ix)) / lookup(sd, ix)
    z[cos <= 0, 4:] = np.nan
    rng = np.random.default_rng([1984, ix[0].year, site.stream_id])
    noise = rng.normal(size=(len(z), 2)) * np.sqrt(0.19)
    for i in np.flatnonzero((cos <= 0) & valid):
        z[i, 4:] = noise[i]
        if i > 0 and np.isfinite(z[i - 1, 4]):
            z[i, 4:] += 0.9 * z[i - 1, 4:]
    hourly, z = Climatology.from_anomalies(z, mu, sd, ix, 3)
    t, p, w, td = weather.T
    calm = profiles(np.where(np.isfinite(w), w == 0, np.nan)[:, None], ix)[0]

    energy = np.where(daylight, toa, 0.0).reshape(-1, 24).sum(1)
    good = (~daylight | valid).reshape(-1, 24).all(1) & (energy > 0)
    ghi = np.where(daylight, solar["GHI"].to_numpy(), 0.0).reshape(-1, 24).sum(1)
    clearness = np.divide(ghi, energy, out=np.full_like(energy, np.nan), where=good)
    daily = np.column_stack([v.reshape(-1, 24).mean(1) for v in (t, td, p, w)])
    daily[:, 3] = np.log(daily[:, 3] + 0.5)
    daily = np.column_stack([daily, logit(np.clip(clearness, 1e-4, 1 - 1e-4))])
    days = ix[::24]
    mean, std = profiles(daily, days)
    dz = (daily - lookup(mean, days)) / lookup(std, days)
    daily_climate, dz = Climatology.from_anomalies(dz, mean, std, days, 1)

    targets = []
    for month in range(1, 13):
        block = solar.loc[valid & (ix.month == month), ["GHI", "DNI"]]
        by_hour = block.groupby(block.index.hour).mean().reindex(range(24))
        targets.append(by_hour.interpolate(limit_direction="both").mean().to_numpy())
    if not np.isfinite(targets).all():
        raise ValueError("Need valid solar observations for every month")
    return TrainingData(
        daily_climate,
        hourly,
        dz,
        z,
        calm,
        cos,
        np.isfinite(z[:, :4]).all(1) & valid,
        np.array(targets),
    )
