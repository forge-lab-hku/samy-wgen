"""Circular local-time climatology and reversible seasonal dewpoint coordinates."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d


def calendar(index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Return day numbers on a 365-day calendar and a separate leap-day mask."""
    day = index.dayofyear.to_numpy() - 1 - (index.is_leap_year & (index.month > 2)).astype(int)
    return day, (index.month == 2) & (index.day == 29)


def annual_phase(index: pd.DatetimeIndex) -> np.ndarray:
    day, leap = calendar(index)
    return 2.0 * np.pi * np.where(leap, 58.5, day) / 365.0


def lookup(profile: np.ndarray, index: pd.DatetimeIndex) -> np.ndarray:
    """Interpolate February 29 between the adjacent calendar days."""
    day, leap = calendar(index)
    hour = index.hour.to_numpy() if profile.shape[1] == 24 else np.zeros(len(index), int)
    values = profile[day, hour]
    values[leap] = (profile[58, hour[leap]] + profile[59, hour[leap]]) / 2
    return values


def profiles(values: np.ndarray, index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Estimate means and residual scales over a circular 31-day window."""
    day, leap = calendar(index)
    slots = 24 if index[1].hour != index[0].hour else 1
    cells = day * slots + index.hour.to_numpy()

    def smooth(column):
        keep = ~leap & np.isfinite(column)

        def aggregate(weights):
            sums = np.bincount(cells[keep], weights=weights, minlength=365 * slots)
            return (
                uniform_filter1d(sums.reshape(365, slots).astype(float), 31, axis=0, mode="wrap")
                * 31
            )

        count = aggregate(None)
        mean = aggregate(column[keep]) / np.maximum(1, count)
        missing = count < 19.99
        if missing.all(axis=1).any():
            raise ValueError("Insufficient seasonal observations in a 31-day window")
        # Borrow neighboring hours for sparse solar profiles near sunrise and sunset.
        for row, mask in zip(mean, missing):
            if mask.any():
                row[mask] = np.interp(np.flatnonzero(mask), np.flatnonzero(~mask), row[~mask])
        return mean

    mean = np.stack([smooth(v) for v in values.T], axis=-1)
    residual = values - lookup(mean, index)
    std = np.sqrt(np.maximum(1e-6, np.stack([smooth(v * v) for v in residual.T], axis=-1)))
    return mean, std


def _dewpoint_shape(z: np.ndarray, index: pd.DatetimeIndex) -> np.ndarray:
    """Balance the 5th and 95th percentiles around the median, pooling local hours."""
    day, leap = calendar(index)
    valid = np.isfinite(z) & ~leap
    pools = [z[valid & (day == d)] for d in range(365)]
    padded = pools[-15:] + pools + pools[:15]
    windows = [np.concatenate(padded[i : i + 31]) for i in range(365)]
    if min(map(len, windows)) < 20:
        raise ValueError("Insufficient dewpoint observations for seasonal transform")
    low, mid, high = np.array([np.quantile(a, (0.05, 0.5, 0.95)) for a in windows]).T
    num = -(high + low - 2.0 * mid)
    den = np.hypot(high, 1) + np.hypot(low, 1) - 2.0 * np.hypot(mid, 1)
    shape = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6).clip(-0.5, 0.5)
    for _ in range(2):
        shape = uniform_filter1d(shape, 31, mode="wrap")
    return shape.clip(-0.5, 0.5)[:, None, None]


@dataclass(frozen=True)
class DewpointTransform:
    center: np.ndarray
    scale: np.ndarray
    shape: np.ndarray
    transformed_mean: np.ndarray
    transformed_scale: np.ndarray

    @classmethod
    def fit(
        cls, anomaly: np.ndarray, center: np.ndarray, scale: np.ndarray, index: pd.DatetimeIndex
    ) -> "DewpointTransform":
        shape = _dewpoint_shape(anomaly, index)
        u = anomaly + lookup(shape, index).ravel() * (np.hypot(anomaly, 1) - 1)
        mean, std = profiles(u[:, None], index)
        return cls(center, scale, shape, mean, std)

    def at(self, index: pd.DatetimeIndex) -> tuple[np.ndarray, ...]:
        return tuple(
            lookup(a, index).ravel()
            for a in (
                self.center,
                self.scale,
                self.shape,
                self.transformed_mean,
                self.transformed_scale,
            )
        )

    def forward(self, temperature: np.ndarray, index: pd.DatetimeIndex) -> np.ndarray:
        center, scale, shape, mean, std = self.at(index)
        z = (temperature - center) / scale
        return (z + shape * (np.hypot(z, 1) - 1) - mean) / std

    def inverse(self, anomaly: np.ndarray, index: pd.DatetimeIndex) -> np.ndarray:
        center, scale, shape, mean, std = self.at(index)
        v = mean + std * anomaly + shape
        denom = 1.0 - shape * shape
        return center + scale * ((v - shape * np.sqrt(v * v + denom)) / denom)


@dataclass(frozen=True)
class Climatology:
    mean: np.ndarray
    std: np.ndarray
    dewpoint: DewpointTransform

    @classmethod
    def from_anomalies(
        cls,
        z: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        index: pd.DatetimeIndex,
        dewpoint_column: int,
    ) -> tuple["Climatology", np.ndarray]:
        col = dewpoint_column
        td = DewpointTransform.fit(
            z[:, col], mean[:, :, col : col + 1], std[:, :, col : col + 1], index
        )
        temperature = lookup(td.center, index).ravel() + lookup(td.scale, index).ravel() * z[:, col]
        transformed = z.copy()
        transformed[:, col] = td.forward(temperature, index)
        return cls(mean, std, td), transformed

    def dewpoint_bound(
        self, temperature_anomaly: np.ndarray, index: pd.DatetimeIndex
    ) -> np.ndarray:
        temperature = (
            lookup(self.mean[:, :, :1], index).ravel()
            + lookup(self.std[:, :, :1], index).ravel() * temperature_anomaly
        )
        return self.dewpoint.forward(temperature, index)
