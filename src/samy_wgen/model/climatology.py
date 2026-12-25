"""Circular local-time climatology and reversible seasonal marginal transforms.

Both air temperature and dewpoint are mapped from their linearly standardized
anomalies onto a unit normal latent scale through an empirical probability
integral transform (PIT).  This replaces the earlier hyperbolic dewpoint map,
whose ``s = +0.5`` dry tail amplified every latent sigma by a factor of two in
the inverse direction, and the plain linear temperature standardization, which
cannot represent seasonal skew.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.special import ndtr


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


# Marginal transform design (``pit_doy_hr_cap``): 23 normal nodes spanning
# +-2.75 sigma, day x hour estimation, and a bounded tail slope of at most
# 1.25 linear-sigma per latent-sigma.
PIT_NODES = 23
PIT_RANGE = 2.75
PIT_TAIL_SLOPE_CAP = 1.25
PIT_POSITIONS = np.linspace(-PIT_RANGE, PIT_RANGE, PIT_NODES)
PIT_FRACTIONS = ndtr(PIT_POSITIONS)
_PIT_MIN_COUNT = 20


@dataclass(frozen=True)
class QuantileTransform:
    """Reversible empirical-quantile to normal marginal transform.

    ``nodes[d, s, k]`` stores the empirical quantile of the linear anomaly at
    calendar day ``d`` and local slot ``s`` corresponding to the normal position
    ``PIT_POSITIONS[k]``.  ``slopes[d, s]`` holds the low and high tail slopes in
    linear-sigma per latent-sigma, used for unbounded linear extrapolation
    beyond the outermost nodes.
    """

    nodes: np.ndarray  # (365, S, K)
    slopes: np.ndarray  # (365, S, 2)

    @classmethod
    def fit(cls, z: np.ndarray, index: pd.DatetimeIndex, slots: int) -> "QuantileTransform":
        """Estimate smoothed seasonal quantiles with a bounded tail slope."""
        z = np.asarray(z, dtype=float)
        day, leap = calendar(index)
        hour = index.hour.to_numpy() if slots == 24 else np.zeros(len(index), dtype=int)
        years = index.year.to_numpy()
        y0 = years.min()
        n_years = years.max() - y0 + 1
        keep = ~leap & np.isfinite(z)
        grid = np.full((n_years, 365, slots), np.nan)
        grid[years[keep] - y0, day[keep], hour[keep]] = z[keep]

        nodes = np.empty((365, slots, PIT_NODES))
        day_window = (np.arange(365)[:, None] + np.arange(-15, 16)) % 365
        for s in range(slots):
            hours = [s] if slots == 1 else [(s - 1) % 24, s, (s + 1) % 24]
            column = np.moveaxis(grid[:, :, hours], 0, 1).reshape(365, -1)  # (365, ny*nh)
            pooled = np.sort(column[day_window].reshape(365, -1), axis=1)
            count = (~np.isnan(pooled)).sum(1)
            if (count < _PIT_MIN_COUNT).any():
                raise ValueError("Insufficient observations for marginal transform")
            position = PIT_FRACTIONS * (count[:, None] - 1)
            lower = np.floor(position).astype(int)
            lo = np.take_along_axis(pooled, lower, axis=1)
            hi = np.take_along_axis(pooled, lower + 1, axis=1)
            fraction = position - lower
            nodes[:, s, :] = lo + fraction * (hi - lo)
            for _ in range(2):
                nodes[:, s, :] = uniform_filter1d(nodes[:, s, :], 31, axis=0, mode="wrap")

        # Guarantee strict monotonicity along the node axis with a negligible ramp.
        nodes = np.maximum.accumulate(nodes, axis=-1)
        nodes += 1e-12 * (np.arange(PIT_NODES) - PIT_NODES / 2)

        # Empirical slope over the outer three node intervals, bounded above.
        slopes = np.empty((365, slots, 2))
        slopes[..., 0] = (nodes[..., 2] - nodes[..., 0]) / (PIT_POSITIONS[2] - PIT_POSITIONS[0])
        slopes[..., 1] = (nodes[..., -1] - nodes[..., -3]) / (PIT_POSITIONS[-1] - PIT_POSITIONS[-3])
        slopes = np.clip(slopes, 1e-3, PIT_TAIL_SLOPE_CAP)
        return cls(nodes, slopes)

    def _at(self, index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
        day, leap = calendar(index)
        slots = self.nodes.shape[1]
        hour = index.hour.to_numpy() if slots == 24 else np.zeros(len(index), dtype=int)
        nodes = self.nodes[day, hour]
        slopes = self.slopes[day, hour]
        if leap.any():
            nodes[leap] = (self.nodes[58, hour[leap]] + self.nodes[59, hour[leap]]) / 2
            slopes[leap] = (self.slopes[58, hour[leap]] + self.slopes[59, hour[leap]]) / 2
        return nodes, slopes

    def _map(self, z: np.ndarray, index: pd.DatetimeIndex, inverse: bool) -> np.ndarray:
        nodes, slopes = self._at(index)
        z = np.asarray(z, dtype=float)
        out = np.empty(len(z), dtype=float)
        if not inverse:
            below = z < nodes[:, 0]
            above = z > nodes[:, -1]
            out[below] = PIT_POSITIONS[0] + (z[below] - nodes[below, 0]) / slopes[below, 0]
            out[above] = PIT_POSITIONS[-1] + (z[above] - nodes[above, -1]) / slopes[above, 1]
            inside = ~(below | above)
            z_in = z[inside]
            node_in = nodes[inside]
            idx = np.clip((node_in >= z_in[:, None]).argmax(1), 1, PIT_NODES - 1)
            lo = np.take_along_axis(node_in, (idx - 1)[:, None], 1).ravel()
            hi = np.take_along_axis(node_in, idx[:, None], 1).ravel()
            fraction = (z_in - lo) / (hi - lo)
            out[inside] = PIT_POSITIONS[idx - 1] + fraction * (
                PIT_POSITIONS[idx] - PIT_POSITIONS[idx - 1]
            )
        else:
            below = z < PIT_POSITIONS[0]
            above = z > PIT_POSITIONS[-1]
            out[below] = nodes[below, 0] + slopes[below, 0] * (z[below] - PIT_POSITIONS[0])
            out[above] = nodes[above, -1] + slopes[above, 1] * (z[above] - PIT_POSITIONS[-1])
            inside = ~(below | above)
            u_in = z[inside]
            idx = np.clip(np.searchsorted(PIT_POSITIONS, u_in, side="left"), 1, PIT_NODES - 1)
            fraction = (u_in - PIT_POSITIONS[idx - 1]) / (
                PIT_POSITIONS[idx] - PIT_POSITIONS[idx - 1]
            )
            node_in = nodes[inside]
            lo = np.take_along_axis(node_in, (idx - 1)[:, None], 1).ravel()
            hi = np.take_along_axis(node_in, idx[:, None], 1).ravel()
            out[inside] = lo + fraction * (hi - lo)
        return out

    def forward(self, z: np.ndarray, index: pd.DatetimeIndex) -> np.ndarray:
        """Map linear standardized anomalies to unit-normal latent values."""
        return self._map(z, index, inverse=False)

    def inverse(self, u: np.ndarray, index: pd.DatetimeIndex) -> np.ndarray:
        """Map unit-normal latent values back to linear standardized anomalies."""
        return self._map(u, index, inverse=True)


def pit_forward_scalar(z: float, nodes: np.ndarray, slopes: np.ndarray) -> float:
    """Single-row linear anomaly to latent value from a precomputed table row."""
    if z < nodes[0]:
        return PIT_POSITIONS[0] + (z - nodes[0]) / slopes[0]
    if z > nodes[-1]:
        return PIT_POSITIONS[-1] + (z - nodes[-1]) / slopes[1]
    return float(np.interp(z, nodes, PIT_POSITIONS))


def pit_inverse_scalar(u: float, nodes: np.ndarray, slopes: np.ndarray) -> float:
    """Single-row latent value to linear anomaly from a precomputed table row."""
    if u < PIT_POSITIONS[0]:
        return nodes[0] + slopes[0] * (u - PIT_POSITIONS[0])
    if u > PIT_POSITIONS[-1]:
        return nodes[-1] + slopes[1] * (u - PIT_POSITIONS[-1])
    return float(np.interp(u, PIT_POSITIONS, nodes))


@dataclass(frozen=True)
class Climatology:
    mean: np.ndarray
    std: np.ndarray
    temperature: QuantileTransform
    dewpoint: QuantileTransform
    dewpoint_column: int

    @classmethod
    def from_anomalies(
        cls,
        z: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        index: pd.DatetimeIndex,
        dewpoint_column: int,
    ) -> tuple["Climatology", np.ndarray]:
        """Fit temperature and dewpoint marginal transforms and apply both."""
        slots = mean.shape[1]
        temperature = QuantileTransform.fit(z[:, 0], index, slots)
        dewpoint = QuantileTransform.fit(z[:, dewpoint_column], index, slots)
        transformed = z.copy()
        transformed[:, 0] = temperature.forward(z[:, 0], index)
        transformed[:, dewpoint_column] = dewpoint.forward(z[:, dewpoint_column], index)
        return cls(mean, std, temperature, dewpoint, dewpoint_column), transformed

    def dewpoint_bound(
        self, temperature_latent: np.ndarray, index: pd.DatetimeIndex
    ) -> np.ndarray:
        """Latent dewpoint anomaly at saturation (Td = T) for this layer.

        The temperature latent value is inverse-transformed back to a physical
        temperature, reinterpreted as the dewpoint temperature, and then
        forward-transformed through the dewpoint marginal.
        """
        col = self.dewpoint_column
        z_t = self.temperature.inverse(temperature_latent, index)
        temperature = (
            lookup(self.mean[:, :, :1], index).ravel()
            + lookup(self.std[:, :, :1], index).ravel() * z_t
        )
        z_td = (
            temperature - lookup(self.mean[:, :, col : col + 1], index).ravel()
        ) / lookup(self.std[:, :, col : col + 1], index).ravel()
        return self.dewpoint.forward(z_td, index)


@dataclass(frozen=True)
class DewpointNorm:
    """Seasonal statistics that re-standardise the simulated dewpoint latent.

    The daily and hourly regressions drift the dewpoint latent away from the
    unit-normal target established by the C1 marginal transform.  Standardising
    the model output cell by cell, ``(z - mu) / sigma``, restores zero mean and
    unit variance per seasonal cell.  ``sigma`` is floored at one so that only
    over-dispersed cells are scaled down and under-dispersed cells are left
    untouched (asymmetric), which avoids creating new extremes.
    """

    daily_mu: np.ndarray  # (365,) seasonal daily mean
    daily_sigma: np.ndarray  # (365,) seasonal daily scale, >= 1
    hourly_mu: np.ndarray  # (365, 24) seasonal diurnal mean
    hourly_sigma: np.ndarray  # (365, 24) seasonal diurnal scale, >= 1

    def standardize_daily(self, z: np.ndarray, day: np.ndarray) -> np.ndarray:
        return (z - self.daily_mu[day]) / self.daily_sigma[day]

    def standardize_hourly(
        self, z: np.ndarray, day: np.ndarray, hour: np.ndarray
    ) -> np.ndarray:
        return (z - self.hourly_mu[day, hour]) / self.hourly_sigma[day, hour]
