"""Seasonal quantile changes for daily mean weather and diurnal range."""

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.optimize import isotonic_regression

from .climatology import calendar

GRID = np.arange(1, 200, dtype=float) / 200.0
DTR_MISMATCH = 1.8


def seasonal_grid(series: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
    """Compute circular 31-day quantiles for complete calendar years."""
    keep = ~calendar(dates)[1]
    day = (np.arange(365)[:, None] + np.arange(-15, 16)) % 365
    pools = series[keep].reshape(-1, 365).T[day].reshape(365, -1)
    pools.sort(axis=1)
    pos = GRID * (pools.shape[1] - 1)
    i = pos.astype(int)
    return pools[:, i] + (pos - i) * (pools[:, i + 1] - pools[:, i])


def transfer(name: str, ref: np.ndarray, hist: np.ndarray, future: np.ndarray) -> np.ndarray:
    """Blend multiplicative and additive changes for nonnegative variables."""
    delta = future - hist
    if name in ("temp", "pressure"):
        return ref + delta
    limit = {"wind": 9.0, "q": 2.0, "dtr": 9.0}[name]
    ratio = np.divide(future, hist, out=np.ones_like(hist), where=hist > 0)
    rel = np.divide(ref, hist, out=np.full_like(hist, limit), where=hist > 0)
    phase = np.pi * (np.clip(rel, 1, limit) - 1) / (limit - 1)
    gamma = (1.0 + np.cos(phase)) / 2.0
    full = np.maximum(0, gamma * ref * ratio.clip(0.01, 100) + (1 - gamma) * (ref + delta))
    if name != "dtr":
        return full

    # Dampen tail changes where grid cells and station diurnal ranges differ sharply.
    ref_med = np.maximum(np.median(ref, axis=1, keepdims=True), 1e-6)
    hist_med = np.maximum(np.median(hist, axis=1, keepdims=True), 1e-6)
    fut_med = np.maximum(np.median(future, axis=1, keepdims=True), 1e-6)
    mismatch = np.maximum(ref_med / hist_med, hist_med / ref_med)
    alpha = np.clip((mismatch - DTR_MISMATCH) / DTR_MISMATCH, 0, 1)
    alpha = 0.5 * (1.0 - np.cos(np.pi * alpha))
    damped = ref * np.clip(fut_med / hist_med, 0.7, 1.4)
    return (1 - alpha) * full + alpha * damped


def regularize(name: str, ref: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Smooth changes in rank and day, then restore monotonicity within each day."""
    delta = uniform_filter1d(raw - ref, 5, axis=1, mode="nearest")
    target = ref + uniform_filter1d(delta, 7, axis=0, mode="wrap")
    if name in ("wind", "q", "dtr"):
        target = np.maximum(target, 0.0)
    for i in np.flatnonzero((np.diff(target, axis=1) < 0).any(axis=1)):
        target[i] = isotonic_regression(target[i]).x
    return target


def ranks(
    ref: np.ndarray, dates: pd.DatetimeIndex, x: np.ndarray, grid: np.ndarray = GRID
) -> tuple[np.ndarray, np.ndarray]:
    """Map daily local values to empirical ranks on `grid` with midpoint tie handling."""
    day, leap = calendar(dates)
    day[leap] = 365
    rows = np.vstack([ref, ref[58:60].mean(0)])
    step = float(grid[1] - grid[0]) if len(grid) > 1 else 0.0
    rank = np.empty_like(x, dtype=float)
    for d, row in enumerate(rows):
        unique, first, count = np.unique(row, return_index=True, return_counts=True)
        mask = day == d
        if not mask.any():
            continue
        rank[mask] = np.interp(x[mask], unique, grid[first] + (count - 1) * (0.5 * step))
    return day, rank


def sample_curve(
    curve: np.ndarray, day: np.ndarray, rank: np.ndarray, grid: np.ndarray = GRID
) -> np.ndarray:
    """Interpolate a 365 x K seasonal curve at daily ranks."""
    rows = np.vstack([curve, curve[58:60].mean(0)])
    k = len(grid)
    g0, g1 = float(grid[0]), float(grid[-1])
    pos = np.clip((rank - g0) / max(g1 - g0, 1e-12) * (k - 1), 0.0, k - 1)
    i = np.minimum(pos.astype(int), k - 2)
    return rows[day, i] + (pos - i) * (rows[day, i + 1] - rows[day, i])
