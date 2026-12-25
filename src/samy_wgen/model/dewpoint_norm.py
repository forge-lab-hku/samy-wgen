"""Seasonal dewpoint-latent re-standardisation statistics.

The C1 marginal transform maps observed dewpoint onto a unit-normal latent, but
the daily and hourly regressions drift that latent away from unit variance when
simulated forward.  :func:`estimate_dewpoint_norm` measures the simulated
seasonal (and diurnal) mean and scale of the dewpoint latent on a stationary
calibration run.  Generation then re-standardises the model output cell by cell
with ``(z - mu) / sigma``, flooring ``sigma`` at one so that only over-dispersed
cells are scaled down and under-dispersed cells are left untouched (asymmetric).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

from samy_wgen.utils.solar_latent import solar_geometry

from .climatology import Climatology, DewpointNorm, calendar, lookup
from .config import DEFAULTS
from .daily import simulate_daily
from .hourly import simulate_hourly
from .observations import Site, hourly_index
from .regimes import Regimes
from .regression import Regression

NORM_YEARS = 40  # stationary calibration years for the seasonal statistics
SIGMA_FLOOR = 1.0  # asymmetric: only scale down over-dispersed cells


def _smooth(x: np.ndarray, window: int, axis: int) -> np.ndarray:
    return uniform_filter1d(x, window, axis=axis, mode="wrap")


def _daily_stats(latent: np.ndarray, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smooth per-day mean and scale (>= SIGMA_FLOOR)."""
    mu = _smooth(np.array([latent[day == d].mean() for d in range(365)]), 31, 0)
    sigma = _smooth(np.array([latent[day == d].std() for d in range(365)]), 31, 0)
    return mu, np.maximum(sigma, SIGMA_FLOOR)


def _hourly_stats(
    latent: np.ndarray, day: np.ndarray, hour: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth per-(day, hour) mean and scale (>= SIGMA_FLOOR)."""
    mu = np.empty((365, 24))
    sigma = np.empty((365, 24))
    for h in range(24):
        mask = hour == h
        for d in range(365):
            values = latent[(day == d) & mask]
            mu[d, h] = values.mean() if len(values) else 0.0
            sigma[d, h] = values.std() if len(values) > 1 else 1.0
    mu = _smooth(_smooth(mu, 31, 0), 3, 1)
    sigma = _smooth(_smooth(sigma, 31, 0), 3, 1)
    return mu, np.maximum(sigma, SIGMA_FLOOR)


def estimate_dewpoint_norm(
    site: Site,
    regimes: Regimes,
    daily: Regression,
    hourly: Regression,
    daily_climate: Climatology,
    hourly_climate: Climatology,
    minute: int,
    seed: int = DEFAULTS.calibration_seed,
    mode: str = "both",
) -> DewpointNorm:
    """Estimate the seasonal dewpoint-latent statistics on a stationary run.

    ``mode="both"`` normalises both the daily and the hourly latent, cascading
    the two stages exactly as they are applied at generation time.  ``mode=
    "hourly"`` leaves the daily latent untouched (identity daily statistics) and
    estimates the hourly statistics from the baseline daily driver, which avoids
    the daily driver coupling that perturbs the temperature equations.
    """
    index = hourly_index(1991, 1990 + NORM_YEARS, minute)
    full = pd.date_range(index[0] - pd.DateOffset(years=1), index[-1], freq="h")
    mu = lookup(hourly_climate.mean, full)
    sd = lookup(hourly_climate.std, full)
    geometry = solar_geometry(full, site.latitude, site.longitude)
    year = index[0].year
    streams = [np.random.default_rng([seed, site.stream_id, year, j]) for j in range(6)]

    states, daily_out = simulate_daily(regimes, daily, daily_climate, full[::24], streams)
    day_d, _ = calendar(full[::24])
    if mode == "both":
        daily_mu, daily_sigma = _daily_stats(daily_out[:, 1], day_d)
        daily_out = daily_out.copy()
        daily_out[:, 1] = (daily_out[:, 1] - daily_mu[day_d]) / daily_sigma[day_d]
    elif mode == "hourly":
        daily_mu, daily_sigma = np.zeros(365), np.ones(365)
    else:
        raise ValueError(f"Unknown dewpoint-norm mode: {mode}")

    draws = (
        streams[3].normal(size=(len(full), 6)),
        np.log1p(-streams[4].random(len(full))),
        streams[5].normal(size=(len(full), 2)) * np.sqrt(0.19),
    )
    z, _ = simulate_hourly(hourly, states, daily_out, mu, sd, geometry[0], draws, hourly_climate, full)
    day_h, _ = calendar(full)
    hourly_mu, hourly_sigma = _hourly_stats(z[:, 3], day_h, full.hour.to_numpy())

    return DewpointNorm(daily_mu, daily_sigma, hourly_mu, hourly_sigma)
