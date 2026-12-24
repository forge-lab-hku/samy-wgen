"""Fit-time latent-state quality checks recorded into model diagnostics.

The generator draws weather in a unit-normal latent space.  These helpers
summarise, per meteorological season, the simulated latent spread and
``max |z|`` for temperature and dewpoint, and count the hours whose decoded
physical values fall outside the training seasonal extremes.
"""

import numpy as np
import pandas as pd

from .climatology import lookup

SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
LATENT_ALARM = 6.0


def _masks(index: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    month = index.month.to_numpy()
    return {name: np.isin(month, months) for name, months in SEASONS.items()}


def latent_stats(z: np.ndarray, index: pd.DatetimeIndex) -> tuple[dict, list[str]]:
    """Per-season latent standard deviation, daily-mean spread and max |z|."""
    masks = _masks(index)
    daily = z.reshape(-1, 24, z.shape[1]).mean(1)
    daily_masks = _masks(index[::24])
    stats = {}
    alarms = []
    for name in SEASONS:
        m = masks[name]
        dm = daily_masks[name]
        stats[name] = {
            "temp": dict(
                std=float(np.nanstd(z[m, 0])),
                daily_std=float(np.nanstd(daily[dm, 0])),
                max_abs=float(np.nanmax(np.abs(z[m, 0]))),
            ),
            "dewpoint": dict(
                std=float(np.nanstd(z[m, 3])),
                daily_std=float(np.nanstd(daily[dm, 3])),
                max_abs=float(np.nanmax(np.abs(z[m, 3]))),
            ),
        }
        for label in ("temp", "dewpoint"):
            if stats[name][label]["max_abs"] > LATENT_ALARM:
                alarms.append(f"{name}_{label}")
    return stats, alarms


def quantile_exceedance(
    temperature: np.ndarray,
    dewpoint: np.ndarray,
    observations: pd.DataFrame,
    index: pd.DatetimeIndex,
) -> dict:
    """Hours beyond the training seasonal extremes for temperature and dewpoint."""
    masks = _masks(index)
    obs_month = observations.index.month.to_numpy()
    obs_t = observations["temp"].to_numpy(dtype=float)
    obs_td = observations["dewpoint"].to_numpy(dtype=float)
    out = {}
    for name, months in SEASONS.items():
        om = np.isin(obs_month, months)
        m = masks[name]
        out[name] = dict(
            temp_above=int((temperature[m] > np.nanmax(obs_t[om])).sum()),
            temp_below=int((temperature[m] < np.nanmin(obs_t[om])).sum()),
            dewpoint_above=int((dewpoint[m] > np.nanmax(obs_td[om])).sum()),
            dewpoint_below=int((dewpoint[m] < np.nanmin(obs_td[om])).sum()),
        )
    return out


def qa_report(climate, z: np.ndarray, index: pd.DatetimeIndex, observations: pd.DataFrame) -> dict:
    """Decode the calibration replay and summarise latent and physical health."""
    mu = lookup(climate.mean, index)
    sd = lookup(climate.std, index)
    temperature = mu[:, 0] + sd[:, 0] * climate.temperature.inverse(z[:, 0], index)
    dewpoint = mu[:, 3] + sd[:, 3] * climate.dewpoint.inverse(z[:, 3], index)
    stats, alarms = latent_stats(z, index)
    return dict(
        latent=stats,
        latent_alarms=alarms,
        exceedance=quantile_exceedance(temperature, dewpoint, observations, index),
    )
