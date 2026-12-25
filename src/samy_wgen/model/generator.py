"""Fit once per site and draw independent, continuous stationary weather paths."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, ndtri

from samy_wgen.utils.calculate_weather_var import calc_RH_from_dewpoint
from samy_wgen.utils.pressure import station_pressure_pa
from samy_wgen.utils.solar_latent import _solve_shift, solar_geometry

from .climatology import Climatology, DewpointNorm, lookup
from .config import DEFAULTS
from .daily import fit_daily, simulate_daily
from .dewpoint_norm import estimate_dewpoint_norm
from .diagnostics import qa_report
from .hourly import fit_hourly, simulate_hourly
from .observations import Site, hourly_index, prepare_observations
from .regimes import Regimes, fit_regimes
from .regression import Regression

WEATHER_COLUMNS = (
    "temp",
    "relative_humidity",
    "dewpoint",
    "specific_humidity",
    "wind_speed",
    "pressure",
    "GHI",
    "DNI",
    "DHI",
)


def _solar_shifts(
    raw: np.ndarray, geometry: tuple[np.ndarray, ...], months: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Match monthly mean horizontal and direct-normal radiation on the training calendar."""
    cos, normal, toa = geometry
    shifts = []
    for m, (ghi, dni) in enumerate(targets, 1):
        mask = (months == m) & (cos > 0)
        hours = int((months == m).sum())
        kt = _solve_shift(raw[mask, 4], toa[mask], ghi * hours)
        capacity = normal[mask] * expit(raw[mask, 4] + kt)
        beam = _solve_shift(raw[mask, 5], capacity, dni * hours)
        shifts.append([kt, beam])
    return np.array(shifts)


@dataclass(frozen=True)
class Dynamics:
    site: Site
    daily_climate: Climatology
    hourly_climate: Climatology
    regimes: Regimes
    daily: Regression
    hourly: Regression
    dewpoint_norm: DewpointNorm | None = None

    def simulate(
        self, index: pd.DatetimeIndex, seed: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
        """Include one warm-up year and separate reproducible streams for each draw."""
        year = index[0].year
        full = pd.date_range(index[0] - pd.DateOffset(years=1), index[-1], freq="h")
        n = len(index)
        mu, sd = lookup(self.hourly_climate.mean, full), lookup(self.hourly_climate.std, full)
        geometry = solar_geometry(full, self.site.latitude, self.site.longitude)
        streams = [np.random.default_rng([seed, self.site.stream_id, year, j]) for j in range(6)]
        states, daily = simulate_daily(
            self.regimes, self.daily, self.daily_climate, full[::24], streams, self.dewpoint_norm
        )
        draws = (
            streams[3].normal(size=(len(full), 6)),
            np.log1p(-streams[4].random(len(full))),
            streams[5].normal(size=(len(full), 2)) * np.sqrt(0.19),
        )
        z, wind = simulate_hourly(
            self.hourly,
            states,
            daily,
            mu,
            sd,
            geometry[0],
            draws,
            self.hourly_climate,
            full,
            self.dewpoint_norm,
        )
        raw = mu[-n:] + sd[-n:] * z[-n:]
        # Temperature and dewpoint are latent here; the linear columns 0 and 3
        # are stale and are decoded through the marginal transforms in `generate`.
        return raw, z[-n:], wind[-n:], tuple(x[-n:] for x in geometry)


@dataclass(frozen=True)
class FittedWeather:
    dynamics: Dynamics
    calm: np.ndarray
    solar_shifts: np.ndarray
    minute: int
    diagnostics: dict
    baseline: tuple[int, int]

    def generate(self, start: int, end: int, *, seed: int) -> pd.DataFrame:
        """Draw full calendar years in fixed local time. Pressure is sea-level hPa."""
        if not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        index = hourly_index(start, end, self.minute)
        raw, z, proposal, geometry = self.dynamics.simulate(index, seed)
        climate = self.dynamics.hourly_climate
        mu = lookup(climate.mean, index)
        sd = lookup(climate.std, index)
        t = mu[:, 0] + sd[:, 0] * climate.temperature.inverse(z[:, 0], index)
        p = raw[:, 1]
        wind = np.maximum(0, proposal)
        threshold = ndtri(lookup(self.calm, index).ravel().clip(0, 1))
        wind[z[:, 2] <= threshold] = 0
        td = mu[:, 3] + sd[:, 3] * climate.dewpoint.inverse(z[:, 3], index)
        if (td > t + 1e-6).any():
            raise ValueError("Generated dewpoint exceeds air temperature")
        td = np.minimum(t, td)
        rh = calc_RH_from_dewpoint(t, td)
        vapor = 611.2 * np.exp(17.67 * td / (243.5 + td))
        pressure = station_pressure_pa(100 * p, self.dynamics.site.elevation_m, "sea_level")
        q = 0.622 * vapor / (pressure - 0.378 * vapor)
        cos, normal, toa = geometry
        kt, beam = expit(raw[:, 4:] + self.solar_shifts[index.month.to_numpy() - 1]).T
        ghi = toa * kt
        dni = np.where(cos > 0, normal * kt * beam, 0.0)
        dhi = ghi - np.maximum(cos, 0) * dni
        values = np.column_stack([t, rh, td, q, wind, p, ghi, dni, dhi])
        if (
            not np.isfinite(values).all()
            or (p <= 0).any()
            or (q <= 0).any()
            or (q >= 1).any()
            or (rh <= 0).any()
            or (dhi < -1e-6).any()
        ):
            raise ValueError("Invalid hourly weather after decoding")
        return pd.DataFrame(values, index=index, columns=WEATHER_COLUMNS)


def fit_weather(
    observations: pd.DataFrame,
    site: Site,
    *,
    max_gap_hours: int = DEFAULTS.max_gap_hours,
    debug: bool = False,
    normalize_dewpoint: bool = True,
    dewpoint_norm_mode: str = "hourly",
) -> FittedWeather:
    """Fit training-only climatology, temperature regimes and daily/hourly regressions.

    With ``debug=True`` the calibration replay is summarised into
    ``diagnostics["qa"]`` (per-season latent spread, ``max |z|`` and physical
    quantile exceedance).  Otherwise ``qa`` is ``None`` and the extra work is
    skipped.

    ``normalize_dewpoint`` enables the seasonal re-standardisation of the
    simulated dewpoint latent (see :mod:`samy_wgen.model.dewpoint_norm`).
    ``dewpoint_norm_mode`` selects ``"hourly"`` (default: hourly latent only,
    leaving the daily driver and thus the temperature equations untouched) or
    ``"both"`` (also re-standardises the daily latent, at a small temperature
    accuracy cost).
    """
    data = prepare_observations(observations, site, max_gap_hours)
    index = observations.index
    days = index[::24]
    rng = np.random.default_rng([314159, site.stream_id, index[0].year])
    regimes, weights = fit_regimes(
        data.daily_anomalies[:, 0], days.month.to_numpy(), data.valid_hours, rng
    )
    daily, daily_info = fit_daily(data.daily, data.daily_anomalies, regimes, weights, days)
    hourly, hourly_info = fit_hourly(
        data.hourly,
        data.hourly_anomalies,
        data.daily_anomalies,
        regimes,
        weights,
        index,
        data.cos_zenith,
    )
    dewpoint_norm = (
        estimate_dewpoint_norm(
            site, regimes, daily, hourly, data.daily, data.hourly, index[0].minute,
            mode=dewpoint_norm_mode,
        )
        if normalize_dewpoint
        else None
    )
    dynamics = Dynamics(site, data.daily, data.hourly, regimes, daily, hourly, dewpoint_norm)
    raw, z, _, geometry = dynamics.simulate(index, seed=DEFAULTS.calibration_seed)
    shifts = _solar_shifts(raw, geometry, index.month.to_numpy(), data.solar_targets)
    return FittedWeather(
        dynamics,
        data.calm,
        shifts,
        index[0].minute,
        dict(
            daily=daily_info,
            hourly=hourly_info,
            qa=qa_report(data.hourly, z, index, observations) if debug else None,
            max_gap_hours=max_gap_hours,
            calibration_seed=DEFAULTS.calibration_seed,
        ),
        (index[0].year, index[-1].year),
    )
