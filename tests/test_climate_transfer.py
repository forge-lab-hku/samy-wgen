"""Checks for forcing, seasonal mapping, and hourly physical reconstruction."""

import numpy as np
import pandas as pd
import pytest

from samy_wgen.model import ClimateForcing, ClimateReference, Site
from samy_wgen.model.climate import _summaries
from samy_wgen.model.observations import hourly_index
from samy_wgen.model.quantiles import GRID, ranks, regularize, seasonal_grid, transfer
from samy_wgen.model.reconstruction import (
    _solve_dd_for_mean_q,
    clear_sky_dni_cap,
    smooth_midnight,
    solar_target,
)
from samy_wgen.utils.calculate_weather_var import calc_RH_from_dewpoint
from samy_wgen.utils.solar_latent import solar_geometry


def _forcing():
    dates = pd.date_range("2061-01-01", "2100-12-31", freq="D")
    months = pd.date_range("2061-01-01", "2100-12-01", freq="MS")
    t = np.where(dates.year < 2081, 293.15, 295.15)
    daily = pd.DataFrame(
        dict(tas=t, tasmax=t + 4, tasmin=t - 4, psl=101000.0, huss=0.009), index=dates
    )
    monthly = pd.DataFrame(dict(sfcWind=2.0, rsds=100.0), index=months)
    return daily, monthly


def test_missing_forcing_or_duplicate_period_is_rejected():
    daily, monthly = _forcing()
    with pytest.raises(ValueError, match="Incomplete"):
        ClimateForcing.from_cmip6(daily.iloc[:-1], monthly).window(2081, 2100, 2100)
    with pytest.raises(ValueError, match="unique"):
        ClimateForcing.from_cmip6(daily, pd.concat([monthly, monthly.tail(1)]))
    with pytest.raises(ValueError, match="huss"):
        ClimateForcing.from_cmip6(daily.drop(columns="huss"), monthly)


def test_daily_wind_can_fill_missing_monthly_wind_without_mixing_resolutions():
    daily, monthly = _forcing()
    daily["sfcWind"] = 5.0
    daily.iloc[0, daily.columns.get_loc("sfcWind")] = np.nan
    monthly.loc["2061-02-01", "sfcWind"] = np.nan
    fields = ClimateForcing.from_cmip6(daily, monthly).daily
    assert (fields.loc["2061-01", "wind"] == 2).all()
    assert (fields.loc["2061-02", "wind"] == 5).all()
    assert (fields.loc["2061-03", "wind"] == 2).all()


def test_rank_ties_leap_day_and_monotone_quantile_changes():
    ref = np.ones((365, len(GRID)))
    day, rank = ranks(ref, pd.DatetimeIndex(["2024-02-29"]), np.array([1.0]))
    assert day[0] == 365
    assert rank[0] == pytest.approx(0.5)
    raw = np.broadcast_to(GRID[::-1], ref.shape)
    result = regularize("wind", ref, raw)
    assert np.all(np.diff(result, axis=1) >= 0)
    np.testing.assert_allclose(result.mean(axis=1), 0.5)
    for name in ("wind", "dtr", "q", "temp", "pressure"):
        np.testing.assert_allclose(transfer(name, ref, ref, ref), ref)


def test_midnight_smoothing_preserves_each_days_mean_and_range():
    t = np.tile(np.sin(np.arange(24) * np.pi / 12), (3, 1))
    shifted = t + np.array([0, 3, 1])[:, None]
    smoothed = smooth_midnight(t, shifted)
    np.testing.assert_allclose(smoothed.mean(1), shifted.mean(1), atol=1e-12)
    np.testing.assert_allclose(np.ptp(smoothed, axis=1), np.ptp(shifted, axis=1))
    assert abs(smoothed[1, 0] - smoothed[0, -1]) < abs(shifted[1, 0] - shifted[0, -1])


def test_humidity_solver_reaches_feasible_daily_target():
    t = np.tile(np.linspace(15, 30, 24), (2, 1))
    p = np.full_like(t, 1010.0)
    target = np.array([6.0, 13.0])
    rh = _solve_dd_for_mean_q(t, t - 5, p, 0, target)
    e = 6.112 * np.exp(17.67 * t / (243.5 + t)) * rh / 100
    np.testing.assert_allclose((622 * e / (p - 0.378 * e)).mean(1), target, atol=1e-10)
    assert (rh <= 100).all()


def test_radiation_transfer_honors_both_limits():
    assert solar_target(120, 100, 150, 200) == pytest.approx(160)
    assert solar_target(120, 100, 50, 200) == pytest.approx(60)
    assert solar_target(0, 0, 0, 0) == 0
    with pytest.raises(ValueError):
        solar_target(100, 100, 250, 200)


def test_projection_uses_final_twenty_year_window_and_preserves_closure():
    site = Site(25.76, -80.19, 0, 3)
    ix = hourly_index(2100, 2100, 0)
    cos, normal, toa = solar_geometry(ix, site.latitude, site.longitude)
    t = 20 + 4 * np.sin(ix.hour.to_numpy() * np.pi / 12)
    vapor = 6.112 * np.exp(17.67 * (t - 6) / (243.5 + t - 6))
    weather = pd.DataFrame(
        dict(
            temp=t,
            relative_humidity=calc_RH_from_dewpoint(t, t - 6),
            dewpoint=t - 6,
            specific_humidity=0.622 * vapor / (1010 - 0.378 * vapor),
            pressure=1010.0,
            wind_speed=2.0,
            GHI=toa * 0.5,
            DNI=np.where(cos > 0, normal * 0.2, 0),
            DHI=toa * 0.3,
        ),
        index=ix,
    )
    grids = {k: seasonal_grid(x, ix[::24]) for k, x in _summaries(weather).items()}
    reference = ClimateReference(site, (2061, 2080), 0, grids, np.full(12, 350.0))
    output = reference.project(weather, ClimateForcing.from_cmip6(*_forcing()))
    np.testing.assert_allclose(output.temp, t + 2, atol=1e-9)
    np.testing.assert_allclose(output.GHI, output.DNI * cos + output.DHI, atol=1e-9)
    np.testing.assert_allclose(
        output.relative_humidity, calc_RH_from_dewpoint(output.temp, output.dewpoint)
    )
    assert (output.DNI <= clear_sky_dni_cap(cos, normal)).all()
    assert (output.dewpoint <= output.temp).all()
