"""Weather generation invariants on synthetic observations without external data."""

import numpy as np
import pandas as pd
import pytest

from samy_wgen.model import Site, fit_weather
from samy_wgen.model.climatology import DewpointNorm, QuantileTransform, lookup
from samy_wgen.model.hourly import _hourly_coefficients, _hourly_stability, daily_drivers
from samy_wgen.model.observations import _screen, hourly_index, prepare_observations
from samy_wgen.model.regimes import Regimes, _segments
from samy_wgen.pipeline.weather_model import load_model, save_model
from samy_wgen.utils.solar_latent import solar_geometry

SITE = Site(25.76, -80.19, 2, 17)


def test_dewpoint_norm_standardizes_daily_and_hourly():
    norm = DewpointNorm(
        np.array([0.0, 1.0]),
        np.array([1.0, 2.0]),
        np.zeros((2, 2)),
        np.ones((2, 2)),
    )
    z = np.array([0.0, 1.0, 2.0, 3.0])
    day = np.array([0, 1, 0, 1])
    # day 0: mu=0 sigma=1 -> unchanged; day 1: mu=1 sigma=2 -> (z-1)/2
    np.testing.assert_allclose(norm.standardize_daily(z, day), [0.0, 0.0, 2.0, 1.0])
    hour = np.array([0, 1, 0, 1])
    np.testing.assert_allclose(norm.standardize_hourly(z, day, hour), z)


def test_lookup_interpolates_leap_day_and_transform_roundtrip():
    index = pd.date_range("2024-02-28", periods=72, freq="h")
    center = np.zeros((365, 24, 1))
    center[59] = 4
    np.testing.assert_array_equal(lookup(center, index)[24:48], np.full((24, 1), 2))
    # A strictly monotone hand-built transform must roundtrip exactly across the
    # leap-day boundary and stay monotone in its input.
    nodes = np.empty((365, 24, 23))
    nodes[:] = np.linspace(-3, 3, 23) + 0.05 * (np.arange(365) / 365)[:, None, None]
    slopes = np.ones((365, 24, 2))
    transform = QuantileTransform(nodes, slopes)
    values = np.linspace(-4, 4, len(index))
    encoded = transform.forward(values, index)
    np.testing.assert_allclose(transform.inverse(encoded, index), values, atol=1e-10)
    assert (encoded[1:] > encoded[:-1]).all()


def test_preparation_rejects_missing_rows_and_wrong_pressure_units():
    ix = hourly_index(2021, 2021, 0)
    df = pd.DataFrame(
        1.0, index=ix, columns=["temp", "dewpoint", "pressure", "wind_speed", "GHI", "DNI", "DHI"]
    )
    with pytest.raises(ValueError, match="complete hourly"):
        prepare_observations(df.drop(ix[42]), SITE, 6)
    df["pressure"] = 101325
    with pytest.raises(ValueError, match="sea-level"):
        prepare_observations(df, SITE, 6)


def test_gap_filling_leaves_long_and_boundary_gaps_missing():
    frame = pd.DataFrame(
        {
            "temp": [np.nan, 2, np.nan, 4, np.nan, np.nan, 7, np.nan],
            "pressure": 1010,
            "wind_speed": 2,
            "dewpoint": 0,
        }
    )
    np.testing.assert_allclose(
        _screen(frame, 1)[:, 0], [np.nan, 2, 3, 4, np.nan, np.nan, 7, np.nan]
    )
    assert np.isnan(frame.temp.iloc[2])


def test_temperature_segments_and_daily_drivers_respect_missing_days():
    x = np.r_[np.ones(5), np.nan, np.ones(3), np.nan, np.ones(7)]
    assert _segments(x) == [slice(0, 5), slice(10, 17)]
    drivers = daily_drivers(np.array([[np.nan] * 5, [1.0] * 5]))
    assert np.isnan(drivers[24:29]).all()
    np.testing.assert_array_equal(drivers[29:, :5], np.ones((19, 5)))


def test_temperature_regimes_use_column_stochastic_transitions():
    fit = Regimes.from_parameters(np.arange(8) / 10, 2)
    np.testing.assert_allclose(fit.transition.sum(axis=0), 1)
    np.testing.assert_allclose(fit.transition @ fit.stationary, fit.stationary)


def test_periodic_dewpoint_lag_and_stability_use_same_hourly_matrices():
    beta = np.zeros((1, 24, 6))
    beta[0, 4, 3] = 0.9
    beta[0, 22, 3] = 0.12
    expanded = _hourly_coefficients(beta)
    assert expanded[0, 6, 4, 3] == pytest.approx(1.02)
    assert expanded[0, 18, 4, 3] == pytest.approx(0.78)
    rho, second, product = _hourly_stability(beta, np.zeros((1, 24), bool), np.ones((1, 1)))
    assert rho == pytest.approx(1.02)
    assert product == pytest.approx(expanded[0, :, 4, 3].prod())
    assert second == pytest.approx(product**2)


def _observations():
    ix = hourly_index(1991, 1996, 0)
    rng = np.random.default_rng(73)
    cos, normal, toa = solar_geometry(ix, SITE.latitude, SITE.longitude)
    weather = pd.DataFrame(index=ix)
    anomaly = np.zeros(len(ix) // 24)
    for i in range(1, len(anomaly)):
        anomaly[i] = 0.72 * anomaly[i - 1] + rng.normal()
    weather["temp"] = (
        22 + 5 * np.sin(ix.dayofyear / 58) + 5 * cos + anomaly.repeat(24) + rng.normal(size=len(ix))
    )
    weather["dewpoint"] = weather.temp - rng.uniform(2, 9, len(ix))
    weather["pressure"] = 1010 + rng.normal(size=len(ix))
    weather["wind_speed"] = rng.uniform(0, 5, len(ix))
    kt = rng.uniform(0.15, 0.85, len(ix))
    weather["GHI"] = toa * kt
    weather["DNI"] = np.where(cos > 0, normal * kt * rng.uniform(0.2, 0.9, len(ix)), 0)
    weather["DHI"] = weather.GHI - weather.DNI * cos
    return weather


@pytest.mark.slow
def test_fit_and_reload_from_hourly_observations(tmp_path):
    model = fit_weather(_observations(), SITE)
    norm = model.dynamics.dewpoint_norm
    assert norm is not None
    assert norm.daily_mu.shape == (365,) and norm.daily_sigma.shape == (365,)
    assert norm.hourly_mu.shape == (365, 24) and norm.hourly_sigma.shape == (365, 24)
    # Default "hourly" mode leaves the daily driver untouched (identity stats).
    np.testing.assert_allclose(norm.daily_mu, 0.0)
    np.testing.assert_allclose(norm.daily_sigma, 1.0)
    assert (norm.hourly_sigma >= 1.0 - 1e-9).all()  # asymmetric: only scale down
    path = tmp_path / "model.npz"
    save_model(path, model)
    restored, reference = load_model(path)
    assert reference is None
    np.testing.assert_array_equal(restored.dynamics.dewpoint_norm.daily_mu, norm.daily_mu)
    np.testing.assert_array_equal(restored.dynamics.dewpoint_norm.hourly_sigma, norm.hourly_sigma)
    first = model.generate(2024, 2024, seed=42)
    pd.testing.assert_frame_equal(first, restored.generate(2024, 2024, seed=42))
    assert not first.equals(restored.generate(2024, 2024, seed=43))
    assert first.shape == (8784, 9)
    assert (first.dewpoint <= first.temp).all()
    assert (first.wind_speed >= 0).all()
    cos = solar_geometry(first.index, SITE.latitude, SITE.longitude)[0]
    np.testing.assert_allclose(first.GHI, first.DHI + first.DNI * cos, atol=1e-10)


@pytest.mark.slow
def test_qa_report_is_gated_by_debug_flag():
    observations = _observations()
    plain = fit_weather(observations, SITE)
    assert plain.diagnostics["qa"] is None
    detailed = fit_weather(observations, SITE, debug=True)
    qa = detailed.diagnostics["qa"]
    assert set(qa) == {"latent", "latent_alarms", "exceedance"}
    assert 0.8 < qa["latent"]["DJF"]["temp"]["std"] < 1.2
    assert 0.8 < qa["latent"]["DJF"]["dewpoint"]["std"] < 1.2
    assert isinstance(qa["latent_alarms"], list)
    assert set(qa["exceedance"]["DJF"]) == {
        "temp_above",
        "temp_below",
        "dewpoint_above",
        "dewpoint_below",
    }


def test_model_schema_checked_before_loading_parameters(tmp_path):
    path = tmp_path / "unknown.npz"
    np.savez(path, metadata='{"format":"multiscale-weather","schema":999}')
    with pytest.raises(ValueError, match="Unsupported weather model"):
        load_model(path)


def test_legacy_schema_1_archive_is_rejected(tmp_path):
    path = tmp_path / "legacy.npz"
    np.savez(path, metadata='{"format":"multiscale-weather","schema":1}')
    with pytest.raises(ValueError, match="Unsupported weather model"):
        load_model(path)


def test_pre_norm_schema_2_archive_is_rejected(tmp_path):
    path = tmp_path / "schema2.npz"
    np.savez(path, metadata='{"format":"multiscale-weather","schema":2}')
    with pytest.raises(ValueError, match="Unsupported weather model"):
        load_model(path)
