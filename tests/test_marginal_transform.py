"""Marginal transform, dewpoint bound, and regime fallback invariants."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import skew

from samy_wgen.model.climatology import (
    PIT_TAIL_SLOPE_CAP,
    Climatology,
    QuantileTransform,
)
from samy_wgen.model.regimes import _single_regime


def _daily(start: int, end: int) -> pd.DatetimeIndex:
    return pd.date_range(f"{start}-01-01", f"{end}-12-31", freq="D")


def test_fit_roundtrip_and_monotone_across_leap_day():
    index = _daily(2003, 2005)  # spans the 2004 leap day
    rng = np.random.default_rng(0)
    z = rng.standard_normal(len(index))
    z[::7] += 3.0  # outliers beyond the outermost nodes
    transform = QuantileTransform.fit(z, index, slots=1)
    latent = transform.forward(z, index)
    np.testing.assert_allclose(transform.inverse(latent, index), z, atol=1e-10)
    assert (np.diff(transform.nodes, axis=-1) > 0).all()


def test_tail_slope_is_capped_and_positive():
    index = _daily(2001, 2010)
    rng = np.random.default_rng(1)
    z = np.abs(rng.standard_normal(len(index))) * 3.0  # heavy upper tail
    transform = QuantileTransform.fit(z, index, slots=1)
    assert transform.slopes.max() <= PIT_TAIL_SLOPE_CAP + 1e-9
    assert transform.slopes.min() >= 1e-3 - 1e-9


def test_pit_standardizes_and_reduces_seasonal_skew():
    index = _daily(2001, 2010)
    rng = np.random.default_rng(2)
    for sign in (-1.0, 1.0):
        z = sign * np.abs(rng.standard_normal(len(index)))
        z = (z - z.mean()) / z.std()
        transform = QuantileTransform.fit(z, index, slots=1)
        latent = transform.forward(z, index)
        assert abs(float(latent.std()) - 1.0) < 0.2
        assert abs(skew(latent)) < abs(skew(z))


def test_dewpoint_bound_is_monotone_and_recovers_temperature():
    index = _daily(2001, 2005)
    rng = np.random.default_rng(3)
    n = len(index)
    temperature = 20 + 8 * np.sin(2 * np.pi * np.arange(n) / 365) + rng.standard_normal(n) * 3
    dewpoint = temperature - rng.uniform(2, 10, n)
    z = np.column_stack([temperature - temperature.mean(), dewpoint - dewpoint.mean()])
    z = z / np.array([temperature.std(), dewpoint.std()])
    mean = np.zeros((365, 1, 2))
    std = np.ones((365, 1, 2))
    climate, _ = Climatology.from_anomalies(z, mean, std, index, dewpoint_column=1)
    probe = pd.DatetimeIndex([index[100]] * 400)  # fixed day, vary the latent temperature
    latent_t = np.linspace(-4, 4, 400)
    bound = climate.dewpoint_bound(latent_t, probe)
    assert (np.diff(bound) > 0).all()
    # Saturation means Td = T, so decoding the bound recovers the temperature anomaly.
    np.testing.assert_allclose(
        climate.dewpoint.inverse(bound, probe), climate.temperature.inverse(latent_t, probe), atol=1e-9
    )


def test_single_regime_fallback_recovers_ar1():
    rng = np.random.default_rng(4)
    x = np.zeros(500)
    for i in range(1, len(x)):
        x[i] = 0.6 * x[i - 1] + rng.standard_normal()
    fit, weights = _single_regime(x)
    assert fit.transition.shape == (1, 1)
    assert fit.stationary.shape == (1,)
    assert (weights == 1).all()
    assert abs(float(fit.persistence[0]) - 0.6) < 0.15
