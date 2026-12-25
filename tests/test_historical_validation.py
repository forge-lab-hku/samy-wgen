"""Offline checks for the compact historical benchmark."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from samy_wgen.model.generator import WEATHER_COLUMNS
from samy_wgen.utils.calculate_weather_var import calc_RH_from_dewpoint


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "validation/historical"))
    import run

    return run


def test_protocol_covers_both_windows_and_regime_fallback(runner):
    p = runner.P
    assert p["training"] == [1991, 2010]
    assert p["windows"] == {"development": [2011, 2020], "independent": [2021, 2024]}
    assert p["seed"] == 42
    assert len(set(p["default_cities"])) == 8
    assert len(set(p["cities"])) == 18
    assert {"Phoenix", "Niamey", "Madrid"} <= set(p["default_cities"]) < set(p["cities"])
    assert set(pd.read_csv(runner.CUTS).city) == set(p["cities"])


@pytest.fixture
def case():
    ix = pd.date_range("2024-02-26", periods=35 * 24, freq="h")
    t = 10 + np.sin(np.arange(len(ix)) / 15)
    obs = pd.DataFrame(dict(temp=t, dewpoint=t - 2, wind_speed=1.0, GHI=0.0), index=ix)
    weather = pd.DataFrame(0.0, index=ix, columns=WEATHER_COLUMNS)
    weather[obs.columns] = obs
    weather["relative_humidity"] = calc_RH_from_dewpoint(t, t - 2)
    weather["pressure"] = 1010.0
    weather["specific_humidity"] = 0.01
    site = SimpleNamespace(latitude=25.0, longitude=-80.0)
    cuts = SimpleNamespace(t90=10.0, td99=8.0)
    return weather, obs, site, cuts


def test_missing_temperature_masks_simulation_and_daily_minimum(runner, case):
    frame, obs, site, cuts = case
    obs.iloc[24, 0] = np.nan
    frame.iloc[24, 0] = 50
    result = runner.score(frame, obs, site, cuts)
    assert list(result) == runner.METRICS
    np.testing.assert_allclose(list(result.values()), 0, atol=1e-10)


def test_invalid_or_unaligned_weather_stops_scoring(runner, case):
    frame, obs, site, cuts = case
    with pytest.raises(ValueError, match="Unaligned"):
        runner.score(frame.iloc[1:], obs, site, cuts)
    frame.iloc[0, 2] = 50
    with pytest.raises(ValueError, match="Physical"):
        runner.score(frame, obs, site, cuts)
