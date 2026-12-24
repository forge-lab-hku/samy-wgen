"""Regression coverage for the default bounded solar workflow."""

import numpy as np
import pandas as pd
from scipy.special import logit

from samy_wgen.utils.solar_latent import (
    LATENT_COLUMNS,
    decode_solar,
    encode_solar,
    solar_geometry,
    solar_qa,
)


LAT, LON = 33.4484, -112.074


def _latent(index, kt=0.55, beam=0.6):
    return pd.DataFrame({LATENT_COLUMNS[0]: logit(kt),
                         LATENT_COLUMNS[1]: logit(beam)}, index=index)


def test_encode_decode_screens_invalid_hour_and_preserves_closure():
    index = pd.date_range("2025-06-01", periods=48, freq="h")
    solar = decode_solar(_latent(index), LAT, LON)
    encoded, screen = encode_solar(solar, LAT, LON)
    assert screen["training_solar_rejected_hours"] == 0
    restored = decode_solar(encoded, LAT, LON)
    np.testing.assert_allclose(restored.GHI, solar.GHI, atol=1e-8)
    assert solar_qa(restored, LAT, LON)["closure_gt1_hours"] == 0

    bad = solar.copy()
    noon = int(np.argmax(bad.GHI.to_numpy()))
    bad.iloc[noon, bad.columns.get_loc("GHI")] *= 2
    encoded_bad, bad_screen = encode_solar(bad, LAT, LON)
    assert bad_screen["training_solar_rejected_hours"] == 1
    assert encoded_bad.iloc[noon].isna().all()


def test_solar_geometry_uses_actual_longitude_and_fixed_lst():
    index = pd.date_range("2025-03-20", periods=24, freq="h")
    west, _, _ = solar_geometry(index, LAT, -112.074)
    east, _, _ = solar_geometry(index, LAT, -100.0)
    assert np.argmax(west) != np.argmax(east)
