"""Bounded solar representation for fixed-local-standard-time weather series.

The two solar coordinates are logit clearness index and logit horizontal
beam share. Reconstructed components obey GHI = DHI + DNI*cos(zenith).
The geometry follows the calibrated ERA5/NSRDB input convention; its
extraterrestrial envelope is a modeling bound, not a universal observed cap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from samy_wgen.utils.solar_calibration import _cos_zenith
from samy_wgen.utils.time_utils import get_utc_offset


LATENT_COLUMNS = ("solar_kt_logit", "solar_beam_logit")
SOLAR_COLUMNS = ("GHI", "DNI", "DHI")


def solar_geometry(
    index: pd.DatetimeIndex, latitude: float, longitude: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cosine zenith, extraterrestrial normal, and horizontal W/m².

    The naive hourly index is fixed local standard time, as in the calibrated
    solar input. No daylight-saving adjustment is applied.
    """
    index = pd.DatetimeIndex(index)
    if index.tz is not None or index.hasnans or not index.is_monotonic_increasing:
        raise ValueError("Solar index must be ordered, timezone-naive fixed LST")
    offset = get_utc_offset(latitude=latitude, longitude=longitude)
    utc = pd.DatetimeIndex(index - pd.to_timedelta(offset, unit="h"), tz="UTC")
    cosz = _cos_zenith(latitude, longitude, utc)
    normal = 1361.0 * (1 + 0.033 * np.cos(2 * np.pi * utc.dayofyear.to_numpy() / 365))
    horizontal = normal * np.maximum(cosz, 0)
    return cosz, normal, horizontal


def encode_solar(
    frame: pd.DataFrame, latitude: float, longitude: float,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Screen historical solar and encode two bounded coordinates.

    Hours failing component closure, nonnegativity, or the chosen envelope
    become NaN and must be dropped from the joint weather fit. Endpoint clipping
    is only for the finite logit representation of otherwise valid 0/1 values.
    """
    if not set(SOLAR_COLUMNS).issubset(frame.columns):
        raise ValueError(f"Historical input requires {SOLAR_COLUMNS}")
    cosz, normal, horizontal = solar_geometry(frame.index, latitude, longitude)
    ghi, dni, dhi = (frame[name].to_numpy(dtype=float) for name in SOLAR_COLUMNS)
    daylight = cosz > 0
    closure = np.abs(ghi - dhi - dni * np.maximum(cosz, 0))
    valid = np.isfinite(ghi + dni + dhi) & (ghi >= 0) & (dni >= 0) & (dhi >= 0)
    valid &= closure <= 1
    valid &= np.where(daylight, ghi <= horizontal + 1, ghi <= 1)
    valid &= dni <= normal + 1
    beam = np.divide(dni * np.maximum(cosz, 0), ghi,
                     out=np.zeros_like(ghi), where=ghi > 1)
    valid &= (beam >= -0.01) & (beam <= 1.01)
    kt = np.divide(ghi, horizontal, out=np.zeros_like(ghi), where=daylight)
    eps = 1e-4
    encoded = pd.DataFrame({
        LATENT_COLUMNS[0]: np.where(daylight, logit(np.clip(kt, eps, 1 - eps)), 0.0),
        LATENT_COLUMNS[1]: np.where(daylight, logit(np.clip(beam, eps, 1 - eps)), 0.0),
    }, index=frame.index)
    encoded.loc[~valid, list(LATENT_COLUMNS)] = np.nan
    qa = {
        "loaded_hours": len(frame),
        "training_solar_valid_hours": int(valid.sum()),
        "training_solar_rejected_hours": int((~valid).sum()),
        "input_closure_gt1w_hours": int((closure > 1).sum()),
        "input_ghi_above_toa_gt1w_hours": int((ghi - horizontal > 1).sum()),
    }
    return encoded, qa


def decode_solar(
    latent: pd.DataFrame, latitude: float, longitude: float,
) -> pd.DataFrame:
    """Reconstruct nonnegative, bounded, exactly closing solar components."""
    if not set(LATENT_COLUMNS).issubset(latent.columns):
        raise ValueError(f"Latent input requires {LATENT_COLUMNS}")
    values = latent[list(LATENT_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Latent solar coordinates must be finite")
    cosz, normal, horizontal = solar_geometry(latent.index, latitude, longitude)
    kt = expit(values[:, 0])
    beam = expit(values[:, 1])
    ghi = horizontal * kt
    dni = np.where(cosz > 0, normal * kt * beam, 0.0)
    dhi = ghi - dni * np.maximum(cosz, 0)
    return pd.DataFrame({"GHI": ghi, "DNI": dni, "DHI": dhi}, index=latent.index)


def _solve_shift(logits: np.ndarray, weights: np.ndarray, target: float) -> float:
    """Solve a common logit shift for a physically feasible weighted sum."""
    capacity = float(weights.sum())
    if not np.isfinite(target) or target < 0 or target > capacity + 1e-6:
        raise ValueError(f"Solar target {target} outside 0..{capacity}")
    lo, hi = -50.0, 50.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if float(np.dot(weights, expit(logits + mid))) < target:
            lo = mid
        else:
            hi = mid
    shift = (lo + hi) / 2
    achieved = float(np.dot(weights, expit(logits + shift)))
    if abs(achieved - target) > max(1e-4, target * 1e-8):
        raise ValueError("Could not match feasible solar target")
    return shift


def solar_qa(frame: pd.DataFrame, latitude: float, longitude: float) -> dict[str, float | int]:
    """Measure serialized-series bounds, night values, and component closure."""
    cosz, normal, horizontal = solar_geometry(frame.index, latitude, longitude)
    ghi, dni, dhi = (frame[name].to_numpy(dtype=float) for name in SOLAR_COLUMNS)
    closure = np.abs(ghi - dhi - dni * np.maximum(cosz, 0))
    return {
        "nonfinite_hours": int((~np.isfinite(frame[list(SOLAR_COLUMNS)].to_numpy())).any(axis=1).sum()),
        "negative_hours": int((frame[list(SOLAR_COLUMNS)].to_numpy() < -1e-6).any(axis=1).sum()),
        "night_ghi_gt1_hours": int(((cosz <= 0) & (ghi > 1)).sum()),
        "ghi_above_toa_gt1_hours": int((ghi - horizontal > 1).sum()),
        "dni_above_toa_gt1_hours": int((dni - normal > 1).sum()),
        "closure_gt1_hours": int((closure > 1).sum()),
        "closure_max_w_m2": float(closure.max()),
    }
