"""Hourly weather regression with daily drivers and conditional dewpoint sampling."""

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtri_exp

from .climatology import Climatology, DewpointNorm, calendar, pit_forward_scalar, pit_inverse_scalar
from .regimes import Regimes
from .regression import Regression, consecutive_pairs, covariance, stability, truncated_regression


# Model columns are temperature, pressure, wind, dewpoint and two solar logits.
# Draw dewpoint immediately after temperature to enforce the saturation bound.
INNOVATION_ORDER = [0, 3, 1, 2, 4, 5]


def daily_drivers(daily: np.ndarray) -> np.ndarray:
    """Transition from yesterday over the first six local hours, then modulate by hour."""
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.minimum(1, (np.arange(24) + 1) / 6))
    previous = np.vstack([daily[0], daily[:-1]])
    u = daily[:, None, :] * ramp[None, :, None] + previous[:, None, :] * (1 - ramp[None, :, None])
    u[:, 5:] = daily[:, None, :]  # Avoid carrying missing values through zero weights.
    u = u.reshape(-1, 5)
    angle = 2 * np.pi * (np.arange(len(u)) % 24) / 24
    return np.column_stack([u, u * np.sin(angle[:, None]), u * np.cos(angle[:, None])])


def _td_lag_basis() -> np.ndarray:
    angle = 2.0 * np.pi * np.arange(24) / 24.0
    return np.column_stack((np.sin(angle), np.cos(angle)))


def _hourly_coefficients(hc: np.ndarray) -> np.ndarray:
    """Expand two Td-only rows into the 24 lag matrices, one for each local hour."""
    if hc.shape[1:] != (24, 6) or np.any(hc[:, 22:, [0, 1, 2, 4, 5]]):
        raise ValueError("Expected 22 base coefficients and two Td-only harmonic rows")
    hourly = np.repeat(hc[:, None, :22], 24, axis=1)
    hourly[:, :, 4, 3] += hc[:, 22:, 3] @ _td_lag_basis().T
    return hourly


def _hourly_stability(
    beta: np.ndarray, patterns: np.ndarray, transition: np.ndarray
) -> tuple[float, float, float]:
    """Use the same hour-specific lag matrices as the actual recursion."""
    day = _hourly_coefficients(beta)[:, :, 1:7].transpose(0, 1, 3, 2)
    night = day.copy()
    night[:, :, 4:] = 0.9 * np.eye(6)[4:]
    rho = max(float(np.max(np.abs(np.linalg.eigvals(a)))) for a in (day, night))
    second = radius = 0.0
    for pattern in patterns:
        a = np.eye(6)
        for h, dark in enumerate(pattern):
            a = (night if dark else day)[:, h] @ a
        stab = stability(a, transition)
        second = max(second, float(stab["second"]))
        radius = max(radius, float(np.max(stab["rho"])))
    return rho, second, radius


def fit_hourly(
    climate: Climatology,
    z: np.ndarray,
    daily: np.ndarray,
    regimes: Regimes,
    regime_weights: np.ndarray,
    ix: pd.DatetimeIndex,
    cos_zenith: np.ndarray,
) -> tuple[Regression, dict]:
    """Fit six equations with an additional diurnal harmonic on the dewpoint lag."""
    u = daily_drivers(daily)
    ii = consecutive_pairs(np.isfinite(z).all(1) & np.isfinite(u).all(1))
    lag = z[ii - 1].copy()
    # Previous pressure is measured relative to the previous daily pressure driver.
    lag[:, 1] -= u[ii - 1, 2]
    design = np.column_stack([np.ones(len(ii)), lag, u[ii]])

    y = z[ii]
    hours = ii % 24
    weights = regime_weights[ii // 24]
    td_design = np.column_stack((design, lag[:, 3:4] * _td_lag_basis()[hours]))

    upper = climate.dewpoint_bound(y[:, 0], ix[ii])

    betas, chols, audits = [], [], []
    for w in weights.T:
        cross = design.T * w
        b = np.linalg.solve(cross @ design, cross @ y)
        e = y - design @ b
        cross_td = td_design.T * w
        pilot = np.linalg.solve(cross_td @ td_design, cross_td @ y[:, 3])
        e[:, 3] = y[:, 3] - td_design @ pilot
        pooled = covariance(e, w)
        covs = []
        min_wh = np.inf
        for h in range(24):
            near = (hours - h + 1) % 24 <= 2
            wh = w[near]
            mass = float(wh.sum())
            min_wh = min(min_wh, mass)
            if mass < 10.0:
                covs.append(pooled)
            else:
                alpha = 100.0 / (100.0 + mass)
                covs.append((1.0 - alpha) * covariance(e[near], wh) + alpha * pooled)
        cov = np.array(covs)[:, INNOVATION_ORDER][:, :, INNOVATION_ORDER]
        L = np.linalg.cholesky(cov + np.eye(6) * 1e-9)
        off = e[:, 0] * L[hours, 1, 0] / L[hours, 0, 0]
        # Warm-start the augmented fit from the original constant-lag fit.
        b[:, 3], _ = truncated_regression(design, y[:, 3], upper, w, b[:, 3], L[hours, 1, 1], off)
        # Use updated pilot covariance and unchanged non-Td regressions.
        b = np.pad(b, ((0, 2), (0, 0)))
        b[:, 3], result = truncated_regression(
            td_design, y[:, 3], upper, w, b[:, 3], L[hours, 1, 1], off
        )
        betas.append(b)
        chols.append(L)
        audits.append(
            dict(
                td_fit=result,
                min_hour_mass=float(min_wh),
                min_eig=float(np.linalg.eigvalsh(cov).min()),
                max_cond=float(np.max(np.linalg.cond(cov))),
            )
        )

    beta = np.asarray(betas)
    chol = np.asarray(chols)

    shrink = 1.0
    patterns = np.unique((cos_zenith <= 0.0).reshape(-1, 24), axis=0)
    while True:
        rho, second, radius = _hourly_stability(beta, patterns, regimes.transition)
        if rho < 0.995 and second < 0.999 and radius < 1.0:
            break
        shrink *= 0.99
        if shrink < 0.7:
            raise ValueError(f"Unsafe hourly model even at shrink={shrink}")
        # Only the Td equation was changed. Scale its entire lag contribution,
        # including both harmonics, without damping the other five equations.
        beta[:, 1:7, 3] *= 0.99
        beta[:, 22:, 3] *= 0.99

    refit_applied = shrink < 1.0
    if refit_applied:
        free = np.r_[0, 7:22]
        fixed = np.r_[1:7, 22:24]
        for s, w in enumerate(weights.T):
            b = beta[s]
            L = chol[s, hours]
            t_resid = y[:, 0] - design @ b[:22, 0]
            offset = td_design[:, fixed] @ b[fixed, 3] + t_resid * L[:, 1, 0] / L[:, 0, 0]
            b[free, 3], audits[s]["td_fit"] = truncated_regression(
                design[:, free], y[:, 3], upper, w, b[free, 3], L[:, 1, 1], offset
            )

    health = dict(
        pairs=int(len(ii)),
        td_lag_harmonic=1,
        pilot_cov_refit=True,
        shrink_scope="Td_lags",
        shrink=float(shrink),
        refit_free=refit_applied,
        rho=float(rho),
        worst_pattern_second=float(second),
        worst_pattern_rho=float(radius),
        states=audits,
    )
    return Regression(beta, chol), health


def simulate_hourly(
    model: Regression,
    states: np.ndarray,
    daily: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    cos: np.ndarray,
    draws: tuple[np.ndarray, np.ndarray, np.ndarray],
    climate: Climatology,
    index: pd.DatetimeIndex,
    norm: DewpointNorm | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Use a bounded wind state and a solar proxy during darkness."""
    drivers = daily_drivers(daily)
    # Append the negative contribution of the lagged pressure driver.
    u = np.column_stack([drivers, np.r_[0.0, drivers[:-1, 2]]])
    hourly = _hourly_coefficients(model.coefficients)
    beta = np.concatenate([hourly, -hourly[:, :, 2:3]], axis=2)
    chol = model.cholesky
    n = len(mu)
    z = np.empty((n, 6), dtype=float)
    proposal = np.empty(n, dtype=float)
    prev = np.zeros(6, dtype=float)
    floor = -mu[:, 2] / sd[:, 2]
    noise, logu, proxy = draws

    temp_nodes, temp_slopes = climate.temperature._at(index)
    td_nodes, td_slopes = climate.dewpoint._at(index)
    mu0 = mu[:, 0]
    sd0 = sd[:, 0]
    mu2 = mu[:, 2]
    sd2 = sd[:, 2]
    mu3 = mu[:, 3]
    sd3 = sd[:, 3]
    dark = cos <= 0.0
    if norm is not None:
        day, _ = calendar(index)
        norm_mu = norm.hourly_mu[day, index.hour.to_numpy()]
        norm_sigma = norm.hourly_sigma[day, index.hour.to_numpy()]
        upper_stored = np.empty(n)
    else:
        upper_stored = None

    for i in range(n):
        s = int(states[i // 24])
        b = beta[s, i % 24]
        L = chol[s, i % 24]
        m = b[0] + prev @ b[1:7] + u[i] @ b[7:]
        e = noise[i].copy()
        z_t = pit_inverse_scalar(m[0] + L[0, 0] * e[0], temp_nodes[i], temp_slopes[i])
        t_phys = mu0[i] + sd0[i] * z_t
        upper = pit_forward_scalar((t_phys - mu3[i]) / sd3[i], td_nodes[i], td_slopes[i])
        bound = (upper - m[3] - L[1, 0] * e[0]) / L[1, 1]
        e[1] = min(float(ndtri_exp(logu[i] + log_ndtr(bound))), float(bound))
        zi = m
        zi[INNOVATION_ORDER] += L @ e
        if dark[i]:
            zi[4:] = 0.9 * prev[4:] + proxy[i]
        prop = mu2[i] + sd2[i] * zi[2]
        proposal[i] = prop
        if prop < 0.0:
            zi[2] = floor[i]
        if norm is not None:
            upper_stored[i] = upper
        z[i] = zi
        prev = zi

    if norm is not None:
        # Re-standardise at the output and clamp to the unit-normal saturation
        # bound.  Doing this after the recursion (instead of scaling the
        # truncation bound in-loop) leaves the temperature and the other
        # equations untouched: the dewpoint innovation ``e[1]`` couples back into
        # temperature through ``L[0, 1]`` only when the bound is changed in-loop.
        z[:, 3] = np.minimum((z[:, 3] - norm_mu) / norm_sigma, upper_stored)
    if not np.isfinite(z).all() or not np.isfinite(proposal).all():
        raise ValueError("Non-finite hourly weather state")
    return z, proposal
