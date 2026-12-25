"""Seasonal daily regression for dewpoint, pressure, log wind and clearness."""

import numpy as np
import pandas as pd
from scipy.special import log_ndtr, ndtri_exp

from .climatology import Climatology, DewpointNorm, annual_phase, calendar
from .regimes import Regimes
from .regression import Regression, consecutive_pairs, covariance, stability, truncated_regression


def _seasonal_daily_chol(
    residuals: np.ndarray,
    weights: np.ndarray,
    doy: np.ndarray,
    bandwidth_days: float = 30.0,
    shrink_mass: float = 50.0,
) -> tuple[np.ndarray, float, float]:
    """Circular Gaussian-smoothed seasonal 4x4 Cholesky factors (365, 4, 4), strictly PD."""
    pooled = covariance(residuals, weights)
    d_grid = np.arange(365, dtype=float)
    # Circular distance matrix (365, N)
    diff = np.abs(d_grid[:, None] - doy[None, :])
    cdist = np.minimum(diff, 365.0 - diff)
    kern = np.exp(-0.5 * (cdist / bandwidth_days) ** 2)

    chols = np.empty((365, 4, 4), dtype=float)
    min_eig = np.inf
    max_cond = 0.0
    for d in range(365):
        wd = weights * kern[d]
        mass = float(wd.sum())
        if mass < 10.0:
            cov = pooled
        else:
            alpha = shrink_mass / (shrink_mass + mass)
            cov = (1.0 - alpha) * covariance(residuals, wd) + alpha * pooled
        cov = cov + 1e-9 * np.eye(4)
        eigs = np.linalg.eigvalsh(cov)
        min_eig = min(min_eig, float(eigs.min()))
        max_cond = max(max_cond, float(eigs.max() / max(eigs.min(), 1e-15)))
        chols[d] = np.linalg.cholesky(cov)
    return chols, min_eig, max_cond


def fit_daily(
    climate: Climatology,
    dz: np.ndarray,
    regimes: Regimes,
    weights: np.ndarray,
    days: pd.DatetimeIndex,
) -> tuple[Regression, dict]:
    """Fit the four daily responses with annual modulation of temperature coupling."""
    ii = consecutive_pairs(np.isfinite(dz).all(1))
    d_ii = days[ii]
    angle = annual_phase(d_ii)
    doy_ii, _ = calendar(d_ii)
    temp = dz[ii, 0]
    upper = climate.dewpoint_bound(temp, d_ii)
    design = np.column_stack(
        [
            np.ones(len(ii)),
            dz[ii - 1, 1:],
            temp,
            dz[ii - 1, 0],
            temp * np.cos(angle),
            temp * np.sin(angle),
        ]
    )
    y = dz[ii, 1:]
    w = weights[ii]

    coefs, factors, audits = [], [], []
    for weight in w.T:
        cross = design.T * weight
        b = np.linalg.solve(cross @ design, cross @ y)
        e = y - design @ b
        L, min_eig, max_cond = _seasonal_daily_chol(e, weight, doy_ii)
        td_scale = L[doy_ii, 0, 0]
        b[:, 0], td_res = truncated_regression(design, y[:, 0], upper, weight, b[:, 0], td_scale)
        coefs.append(b)
        factors.append(L)
        audits.append(dict(td_fit=td_res, min_eig=min_eig, max_cond=max_cond))

    beta = np.asarray(coefs)
    factors_arr = np.asarray(factors)

    # Stability check across 12 evenly spaced DOYs (block lower-triangular exact spectral check)
    worst_rho = 0.0
    worst_second = 0.0
    for d_chk in np.linspace(0, 364, 12):
        th = 2.0 * np.pi * d_chk / 365.0
        cs, sn = np.cos(th), np.sin(th)
        g_eff = beta[:, 5].copy()
        j_eff = beta[:, 6].copy()
        g_eff = g_eff + beta[:, 7] * cs + beta[:, 8] * sn
        lag = np.zeros((len(beta), 5, 5))
        lag[:, 0, 0] = regimes.persistence
        lag[:, 1:, 0] = g_eff * regimes.persistence[:, None] + j_eff
        lag[:, 1:, 1:] = beta[:, 1:5].transpose(0, 2, 1)
        stab = stability(lag, regimes.transition)
        worst_rho = max(worst_rho, float(np.max(stab["rho"])))
        worst_second = max(worst_second, float(stab["second"]))

    health = dict(
        pairs=int(len(ii)),
        worst_rho=worst_rho,
        worst_second=worst_second,
        states=audits,
    )
    if max(worst_rho, worst_second) >= 1.0:
        raise ValueError(f"Unsafe daily model: rho={worst_rho}, second={worst_second}")
    return Regression(beta, factors_arr), health


def simulate_daily(
    regimes: Regimes,
    model: Regression,
    climate: Climatology,
    days_ix: pd.DatetimeIndex,
    streams: list[np.random.Generator],
    norm: DewpointNorm | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a single continuous sequence, conditioning dewpoint on temperature."""
    n = len(days_ix)
    states, x = regimes.simulate(n, streams[0], streams[1])
    eps = streams[2].normal(size=(n, 4))
    logu = np.log1p(-streams[2].random(n))
    upper_all = climate.dewpoint_bound(x, days_ix)
    ang = annual_phase(days_ix)
    cs, sn = np.cos(ang), np.sin(ang)
    doy_arr, _ = calendar(days_ix)

    prev = np.zeros(4)
    out = np.empty((n, 5), dtype=float)
    for k, s in enumerate(states):
        b = model.coefficients[s]
        L = model.cholesky[s, doy_arr[k]]
        xk = x[k]
        xprev = x[max(0, k - 1)]
        m = b[0] + prev @ b[1:5] + b[5] * xk + b[6] * xprev
        m = m + (b[7] * cs[k] + b[8] * sn[k]) * xk
        bound = (upper_all[k] - m[0]) / L[0, 0]
        eps[k, 0] = min(float(ndtri_exp(logu[k] + log_ndtr(bound))), float(bound))
        prev = out[k, 1:] = m + L @ eps[k]

    out[:, 0] = x
    if not np.isfinite(out).all() or np.any(out[:, 1] > upper_all + 1e-7):
        raise ValueError("Invalid daily anomaly or supersaturated dewpoint")
    if norm is not None:
        # Re-standardise at the output and clamp to the unit-normal saturation
        # bound so the constraint Td <= T is preserved without touching the
        # autoregressive feedback (which keeps the other equations unchanged).
        out[:, 1] = np.minimum(norm.standardize_daily(out[:, 1], doy_arr), upper_all)
    return states, out
