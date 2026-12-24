"""Shared weighted regression and stability calculations for switching models."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr


@dataclass(frozen=True)
class Regression:
    coefficients: np.ndarray
    cholesky: np.ndarray


def covariance(residuals: np.ndarray, weights: np.ndarray) -> np.ndarray:
    centered = residuals - np.average(residuals, axis=0, weights=weights)
    return (centered.T * weights) @ centered / weights.sum()


def consecutive_pairs(valid: np.ndarray) -> np.ndarray:
    return np.flatnonzero(valid[1:] & valid[:-1]) + 1


def truncated_regression(
    design: np.ndarray,
    values: np.ndarray,
    upper: np.ndarray,
    weights: np.ndarray,
    initial: np.ndarray,
    scale: np.ndarray,
    offset: float | np.ndarray = 0.0,
) -> tuple[np.ndarray, dict]:
    """Conditional Td likelihood with fixed pilot covariance, also used for draws."""
    if np.any(values > upper + 1e-9) or np.any(scale <= 0):
        raise ValueError("Invalid Td support or scale")
    mass = weights / weights.sum()

    def objective(beta):
        mean = design @ beta + offset
        residual = (values - mean) / scale
        bound = (upper - mean) / scale
        log_cdf = log_ndtr(bound)
        # Density is phi(residual) / (scale * Phi(bound)).
        loss = mass @ (0.5 * residual**2 + np.log(scale) + log_cdf)
        mills = np.exp(-0.5 * bound**2 - 0.5 * np.log(2 * np.pi) - log_cdf)
        gradient = design.T @ (-mass * (residual + mills) / scale)
        return loss, gradient

    res = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=500, ftol=1e-12, gtol=1e-7),
    )
    if not res.success or not np.isfinite(res.fun):
        raise RuntimeError(str(res.message))
    return res.x, dict(iterations=res.nit, initial=objective(initial)[0], final=res.fun)


def stability(mats: np.ndarray, transition: np.ndarray) -> dict:
    """Per-state radii and exact switching second moment at the daily boundary."""
    op = np.vstack([np.kron(row[None, :], np.kron(a, a)) for row, a in zip(transition, mats)])
    radius = np.max(abs(np.linalg.eigvals(mats)), axis=1)
    second = np.max(abs(np.linalg.eigvals(op)))
    return dict(rho=radius, second=second)
