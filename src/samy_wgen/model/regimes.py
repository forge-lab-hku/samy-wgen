"""Segmented switching autoregression for daily temperature anomalies."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

from .regression import consecutive_pairs


@dataclass(frozen=True)
class Regimes:
    transition: np.ndarray  # [next, previous]
    stationary: np.ndarray
    mean: np.ndarray
    persistence: np.ndarray
    scale: np.ndarray

    @classmethod
    def from_parameters(cls, theta: np.ndarray, count: int) -> "Regimes":
        logits = theta[: -3 * count].reshape(count - 1, count)
        transition = softmax(np.vstack([logits, np.zeros(count)]), axis=0)
        system = transition - np.eye(count)
        system[-1] = 1
        stationary = np.linalg.solve(system, np.eye(count)[-1])
        return cls(transition, stationary, *theta[-3 * count :].reshape(3, count))

    def parameters(self) -> np.ndarray:
        # statsmodels uses column-stochastic transitions and innovation variances.
        return np.r_[self.transition[:-1].ravel(), self.mean, self.scale**2, self.persistence]

    def simulate(
        self, days: int, state_rng: np.random.Generator, noise_rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        uniforms = state_rng.random(days)
        eps = noise_rng.normal(size=days)
        cumulative = np.cumsum(self.transition, axis=0)
        states = np.empty(days, np.int32)
        states[0] = np.searchsorted(np.cumsum(self.stationary), uniforms[0])
        anomaly = np.empty(days)
        anomaly[0] = self.mean[states[0]]
        for t in range(1, days):
            previous = states[t - 1]
            current = states[t] = np.searchsorted(cumulative[:, previous], uniforms[t])
            anomaly[t] = (
                self.mean[current]
                + self.persistence[current] * (anomaly[t - 1] - self.mean[previous])
                + self.scale[current] * eps[t]
            )
        return states, anomaly


def _segments(driver: np.ndarray) -> list[slice]:
    """Do not fit transitions across missing days or runs shorter than five days."""
    edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(driver), False]))
    return [slice(i, j) for i, j in edges.reshape(-1, 2) if j - i >= 5]


def _optimize(models, count: int, rng: np.random.Generator) -> list[Regimes]:
    def objective(theta):
        params = Regimes.from_parameters(theta, count).parameters()
        return -sum(model.loglike(params) for model in models)

    attempts = []
    for stay in (0.7, 0.91):
        p = np.full((count, count), (1.0 - stay) / (count - 1))
        np.fill_diagonal(p, stay)
        theta = np.r_[
            np.log(p[:-1] / p[-1]).ravel(),
            np.linspace(-0.65, 0.65, count),
            np.linspace(0.5, 0.82, count),
            np.linspace(0.85, 0.48, count),
        ]
        theta += rng.normal(0.0, 0.05, len(theta))
        bounds = (
            [(-8, 8)] * (count * (count - 1))
            + [(-4, 4)] * count
            + [(-0.995, 0.995)] * count
            + [(0.1, 3)] * count
        )
        result = minimize(
            objective,
            theta,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=700, ftol=1e-10, maxfun=20000),
        )
        if result.success and np.isfinite(result.fun):
            attempts.append(result)
    return [Regimes.from_parameters(r.x, count) for r in sorted(attempts, key=lambda r: r.fun)]


def _single_regime(driver: np.ndarray) -> tuple[Regimes, np.ndarray]:
    """Fall back to a single-state autoregression for fragmented, strongly seasonal records."""
    ii = consecutive_pairs(np.isfinite(driver))
    x = driver[ii]
    x_lag = driver[ii - 1]
    mean = float(x.mean())
    centered = x - mean
    lag_centered = x_lag - mean
    persistence = float((centered @ lag_centered) / max(1e-12, lag_centered @ lag_centered))
    persistence = float(np.clip(persistence, -0.995, 0.995))
    residual = centered - persistence * lag_centered
    scale = float(np.sqrt(max(1e-6, (residual @ residual) / max(1, len(residual)))))
    fit = Regimes(
        transition=np.ones((1, 1)),
        stationary=np.ones(1),
        mean=np.array([mean]),
        persistence=np.array([persistence]),
        scale=np.array([scale]),
    )
    weights = np.zeros((len(driver), 1))
    weights[np.isfinite(driver)] = 1.0
    return fit, weights


def fit_regimes(
    driver: np.ndarray, months: np.ndarray, valid_hours: np.ndarray, rng: np.random.Generator
) -> tuple[Regimes, np.ndarray]:
    """Fit shared parameters over contiguous runs, falling back to a single state."""
    segments = _segments(driver)
    pairs = (valid_hours & np.r_[False, valid_hours[:-1]]).reshape(-1, 24)
    if sum(s.stop - s.start for s in segments) < 100 or pairs.sum(0).min() < 60:
        raise ValueError("Insufficient consecutive observations to estimate temperature regimes")
    for count in (3, 2):
        models = [
            MarkovAutoregression(driver[s], count, order=1, switching_variance=True)
            for s in segments
        ]
        for fit in _optimize(models, count, rng):
            weights = np.zeros((len(driver), count))
            flows = np.zeros((count, count))
            for segment, model in zip(segments, models):
                result = model.smooth(fit.parameters(), return_raw=True)
                weights[segment.start + 1 : segment.stop] = result.smoothed_marginal_probabilities.T
                joint = result.smoothed_joint_probabilities
                weights[segment.start] = joint[:, :, 0].sum(axis=0)
                flows += joint.sum(axis=2)
            np.fill_diagonal(flows, 0)
            occupancy = np.array([weights[months == m].sum(0) for m in range(1, 13)])
            occupancy /= np.maximum(1e-12, occupancy.sum(axis=1, keepdims=True))
            if (
                weights.sum(0).min() >= 50
                and flows.sum(0).min() >= 10
                and flows.sum(1).min() >= 10
                and (pairs.T @ weights).min() >= 30
                and np.ptp(occupancy, axis=0).max() < 0.9
            ):
                return fit, weights
    return _single_regime(driver)
