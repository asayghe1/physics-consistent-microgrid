"""Baseline Gaussian quantile forecaster (stub for the TFT in the paper).

Returns a Gaussian prediction band around a simple AR(1) point forecast.
This satisfies the interface needed by `smpc.scenarios` so the rest of the
pipeline is end-to-end runnable.
"""

from __future__ import annotations

import numpy as np


class QuantileForecaster:
    """Quantile forecaster that returns Gaussian-spread quantiles around an AR(1) mean.

    NOTE: This is a *stub*. Replace with the real TFT loader once you have
    trained weights from your own data.
    """

    def __init__(
        self,
        ar_coef: float = 0.85,
        sigma: float = 0.05,
        horizon: int = 24,
    ) -> None:
        self.rho = ar_coef
        self.sigma = sigma
        self.horizon = horizon

    def forecast(
        self,
        history: np.ndarray,
        quantiles: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90),
    ) -> np.ndarray:
        """Return a (n_quantiles, horizon) array."""
        from scipy.stats import norm
        last = float(history[-1])
        means = np.array([last * self.rho ** (k + 1) for k in range(self.horizon)])
        q_z = np.array([norm.ppf(q) for q in quantiles])
        spread = self.sigma * np.sqrt(np.cumsum(np.ones(self.horizon)))  # variance grows with k
        out = means[None, :] + q_z[:, None] * spread[None, :]
        return out
