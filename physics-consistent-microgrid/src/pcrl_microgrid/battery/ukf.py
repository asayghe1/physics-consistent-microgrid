"""Joint state-parameter Unscented Kalman Filter for the battery digital twin.

Implements the joint UKF described in Section VII-A of the paper. The augmented
state stacks the differential states of the ECM and thermal model with the
ECM parameter vector:

    x_aug = [SOC, V1, V2, T_c, T_s, SOH, R0, R1, C1, R2, C2]^T

We use the standard symmetric sigma-point set with parameters
(α=1e-3, β=2, κ=0). The innovation covariance R_n is updated adaptively
to track parameter drift:

    R_n^{k+1} = β R_n^k + (1-β) e_k e_k^T

This implementation is independent of any external UKF library so reviewers
can inspect every operation. For production use one might prefer FilterPy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class UKFConfig:
    """Hyper-parameters of the unscented transform."""

    alpha: float = 1e-3
    beta: float = 2.0
    kappa: float = 0.0
    adapt_rate: float = 0.95  # β in the adaptive innovation covariance update


def _sigma_points(
    mean: np.ndarray, cov: np.ndarray, cfg: UKFConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (2L+1) sigma points and their mean/covariance weights."""
    L = mean.size
    lam = cfg.alpha**2 * (L + cfg.kappa) - L
    c = L + lam

    # Cholesky of c * cov; jitter for numerical stability
    cov_j = cov + 1e-9 * np.eye(L)
    sqrt_cov = np.linalg.cholesky(c * cov_j)

    sigmas = np.zeros((2 * L + 1, L))
    sigmas[0] = mean
    for i in range(L):
        sigmas[i + 1] = mean + sqrt_cov[:, i]
        sigmas[L + i + 1] = mean - sqrt_cov[:, i]

    w_mean = np.full(2 * L + 1, 0.5 / c)
    w_cov = np.full(2 * L + 1, 0.5 / c)
    w_mean[0] = lam / c
    w_cov[0] = lam / c + (1.0 - cfg.alpha**2 + cfg.beta)

    return sigmas, w_mean, w_cov


class JointStateParameterUKF:
    """Joint state-parameter UKF for the battery twin.

    Parameters
    ----------
    process_fn : callable
        `process_fn(x_aug, u, dt) -> x_aug_next`. Applies the ECM + thermal
        + aging propagation to a sigma-point.
    measurement_fn : callable
        `measurement_fn(x_aug) -> y_pred`. Default observation is `[V_t, T_s]`.
    initial_mean : np.ndarray of shape (L,)
    initial_cov : np.ndarray of shape (L, L)
    process_noise : np.ndarray of shape (L, L)
    measurement_noise : np.ndarray of shape (m, m)
    config : UKFConfig
    """

    def __init__(
        self,
        process_fn,
        measurement_fn,
        initial_mean: np.ndarray,
        initial_cov: np.ndarray,
        process_noise: np.ndarray,
        measurement_noise: np.ndarray,
        config: UKFConfig | None = None,
    ) -> None:
        self.process_fn = process_fn
        self.measurement_fn = measurement_fn
        self.x = initial_mean.copy()
        self.P = initial_cov.copy()
        self.Q = process_noise.copy()
        self.R = measurement_noise.copy()
        self.cfg = config or UKFConfig()

    def predict(self, control: np.ndarray, dt: float) -> None:
        """Propagate sigma points through the process model."""
        sigmas, w_m, w_c = _sigma_points(self.x, self.P, self.cfg)
        propagated = np.array([self.process_fn(s, control, dt) for s in sigmas])
        self.x = (w_m[:, None] * propagated).sum(axis=0)
        diff = propagated - self.x
        self.P = (w_c[:, None, None] * diff[:, :, None] * diff[:, None, :]).sum(axis=0)
        self.P += self.Q

    def update(self, measurement: np.ndarray) -> np.ndarray:
        """Bayesian update with measurement `y`. Returns innovation `e`."""
        sigmas, w_m, w_c = _sigma_points(self.x, self.P, self.cfg)
        meas_sigmas = np.array([self.measurement_fn(s) for s in sigmas])
        y_pred = (w_m[:, None] * meas_sigmas).sum(axis=0)

        innovation = measurement - y_pred
        m = measurement.size

        diff_y = meas_sigmas - y_pred
        diff_x = sigmas - self.x
        S = (w_c[:, None, None] * diff_y[:, :, None] * diff_y[:, None, :]).sum(axis=0)
        S += self.R
        cross = (w_c[:, None, None] * diff_x[:, :, None] * diff_y[:, None, :]).sum(axis=0)

        K = cross @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.P = self.P - K @ S @ K.T

        # Adaptive innovation covariance
        self.R = (
            self.cfg.adapt_rate * self.R
            + (1.0 - self.cfg.adapt_rate) * np.outer(innovation, innovation)
        )

        # Symmetrize for numerical stability
        self.P = 0.5 * (self.P + self.P.T)
        return innovation
