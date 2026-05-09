"""CUSUM detector on the physics residual (eq. 29 of the paper).

The CUSUM statistic is

    S(t) = max{0, S(t-1) + ||r_phy(t)|| - nu},   S(0) = 0           (29)

with alarm at `S(t) > tau_detect`. The threshold `tau_detect` is calibrated
to a target false-alarm rate (default 1e-3 over 24-hour windows) by
Monte-Carlo on attack-free traces.
"""

from __future__ import annotations

import numpy as np


class CUSUMDetector:
    """One-sided CUSUM detector on the residual norm.

    Parameters
    ----------
    nu : float
        Drift parameter; subtracted from the residual at each step.
    tau : float
        Alarm threshold. Use `calibrate_cusum` to set this for a target FAR.
    """

    def __init__(self, nu: float = 0.001, tau: float = 0.05) -> None:
        self.nu = float(nu)
        self.tau = float(tau)
        self._s: float = 0.0

    def reset(self) -> None:
        self._s = 0.0

    def step(self, residual_norm: float) -> bool:
        """Update statistic with the new residual norm; return True if alarm."""
        self._s = max(0.0, self._s + float(residual_norm) - self.nu)
        return self._s > self.tau

    @property
    def statistic(self) -> float:
        return self._s


def calibrate_cusum(
    attack_free_residuals: np.ndarray,
    target_far: float = 1e-3,
    nu: float | None = None,
    window_size: int = 96,        # 96 = 24h at 15-min cadence
) -> tuple[float, float]:
    """Find (nu, tau) achieving the target FAR by grid search.

    Parameters
    ----------
    attack_free_residuals : np.ndarray of shape (n_traces, T)
        Residual-norm sequences from attack-free Monte-Carlo runs.
    target_far : float
        Per-window false-alarm rate.
    nu : float, optional
        If provided, use this drift; otherwise pick `mean + 0.5 * std`.
    window_size : int
        Sliding window length in steps.

    Returns
    -------
    nu, tau : floats
    """
    flat = attack_free_residuals.reshape(-1)
    if nu is None:
        nu = float(flat.mean() + 0.5 * flat.std())

    # Compute CUSUM trajectories on each trace
    n_traces, T = attack_free_residuals.shape
    statistics = np.zeros((n_traces, T))
    for i in range(n_traces):
        s = 0.0
        for t in range(T):
            s = max(0.0, s + attack_free_residuals[i, t] - nu)
            statistics[i, t] = s

    # Find tau achieving the target window-level FAR
    candidate_taus = np.quantile(statistics, np.linspace(0.95, 0.9999, 200))
    best_tau = candidate_taus[-1]
    for tau in candidate_taus:
        # Per-window false alarms
        n_windows = (T // window_size) * n_traces
        alarms = 0
        for i in range(n_traces):
            for w in range(T // window_size):
                seg = statistics[i, w * window_size : (w + 1) * window_size]
                if (seg > tau).any():
                    alarms += 1
        far = alarms / n_windows
        if far <= target_far:
            best_tau = float(tau)
            break

    return float(nu), float(best_tau)
