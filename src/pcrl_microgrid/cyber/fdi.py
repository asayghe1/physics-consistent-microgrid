"""Adversary models for cyber-resilience experiments.

Implements the attack classes in Section IX of the paper:

- StealthyFDI: a = H c, lying in the null-space of the state-estimation residual.
- CoordinatedMultiBusAttack: jointly compromise K bus measurements.
- ReplayAttack: re-use captured measurement traces.
- DoSAttack: drop measurement frames for a fixed duration.

Each adversary exposes a `corrupt(measurement, t) -> measurement'` interface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StealthyFDI:
    """Stealthy FDI attack with knowledge of state-estimation Jacobian H.

    Constructs `a_atk = H c` for some attack parameter `c`, which lies in the
    null-space of the residual `y - H x_hat` and bypasses chi-squared bad-data
    detection. By construction, however, this attack does *not* satisfy the
    DistFlow recursion at distinct buses, so the physics residual `r_v`
    remains non-zero (Section IX-A.1).

    Parameters
    ----------
    H : np.ndarray of shape (m, n)
        Measurement-state Jacobian.
    c : np.ndarray of shape (n,)
        Attack parameter; controls magnitude.
    delta : float
        L2 budget. We rescale `c` so `||H c||_2 = delta`.
    start_step, end_step : int
        Activation window.
    """

    H: np.ndarray
    c: np.ndarray
    delta: float = 1.0
    start_step: int = 0
    end_step: int = 10**9

    def __post_init__(self) -> None:
        a = self.H @ self.c
        norm = np.linalg.norm(a)
        if norm > 1e-12:
            self.c = self.c * (self.delta / norm)

    def corrupt(self, measurement: np.ndarray, t: int) -> np.ndarray:
        if t < self.start_step or t > self.end_step:
            return measurement
        return measurement + self.H @ self.c


@dataclass
class CoordinatedMultiBusAttack:
    """Coordinated K-bus attack on voltage measurements.

    Parameters
    ----------
    target_buses : list of int
        Indices of the K buses to attack.
    delta_v : float
        Voltage perturbation magnitude (squared p.u.).
    start_step, end_step : int
    """

    target_buses: list[int]
    delta_v: float = 0.01
    start_step: int = 0
    end_step: int = 10**9

    def corrupt(self, measurement: np.ndarray, t: int) -> np.ndarray:
        if t < self.start_step or t > self.end_step:
            return measurement
        out = measurement.copy()
        for b in self.target_buses:
            out[b] += self.delta_v
        return out


@dataclass
class ReplayAttack:
    """Replay attack: substitute current measurement with a prior captured trace."""

    captured: np.ndarray   # shape (T_captured, m)
    start_step: int = 0
    end_step: int = 10**9

    def corrupt(self, measurement: np.ndarray, t: int) -> np.ndarray:
        if t < self.start_step or t > self.end_step:
            return measurement
        idx = (t - self.start_step) % self.captured.shape[0]
        return self.captured[idx].copy()


@dataclass
class DoSAttack:
    """Denial-of-service attack: drop frames (return last-known-good)."""

    last_known: np.ndarray
    start_step: int = 0
    end_step: int = 10**9

    def corrupt(self, measurement: np.ndarray, t: int) -> np.ndarray:
        if self.start_step <= t <= self.end_step:
            return self.last_known.copy()
        # Update last-known when not under attack
        self.last_known = measurement.copy()
        return measurement
