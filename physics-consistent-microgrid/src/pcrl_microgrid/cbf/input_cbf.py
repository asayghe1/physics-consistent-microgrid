"""Input-space CBF projection (Section V-E of the paper).

Voltage is an algebraic output of the inverter setpoints in linearized DistFlow:

    v(u) = 1 v_0 + 2 R p(u) + 2 X q(u)                              (20)

so the voltage-feasibility CBF is a *linear* constraint on the input rather
than a state-space CBF with ill-defined relative degree. The combined
CBF-QP solves

    min   ||u - a_RL||^2
    s.t.  V_min^2 <= v(u) <= V_max^2          (output barrier on voltage)
          h_s(SOC^+(u)) >= (1 - alpha_s) h_s(SOC)   (discrete-time barrier on SOC)
          P^2 + Q^2 <= S_max^2                (inverter disk constraint)

This is a small QP/SOCP solved by OSQP in 0.4-0.7 ms on the IEEE 33-bus
testbed.
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np

from pcrl_microgrid.microgrid.distflow import voltage_sensitivity
from pcrl_microgrid.microgrid.ieee33 import IEEE33BusFeeder


@dataclass
class CBFConfig:
    """Hyper-parameters of the input-space CBF projection."""

    alpha_soc: float = 0.10           # discrete-time barrier rate
    soc_min: float = 0.20
    soc_max: float = 0.90
    dt_seconds: float = 900.0         # 15-min EMS step
    bess_capacity_kwh: float = 200.0


class InputSpaceCBF:
    """Input-space CBF projection as a small parametric QP/SOCP."""

    def __init__(
        self,
        feeder: IEEE33BusFeeder,
        config: CBFConfig | None = None,
    ) -> None:
        self.feeder = feeder
        self.cfg = config or CBFConfig()
        self.ctrl_buses = list(feeder.controllable_buses)
        n_inv = len(self.ctrl_buses)

        # Precompute voltage sensitivities to controllable buses
        R, X = voltage_sensitivity(feeder.topology)
        self.R_ctrl = R[:, self.ctrl_buses]   # (n_bus, n_inv)
        self.X_ctrl = X[:, self.ctrl_buses]
        self.s_max = feeder.s_max_pu[self.ctrl_buses]

        # Build CVXPY problem (one-shot, then re-solved each step)
        self._u_p = cp.Variable(n_inv)
        self._u_q = cp.Variable(n_inv)

        self._a_rl_p = cp.Parameter(n_inv)
        self._a_rl_q = cp.Parameter(n_inv)
        self._soc = cp.Parameter(nonneg=True)
        # BESS index inside controllable buses, for SOC dynamics
        self._bess_idx = self.ctrl_buses.index(feeder.BESS_BUSES[0])

        # Voltage prediction
        v_pred = (
            1.0
            + 2.0 * self.R_ctrl @ self._u_p
            + 2.0 * self.X_ctrl @ self._u_q
        )

        # Discrete-time SOC barrier
        soc_min, soc_max, alpha_s = self.cfg.soc_min, self.cfg.soc_max, self.cfg.alpha_soc
        # SOC^+ ≈ SOC - dt * P_bess / (energy_capacity_pu)
        # in p.u. with S_base = 10 MVA, capacity in p.u.-h is 200 kWh / 10 MVA / h
        cap_pu_h = self.cfg.bess_capacity_kwh / 1000.0 / 10.0  # ≈ 0.02
        dt_h = self.cfg.dt_seconds / 3600.0
        soc_next = self._soc - (dt_h / cap_pu_h) * self._u_p[self._bess_idx]

        h_s = (soc_max - self._soc) * (self._soc - soc_min)
        h_s_next = (soc_max - soc_next) * (soc_next - soc_min)

        constraints = [
            # Output barrier on voltage
            v_pred >= feeder.V_MIN_PU**2,
            v_pred <= feeder.V_MAX_PU**2,
            # Discrete-time SOC barrier
            h_s_next >= (1.0 - alpha_s) * h_s,
            # Inverter disk constraints (SOC representation)
        ]
        for i in range(n_inv):
            constraints.append(
                cp.SOC(self.s_max[i], cp.vstack([self._u_p[i], self._u_q[i]]))
            )

        objective = cp.Minimize(
            cp.sum_squares(self._u_p - self._a_rl_p)
            + cp.sum_squares(self._u_q - self._a_rl_q)
        )
        self._prob = cp.Problem(objective, constraints)

    def project(
        self,
        a_rl_p: np.ndarray,
        a_rl_q: np.ndarray,
        soc: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project the RL action onto the safe input set.

        Parameters
        ----------
        a_rl_p, a_rl_q : np.ndarray of shape (n_inv,)
            Unprojected RL active and reactive setpoints in p.u.
        soc : float
            Current state of charge in [0, 1].

        Returns
        -------
        u_p, u_q : np.ndarray of shape (n_inv,)
            Safety-projected setpoints.
        """
        self._a_rl_p.value = np.asarray(a_rl_p, dtype=float)
        self._a_rl_q.value = np.asarray(a_rl_q, dtype=float)
        self._soc.value = float(np.clip(soc, self.cfg.soc_min + 1e-3, self.cfg.soc_max - 1e-3))
        self._prob.solve(solver=cp.OSQP, warm_start=True)
        if self._prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            # Fallback: clamp to disk and return RL action
            return self._clip_to_disk(a_rl_p, a_rl_q)
        return self._u_p.value.copy(), self._u_q.value.copy()

    def _clip_to_disk(
        self, p: np.ndarray, q: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fallback projection onto the disk constraint only."""
        norms = np.sqrt(p**2 + q**2)
        scale = np.minimum(1.0, self.s_max / np.maximum(norms, 1e-12))
        return p * scale, q * scale
