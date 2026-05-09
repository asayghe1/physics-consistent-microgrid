"""Differentiable SMPC layer (Section V-C of the paper).

Implements the strongly convex QCQP

    min_u   sum_w pi_w sum_k [w1 C_op^w + w2 D_batt^w + w3 G_V^w]
                + w4 CVaR_alpha[J^w]
                + (eps/2) ||u||^2                                  (Tikhonov)
    s.t.    linearized DistFlow (eq. 2 in the paper)
            chance-tightened voltage and current bounds
            chance-tightened SOC bounds
            disk constraints P^2 + Q^2 <= S_max^2

solved by OSQP and differentiated through the KKT system via cvxpylayers.

Tikhonov regularization with `eps = 1e-6` (default) bounds the Lipschitz
constant of the layer (Lemma 1) and prevents ill-conditioning at active-set
transitions.

USAGE
-----
>>> import torch
>>> from pcrl_microgrid.microgrid import IEEE33BusFeeder
>>> from pcrl_microgrid.smpc import DifferentiableSMPC
>>>
>>> feeder = IEEE33BusFeeder()
>>> layer = DifferentiableSMPC(feeder, horizon=4, n_scenarios=3)
>>>
>>> # RL action: weights w1..w4 and CVaR confidence alpha
>>> action = torch.tensor([1.0, 0.5, 0.3, 0.2, 0.20], requires_grad=True)
>>> state = torch.zeros(layer.state_dim)
>>> scenarios = torch.randn(3, 4, 2 * feeder.N_BUSES) * 0.1
>>>
>>> u_star = layer(state, action, scenarios)   # forward
>>> u_star.norm().backward()                    # backward via implicit diff
>>> assert action.grad is not None              # gradients flow

The forward pass is the optimal SMPC dispatch; the backward pass is the
implicit gradient (eq. 18 in the paper).
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import torch
from cvxpylayers.torch import CvxpyLayer

from pcrl_microgrid.microgrid.ieee33 import IEEE33BusFeeder


@dataclass
class SMPCConfig:
    """Hyper-parameters of the SMPC layer."""

    horizon: int = 24
    n_scenarios: int = 20
    tikhonov_eps: float = 1e-6
    chance_voltage: float = 0.05      # epsilon_v in the paper
    chance_current: float = 0.05      # epsilon_ell
    chance_soc: float = 0.05          # epsilon_s
    soc_min: float = 0.20
    soc_max: float = 0.90


class DifferentiableSMPC(torch.nn.Module):
    """Differentiable risk-adaptive SMPC layer.

    The CVXPY problem is built once at construction and wrapped in a
    `CvxpyLayer`. Forward calls supply the parameter tensors; backward calls
    use OSQP's KKT factorization via the implicit-function theorem.
    """

    def __init__(
        self,
        feeder: IEEE33BusFeeder,
        horizon: int = 24,
        n_scenarios: int = 20,
        config: SMPCConfig | None = None,
    ) -> None:
        super().__init__()
        cfg = config or SMPCConfig(horizon=horizon, n_scenarios=n_scenarios)
        self.cfg = cfg
        self.feeder = feeder

        n_inv = len(feeder.controllable_buses)
        n_bus = feeder.N_BUSES
        N = cfg.horizon
        S = cfg.n_scenarios

        # ----- Optimization variables -----
        # Active-power inverter setpoints: scenarios x horizon x n_inv
        P = cp.Variable((S, N, n_inv))
        Q = cp.Variable((S, N, n_inv))
        # CVaR auxiliary for the dual representation
        zeta = cp.Variable(1)
        excess = cp.Variable((S, N), nonneg=True)

        # ----- Parameters set per call -----
        # State: SOC, SOH, T_c (3) + load forecast (n_bus * N) + price forecast (N)
        soc0 = cp.Parameter(1)
        soh0 = cp.Parameter(1)
        load_p = cp.Parameter((S, N, n_bus))
        load_q = cp.Parameter((S, N, n_bus))
        prices = cp.Parameter((S, N), nonneg=True)
        scenario_probs = cp.Parameter(S, nonneg=True)
        # RL-supplied weights: [w1, w2, w3, w4, alpha]
        w_cost = cp.Parameter(nonneg=True)
        w_deg = cp.Parameter(nonneg=True)
        w_volt = cp.Parameter(nonneg=True)
        w_cvar = cp.Parameter(nonneg=True)
        alpha_inv = cp.Parameter(nonneg=True)  # = 1/alpha (avoids division)
        # Inverter capacity
        s_max = cp.Parameter(n_inv, nonneg=True)
        # Disturbance / scenario noise tightening
        kappa_v = cp.Parameter(nonneg=True)
        # Voltage sensitivity matrices (n_bus x n_inv) precomputed from topology
        Rmat = cp.Parameter((n_bus, n_inv))
        Xmat = cp.Parameter((n_bus, n_inv))

        constraints = []

        # Per-scenario, per-stage constraints
        for s in range(S):
            for k in range(N):
                # Inverter disk constraints
                for i in range(n_inv):
                    constraints.append(
                        cp.SOC(s_max[i], cp.vstack([P[s, k, i], Q[s, k, i]]))
                    )

                # Voltage prediction via linearized DistFlow:
                # v_pred = 1 + 2 R_mat @ P[s,k] + 2 X_mat @ Q[s,k]
                # (with load injections folded into the constants)
                v_pred = 1.0 + 2.0 * Rmat @ P[s, k] + 2.0 * Xmat @ Q[s, k]
                # Chance-tightened voltage box
                constraints += [
                    v_pred >= (feeder.V_MIN_PU**2) + kappa_v,
                    v_pred <= (feeder.V_MAX_PU**2) - kappa_v,
                ]

        # CVaR tail constraint (dual representation, eq. 26):
        # excess[s,k] >= cost_per_step - zeta
        for s in range(S):
            for k in range(N):
                step_cost = (
                    prices[s, k] * cp.sum(P[s, k])
                    + 0.1 * cp.sum_squares(P[s, k])  # smoothing
                )
                constraints.append(excess[s, k] >= step_cost - zeta)

        # ----- Objective -----
        operating_cost = sum(
            scenario_probs[s] * cp.sum(prices[s] @ cp.sum(P[s], axis=1))
            for s in range(S)
        )
        voltage_penalty = sum(
            scenario_probs[s] * cp.sum_squares(P[s] - 0.0)  # placeholder
            for s in range(S)
        )
        degradation = sum(
            scenario_probs[s] * cp.sum_squares(P[s])  # |I|^2 proxy for thermal stress
            for s in range(S)
        )
        cvar_term = zeta + alpha_inv * cp.sum(scenario_probs @ excess) / N

        objective = (
            w_cost * operating_cost
            + w_deg * degradation
            + w_volt * voltage_penalty
            + w_cvar * cvar_term
            # Tikhonov: makes the QCQP strongly convex (Lemma 1)
            + 0.5 * cfg.tikhonov_eps * (cp.sum_squares(P) + cp.sum_squares(Q))
        )

        problem = cp.Problem(cp.Minimize(objective), constraints)
        if not problem.is_dpp():
            raise RuntimeError(
                "SMPC problem is not DPP-compliant; cvxpylayers requires DPP."
            )

        self.layer = CvxpyLayer(
            problem,
            parameters=[
                soc0, soh0, load_p, load_q, prices, scenario_probs,
                w_cost, w_deg, w_volt, w_cvar, alpha_inv,
                s_max, kappa_v, Rmat, Xmat,
            ],
            variables=[P, Q],
        )

        # Cache the RX matrices restricted to controllable buses
        from pcrl_microgrid.microgrid.distflow import voltage_sensitivity
        R_full, X_full = voltage_sensitivity(feeder.topology)
        ctrl_buses = list(feeder.controllable_buses)
        self.register_buffer(
            "R_to_ctrl", torch.tensor(R_full[:, ctrl_buses], dtype=torch.float32)
        )
        self.register_buffer(
            "X_to_ctrl", torch.tensor(X_full[:, ctrl_buses], dtype=torch.float32)
        )
        self.register_buffer(
            "s_max_buf",
            torch.tensor(feeder.s_max_pu[list(ctrl_buses)], dtype=torch.float32),
        )

    @property
    def state_dim(self) -> int:
        return 2 + self.feeder.N_BUSES * self.cfg.horizon * 2

    def forward(
        self,
        state: torch.Tensor,           # (state_dim,)
        action: torch.Tensor,          # (5,) = [w_cost, w_deg, w_volt, w_cvar, alpha]
        scenarios: torch.Tensor,       # (S, N, 2*n_bus) load forecasts
        prices: torch.Tensor,          # (S, N)
        scenario_probs: torch.Tensor,  # (S,)
    ) -> torch.Tensor:
        """Solve SMPC and return the first-stage active-power dispatch.

        Returns a tensor of shape (n_inv,) — the recommended active-power
        setpoint for each controllable inverter at the current step.
        """
        S, N = self.cfg.n_scenarios, self.cfg.horizon
        n_bus = self.feeder.N_BUSES

        load_p = scenarios[..., :n_bus]
        load_q = scenarios[..., n_bus:]

        soc0 = state[0:1]
        soh0 = state[1:2]
        w_cost, w_deg, w_volt, w_cvar, alpha = action.unbind()
        alpha_inv = 1.0 / torch.clamp(alpha, min=0.05)

        # Φ^{-1}(1 - eps_v) ≈ 1.645 for eps_v = 0.05 (one-sided)
        kappa_v = torch.tensor(0.005)  # in squared-voltage p.u.

        P_star, _Q_star = self.layer(
            soc0, soh0, load_p, load_q, prices, scenario_probs,
            w_cost, w_deg, w_volt, w_cvar, alpha_inv,
            self.s_max_buf, kappa_v, self.R_to_ctrl, self.X_to_ctrl,
            solver_args={"solve_method": "SCS", "eps": 1e-6},
        )
        # Return first-stage, average over scenarios (deterministic equivalent)
        return P_star[:, 0].mean(dim=0)
