"""Physics-consistency loss (eqs. 15-17 of the paper).

The loss combines two residuals:

    r_v(s, a; θ) = v_predicted(s, u*(a)) - v_twin(s)        (eq. 15)
    r_b(s, a; θ) = x_b_predicted(s, u*(a)) - x_b_twin^+(s)  (eq. 16)

into the weighted-norm loss

    L_phy(θ) = E_{s,a~π_θ} [ r_phy^T W r_phy ]              (eq. 17)

where W = diag(W_v, W_b) is the per-unit weighting. Backpropagating L_phy
through the differentiable SMPC layer is what gives the physics-consistency
policy gradient.

This module is intentionally a thin computational layer; the residuals
themselves are computed by composing modules from `microgrid` and `battery`.
"""

from __future__ import annotations

import torch

from pcrl_microgrid.microgrid.distflow import LinearizedDistFlow
from pcrl_microgrid.microgrid.ieee33 import IEEE33BusFeeder


class PhysicsResidualLoss(torch.nn.Module):
    """Computes the physics-consistency loss in a differentiable way.

    Parameters
    ----------
    feeder : IEEE33BusFeeder
    weight_voltage : float
    weight_battery : float
    """

    def __init__(
        self,
        feeder: IEEE33BusFeeder,
        weight_voltage: float = 1.0,
        weight_battery: float = 1.0,
    ) -> None:
        super().__init__()
        self.feeder = feeder
        self.distflow = LinearizedDistFlow(feeder.topology)
        v_range = (feeder.V_MAX_PU**2 - feeder.V_MIN_PU**2)
        # W_v = w_v / (V̄ - V̲)^2 to make residuals dimensionless
        self.register_buffer(
            "W_v", torch.tensor(weight_voltage / v_range**2, dtype=torch.float32)
        )
        self.register_buffer(
            "W_b", torch.tensor(weight_battery, dtype=torch.float32)
        )
        # Voltage sensitivity matrices to controllable buses
        ctrl = list(feeder.controllable_buses)
        self.register_buffer(
            "R_ctrl",
            torch.tensor(self.distflow.R[:, ctrl], dtype=torch.float32),
        )
        self.register_buffer(
            "X_ctrl",
            torch.tensor(self.distflow.X[:, ctrl], dtype=torch.float32),
        )

    def voltage_residual(
        self,
        u_p: torch.Tensor,         # (B, n_inv)  active dispatch
        u_q: torch.Tensor,         # (B, n_inv)  reactive dispatch
        v_twin: torch.Tensor,      # (B, n_bus)  digital-twin voltage estimate (squared)
    ) -> torch.Tensor:
        """Compute r_v(s, a) per equation (15) for a batch of (state, action) pairs."""
        v_predicted = 1.0 + 2.0 * (u_p @ self.R_ctrl.T) + 2.0 * (u_q @ self.X_ctrl.T)
        return v_predicted - v_twin

    def battery_residual(
        self,
        soc_predicted: torch.Tensor,    # (B,)  one-step-ahead SOC from ECM
        soc_twin: torch.Tensor,         # (B,)  twin's next-step SOC estimate
        v_t_predicted: torch.Tensor,    # (B,)  one-step-ahead terminal voltage from ECM
        v_t_twin: torch.Tensor,         # (B,)  twin's terminal voltage estimate
    ) -> torch.Tensor:
        """Compute r_b(s, a) per equation (16) for a batch."""
        return torch.stack(
            [soc_predicted - soc_twin, v_t_predicted - v_t_twin], dim=-1
        )

    def forward(
        self,
        u_p: torch.Tensor,
        u_q: torch.Tensor,
        v_twin: torch.Tensor,
        soc_predicted: torch.Tensor,
        soc_twin: torch.Tensor,
        v_t_predicted: torch.Tensor,
        v_t_twin: torch.Tensor,
    ) -> torch.Tensor:
        """Compute L_phy(θ) for the given batch.

        Returns a scalar tensor (mean of weighted-quadratic residual norms).
        """
        r_v = self.voltage_residual(u_p, u_q, v_twin)
        r_b = self.battery_residual(soc_predicted, soc_twin, v_t_predicted, v_t_twin)
        # Weighted norms; mean over batch
        l_v = self.W_v * (r_v**2).sum(dim=-1)
        l_b = self.W_b * (r_b**2).sum(dim=-1)
        return (l_v + l_b).mean()
