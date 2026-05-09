"""Gaussian policy network for the constrained PPO agent."""

from __future__ import annotations

import torch
from torch import nn


class GaussianPolicy(nn.Module):
    """MLP Gaussian policy with state-independent log-std.

    Output dimension = 5 (RL action: w_cost, w_deg, w_volt, w_cvar, alpha).
    A `softplus` is applied to ensure non-negative weights and `sigmoid` to
    keep `alpha` in [0.05, 0.35] as in the paper.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int = 5,
        hidden: int = 128,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(state_dim, hidden), nn.Tanh()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        self.trunk = nn.Sequential(*layers)
        self.mean_head = nn.Linear(hidden, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim) - 0.5)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(state)
        mean = self.mean_head(h)
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std

    @staticmethod
    def transform_action(raw: torch.Tensor) -> torch.Tensor:
        """Map raw policy output to the (w1..w4, alpha) admissible set.

        - First four entries pass through softplus (>= 0).
        - Last entry mapped via sigmoid to [0.05, 0.35].
        """
        w = torch.nn.functional.softplus(raw[..., :4])
        alpha = 0.05 + 0.30 * torch.sigmoid(raw[..., 4:5])
        return torch.cat([w, alpha], dim=-1)

    def sample(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (action, log_prob, raw_sample) where action is in the admissible set."""
        mean, std = self.forward(state)
        normal = torch.distributions.Normal(mean, std)
        raw = normal.rsample()
        log_prob = normal.log_prob(raw).sum(dim=-1)
        action = self.transform_action(raw)
        return action, log_prob, raw

    def log_prob(self, state: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        mean, std = self.forward(state)
        return torch.distributions.Normal(mean, std).log_prob(raw).sum(dim=-1)
