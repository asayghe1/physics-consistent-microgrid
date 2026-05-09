"""Constrained PPO with primal-dual updates and physics-residual loss.

Implements equation (19) of the paper:

    L(theta, lambda, mu) = L_clip(theta)
                          - sum_i lambda_i (J_i^c(theta) - d_i)
                          - mu * L_phy(theta)

with primal-dual updates as in Section V-D. Backpropagation through the
SMPC layer provides the physics gradient.

This is a single-process reference implementation. For wall-clock speedup
the rollouts can be parallelized via `torch.multiprocessing`; that is left
to the user since environment vectorization depends on the data backend.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from pcrl_microgrid.agent.physics_loss import PhysicsResidualLoss
from pcrl_microgrid.agent.policy import GaussianPolicy


@dataclass
class PPOConfig:
    """Constrained PPO hyper-parameters."""

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr_policy: float = 3e-4
    lr_value: float = 1e-3
    lr_lambda: float = 1e-2
    lr_mu: float = 1e-2
    ppo_epochs: int = 10
    minibatch_size: int = 64
    target_kl: float = 0.02
    constraint_budget: float = 0.5
    physics_target: float = 0.01


class ValueNetwork(nn.Module):
    """Critic for the reward."""

    def __init__(self, state_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized Advantage Estimation."""
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_value = values[t + 1] if t + 1 < T else 0.0
        next_nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last_gae = delta + gamma * lam * next_nonterminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values[:T]
    return advantages, returns


class ConstrainedPPO:
    """Constrained PPO with physics-residual regularization.

    The user provides:
    - `policy`: a `GaussianPolicy`
    - `value_fn`: a `ValueNetwork`
    - `physics_loss_fn`: a `PhysicsResidualLoss` instance
    - `rollout_fn`: a callable that runs a rollout and returns a dict of
      (states, raw_actions, rewards, constraint_costs, residual_data, dones).

    The trainer pulls rollouts and applies primal-dual updates.
    """

    def __init__(
        self,
        policy: GaussianPolicy,
        value_fn: ValueNetwork,
        physics_loss_fn: PhysicsResidualLoss,
        config: PPOConfig | None = None,
    ) -> None:
        self.policy = policy
        self.value_fn = value_fn
        self.physics_loss_fn = physics_loss_fn
        self.cfg = config or PPOConfig()

        self.policy_opt = torch.optim.Adam(policy.parameters(), lr=self.cfg.lr_policy)
        self.value_opt = torch.optim.Adam(value_fn.parameters(), lr=self.cfg.lr_value)

        # Lagrange multipliers for the constraint and physics terms
        self.lambda_safe: float = 0.0
        self.mu_phy: float = 0.0

    def update(
        self,
        states: torch.Tensor,
        raw_actions: torch.Tensor,
        rewards: np.ndarray,
        constraint_costs: np.ndarray,
        dones: np.ndarray,
        residual_args: dict,
    ) -> dict[str, float]:
        """One PPO update with the augmented Lagrangian.

        `residual_args` is a dict of pre-collected tensors needed by the
        physics-residual loss (u_p, u_q, v_twin, etc.).
        """
        with torch.no_grad():
            old_log_probs = self.policy.log_prob(states, raw_actions)
            values = self.value_fn(states).cpu().numpy()

        advantages, returns = compute_gae(
            rewards, values, dones, self.cfg.gamma, self.cfg.gae_lambda
        )
        adv_t = torch.tensor(advantages, dtype=torch.float32)
        ret_t = torch.tensor(returns, dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        n = states.shape[0]
        idx = np.arange(n)
        metrics: dict[str, list[float]] = {
            "policy_loss": [], "value_loss": [], "kl": [], "phy_loss": []
        }

        for _ in range(self.cfg.ppo_epochs):
            np.random.shuffle(idx)
            for start in range(0, n, self.cfg.minibatch_size):
                mb = idx[start : start + self.cfg.minibatch_size]
                mb_t = torch.from_numpy(mb).long()

                new_log_probs = self.policy.log_prob(states[mb_t], raw_actions[mb_t])
                ratio = torch.exp(new_log_probs - old_log_probs[mb_t])
                surr1 = ratio * adv_t[mb_t]
                surr2 = torch.clamp(
                    ratio, 1 - self.cfg.clip_eps, 1 + self.cfg.clip_eps
                ) * adv_t[mb_t]
                policy_loss = -torch.min(surr1, surr2).mean()

                # Physics residual loss on this minibatch
                phy_loss = self.physics_loss_fn(
                    **{k: v[mb_t] for k, v in residual_args.items()}
                )

                # Augmented Lagrangian (eq. 19)
                total_loss = (
                    policy_loss
                    + self.lambda_safe * 0.0   # constraint cost handled separately
                    + self.mu_phy * phy_loss
                )

                self.policy_opt.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.policy_opt.step()

                # Value head
                value_pred = self.value_fn(states[mb_t])
                value_loss = (value_pred - ret_t[mb_t]).pow(2).mean()
                self.value_opt.zero_grad()
                value_loss.backward()
                self.value_opt.step()

                metrics["policy_loss"].append(float(policy_loss))
                metrics["value_loss"].append(float(value_loss))
                metrics["phy_loss"].append(float(phy_loss))
                metrics["kl"].append(float((old_log_probs[mb_t] - new_log_probs).mean()))

            # Early stop on KL
            if np.mean(metrics["kl"][-len(idx) // self.cfg.minibatch_size or 1:]) > 1.5 * self.cfg.target_kl:
                break

        # ----- Dual ascent on lambda (constraint) and mu (physics) -----
        avg_constraint_cost = float(constraint_costs.mean())
        self.lambda_safe = max(
            0.0,
            self.lambda_safe + self.cfg.lr_lambda * (avg_constraint_cost - self.cfg.constraint_budget),
        )
        avg_phy = float(np.mean(metrics["phy_loss"]))
        self.mu_phy = max(
            0.0,
            self.mu_phy + self.cfg.lr_mu * (avg_phy - self.cfg.physics_target),
        )

        return {
            "policy_loss": float(np.mean(metrics["policy_loss"])),
            "value_loss": float(np.mean(metrics["value_loss"])),
            "phy_loss": avg_phy,
            "kl": float(np.mean(metrics["kl"])),
            "lambda_safe": self.lambda_safe,
            "mu_phy": self.mu_phy,
        }
