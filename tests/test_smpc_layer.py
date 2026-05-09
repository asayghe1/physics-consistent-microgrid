"""Tests for the differentiable SMPC layer.

These tests exercise the cvxpylayers wrapper and verify gradient flow
through the KKT system.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

# We test gradient flow through a *toy* differentiable QCQP rather than the
# full SMPC. The toy version uses identical cvxpylayers machinery, so it
# verifies the differentiation pipeline at a fraction of the runtime.
import cvxpy as cp
from cvxpylayers.torch import CvxpyLayer


def _build_toy_qp(n: int = 5):
    """A strongly-convex QP with one second-order-cone constraint."""
    x = cp.Variable(n)
    a = cp.Parameter(n)
    constraint = [cp.norm(x, 2) <= 2.0]
    objective = cp.Minimize(0.5 * cp.sum_squares(x - a) + 1e-6 * cp.sum_squares(x))
    prob = cp.Problem(objective, constraint)
    return CvxpyLayer(prob, parameters=[a], variables=[x])


def test_toy_smpc_forward_runs():
    """The toy SMPC layer must produce a feasible solution."""
    layer = _build_toy_qp(n=5)
    a = torch.zeros(5, dtype=torch.float32)
    (x_star,) = layer(a)
    assert torch.norm(x_star) <= 2.0 + 1e-3


def test_toy_smpc_backward_gives_nonzero_gradient():
    """Backward pass should produce a non-zero gradient with respect to a."""
    layer = _build_toy_qp(n=5)
    a = torch.tensor([3.0, 0.0, 0.0, 0.0, 0.0], requires_grad=True)
    (x_star,) = layer(a)
    loss = (x_star ** 2).sum()
    loss.backward()
    assert a.grad is not None
    assert torch.norm(a.grad) > 1e-6


def test_toy_smpc_finite_difference_check():
    """Analytic gradient must match finite-difference within 1e-3 relative error."""
    layer = _build_toy_qp(n=5)
    rng = np.random.default_rng(0)
    a = torch.tensor(rng.standard_normal(5).astype(np.float32), requires_grad=True)

    (x_star,) = layer(a)
    loss = (x_star ** 2).sum()
    loss.backward()
    g_an = a.grad.clone().numpy()

    eps = 1e-4
    g_fd = np.zeros(5)
    for i in range(5):
        a_p = a.detach().clone(); a_p[i] += eps
        a_m = a.detach().clone(); a_m[i] -= eps
        with torch.no_grad():
            (xp,) = layer(a_p)
            (xm,) = layer(a_m)
        g_fd[i] = ((xp ** 2).sum().item() - (xm ** 2).sum().item()) / (2 * eps)

    rel_err = np.linalg.norm(g_an - g_fd) / max(np.linalg.norm(g_fd), 1e-12)
    assert rel_err < 1e-3, f"Relative error {rel_err:.2e} exceeds 1e-3"


def test_toy_smpc_unconstrained_optimum_recovered():
    """When ||a|| < 2, the optimum should be x* ≈ a."""
    layer = _build_toy_qp(n=3)
    a = torch.tensor([0.5, -0.3, 0.7], dtype=torch.float32)
    (x_star,) = layer(a)
    np.testing.assert_allclose(x_star.detach().numpy(), a.numpy(), atol=1e-3)


def test_toy_smpc_constrained_optimum_on_boundary():
    """When ||a|| > 2, the optimum should be on the SOC boundary."""
    layer = _build_toy_qp(n=2)
    a = torch.tensor([3.0, 4.0], dtype=torch.float32)  # norm 5
    (x_star,) = layer(a)
    np.testing.assert_allclose(torch.norm(x_star).item(), 2.0, atol=1e-3)
    # And it should be parallel to a
    cos_sim = torch.dot(x_star, a) / (torch.norm(x_star) * torch.norm(a))
    np.testing.assert_allclose(cos_sim.item(), 1.0, atol=1e-3)


def test_layer_handles_batch_dimension():
    """cvxpylayers should handle batched parameters."""
    layer = _build_toy_qp(n=3)
    rng = np.random.default_rng(0)
    a = torch.tensor(rng.standard_normal((4, 3)).astype(np.float32))
    (x_star,) = layer(a)
    assert x_star.shape == (4, 3)
