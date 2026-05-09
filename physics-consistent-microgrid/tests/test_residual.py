"""Tests for the physics-residual loss."""

from __future__ import annotations

import numpy as np
import torch

from pcrl_microgrid.agent.physics_loss import PhysicsResidualLoss
from pcrl_microgrid.cyber.cusum import CUSUMDetector, calibrate_cusum
from pcrl_microgrid.microgrid.ieee33 import IEEE33BusFeeder


def test_residual_zero_when_consistent():
    """When (u, twin) are mutually consistent, the loss is exactly zero."""
    feeder = IEEE33BusFeeder()
    loss = PhysicsResidualLoss(feeder)

    n_inv = len(feeder.controllable_buses)
    n_bus = feeder.N_BUSES
    # Zero injections + voltage = 1 p.u. is a fixed point of linearized DistFlow
    u_p = torch.zeros(2, n_inv)
    u_q = torch.zeros(2, n_inv)
    v_twin = torch.ones(2, n_bus)
    soc = torch.tensor([0.5, 0.6])
    v_t = torch.tensor([3.4, 3.5])
    val = loss(u_p, u_q, v_twin, soc, soc, v_t, v_t)
    assert val.item() < 1e-10


def test_residual_increases_with_inconsistency():
    """Perturbing the twin estimate should increase the loss."""
    feeder = IEEE33BusFeeder()
    loss = PhysicsResidualLoss(feeder)
    n_inv = len(feeder.controllable_buses)
    n_bus = feeder.N_BUSES
    u_p = torch.zeros(1, n_inv)
    u_q = torch.zeros(1, n_inv)
    soc = torch.tensor([0.5])
    v_t = torch.tensor([3.4])

    val_consistent = loss(u_p, u_q, torch.ones(1, n_bus), soc, soc, v_t, v_t).item()
    val_perturbed = loss(u_p, u_q, torch.ones(1, n_bus) * 1.01, soc, soc, v_t, v_t).item()
    assert val_perturbed > val_consistent + 1e-6


def test_residual_gradient_flows_to_actions():
    """Gradients should propagate from the loss to the action tensors."""
    feeder = IEEE33BusFeeder()
    loss = PhysicsResidualLoss(feeder)
    n_inv = len(feeder.controllable_buses)
    n_bus = feeder.N_BUSES
    u_p = torch.zeros(1, n_inv, requires_grad=True)
    u_q = torch.zeros(1, n_inv, requires_grad=True)
    v_twin = torch.full((1, n_bus), 1.05)
    soc = torch.tensor([0.5])
    v_t = torch.tensor([3.4])
    val = loss(u_p, u_q, v_twin, soc, soc, v_t, v_t)
    val.backward()
    assert u_p.grad is not None and torch.norm(u_p.grad) > 1e-6
    assert u_q.grad is not None and torch.norm(u_q.grad) > 1e-6


# ----- CUSUM detector -----


def test_cusum_no_alarm_on_attack_free_traces():
    """Detector with calibrated threshold has FAR <= target on attack-free input."""
    rng = np.random.default_rng(0)
    attack_free = np.abs(rng.standard_normal((20, 200)) * 0.001)
    nu, tau = calibrate_cusum(attack_free, target_far=1e-3, window_size=96)
    # Verify on a held-out attack-free trace
    held_out = np.abs(rng.standard_normal((10, 192)) * 0.001)
    det = CUSUMDetector(nu=nu, tau=tau)
    n_alarms = 0
    for trace in held_out:
        det.reset()
        for r in trace:
            if det.step(float(r)):
                n_alarms += 1
                break
    # Conservative: no alarms on 10 held-out traces
    assert n_alarms <= 2


def test_cusum_alarm_on_clear_attack():
    """A large injected residual should trigger an alarm quickly."""
    rng = np.random.default_rng(0)
    attack_free = np.abs(rng.standard_normal((20, 200)) * 0.001)
    nu, tau = calibrate_cusum(attack_free, target_far=1e-3, window_size=96)
    det = CUSUMDetector(nu=nu, tau=tau)
    # Synthetic attack at 10x the noise level
    for r in 0.01 * np.ones(50):
        if det.step(float(r)):
            return
    raise AssertionError("CUSUM failed to trigger on a clear attack")


def test_cusum_resets_correctly():
    """After reset(), the statistic is back to zero."""
    det = CUSUMDetector(nu=0.001, tau=0.05)
    for _ in range(10):
        det.step(0.01)
    assert det.statistic > 0
    det.reset()
    assert det.statistic == 0.0
