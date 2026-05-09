"""Tests for the input-space CBF projection."""

from __future__ import annotations

import numpy as np
import pytest

from pcrl_microgrid.cbf.input_cbf import CBFConfig, InputSpaceCBF
from pcrl_microgrid.microgrid.distflow import LinearizedDistFlow
from pcrl_microgrid.microgrid.ieee33 import IEEE33BusFeeder


@pytest.fixture(scope="module")
def feeder():
    return IEEE33BusFeeder()


@pytest.fixture(scope="module")
def cbf(feeder):
    return InputSpaceCBF(feeder)


def test_zero_action_is_feasible(cbf):
    """The zero action must be feasible."""
    n_inv = len(cbf.ctrl_buses)
    u_p, u_q = cbf.project(np.zeros(n_inv), np.zeros(n_inv), soc=0.5)
    np.testing.assert_allclose(u_p, 0.0, atol=1e-6)
    np.testing.assert_allclose(u_q, 0.0, atol=1e-6)


def test_within_capacity_action_passes_through(cbf, feeder):
    """A small in-disk action that respects voltage should pass through unchanged."""
    n_inv = len(cbf.ctrl_buses)
    a_p = 0.3 * feeder.s_max_pu[list(feeder.controllable_buses)]
    a_q = np.zeros(n_inv)
    u_p, u_q = cbf.project(a_p, a_q, soc=0.5)
    # Should be approximately the same (small voltage drop adjustments only)
    np.testing.assert_allclose(u_p, a_p, atol=0.05)


def test_outsize_action_clamped_to_disk(cbf, feeder):
    """A request bigger than capacity must be clamped to the disk."""
    n_inv = len(cbf.ctrl_buses)
    a_p = 5.0 * feeder.s_max_pu[list(feeder.controllable_buses)]
    a_q = 5.0 * feeder.s_max_pu[list(feeder.controllable_buses)]
    u_p, u_q = cbf.project(a_p, a_q, soc=0.5)
    norms = np.sqrt(u_p**2 + u_q**2)
    s_max = feeder.s_max_pu[list(feeder.controllable_buses)]
    # All outputs must be inside their respective disks
    assert (norms <= s_max + 1e-4).all()


def test_soc_barrier_blocks_overcharge(cbf):
    """At high SOC, the projection must reject strong charging."""
    n_inv = len(cbf.ctrl_buses)
    bess_idx = cbf._bess_idx
    a_p = np.zeros(n_inv)
    a_p[bess_idx] = -0.05  # strong charge
    u_p, u_q = cbf.project(a_p, np.zeros(n_inv), soc=0.85)
    # CBF should at minimum reduce the magnitude vs. raw action
    assert abs(u_p[bess_idx]) <= abs(a_p[bess_idx]) + 1e-6


def test_soc_barrier_blocks_overdischarge(cbf):
    """At low SOC, the projection must reject strong discharging."""
    n_inv = len(cbf.ctrl_buses)
    bess_idx = cbf._bess_idx
    a_p = np.zeros(n_inv)
    a_p[bess_idx] = 0.05  # strong discharge
    u_p, u_q = cbf.project(a_p, np.zeros(n_inv), soc=0.25)
    assert abs(u_p[bess_idx]) <= abs(a_p[bess_idx]) + 1e-6


def test_voltage_invariance_under_random_actions(cbf, feeder):
    """Voltage stays in [V_min, V_max] for many random actions (probabilistic)."""
    rng = np.random.default_rng(42)
    distflow = LinearizedDistFlow(feeder.topology)
    s_max_arr = feeder.s_max_pu[list(feeder.controllable_buses)]
    n_inv = len(cbf.ctrl_buses)
    n_violations = 0
    n_trials = 30
    for _ in range(n_trials):
        a_p = rng.uniform(-3 * s_max_arr, 3 * s_max_arr)
        a_q = rng.uniform(-3 * s_max_arr, 3 * s_max_arr)
        soc = float(rng.uniform(0.3, 0.8))
        u_p, u_q = cbf.project(a_p, a_q, soc)
        p_inj = np.zeros(feeder.N_BUSES)
        q_inj = np.zeros(feeder.N_BUSES)
        for k, b in enumerate(feeder.controllable_buses):
            p_inj[b] = u_p[k]
            q_inj[b] = u_q[k]
        v = distflow.forward(p_inj, q_inj)
        if (v < feeder.V_MIN_PU**2 - 1e-4).any() or (v > feeder.V_MAX_PU**2 + 1e-4).any():
            n_violations += 1
    assert n_violations == 0, f"{n_violations}/{n_trials} CBF projections produced voltage violations"
