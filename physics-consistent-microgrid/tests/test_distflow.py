"""Tests for the linearized DistFlow model on the IEEE 33-bus feeder."""

from __future__ import annotations

import numpy as np
import pytest

from pcrl_microgrid.microgrid.distflow import (
    LinearizedDistFlow,
    distflow_residual,
    voltage_sensitivity,
)
from pcrl_microgrid.microgrid.ieee33 import IEEE33BusFeeder
from pcrl_microgrid.microgrid.topology import RadialTopology


def test_ieee33_has_correct_dimensions():
    """IEEE 33-bus feeder has 33 buses and 32 branches."""
    f = IEEE33BusFeeder()
    assert f.topology.n_buses == 33
    assert f.topology.n_branches == 32


def test_topology_is_a_tree():
    """Every non-root bus has exactly one parent."""
    f = IEEE33BusFeeder()
    assert f.topology.parent[0] == -1  # PCC has no parent
    for j in range(1, f.topology.n_buses):
        assert f.topology.parent[j] != -1


def test_voltage_sensitivity_symmetric():
    """The augmented impedance matrices R, X are symmetric."""
    f = IEEE33BusFeeder()
    R, X = voltage_sensitivity(f.topology)
    np.testing.assert_allclose(R, R.T, atol=1e-12)
    np.testing.assert_allclose(X, X.T, atol=1e-12)


def test_voltage_sensitivity_psd():
    """R and X are positive semi-definite."""
    f = IEEE33BusFeeder()
    R, X = voltage_sensitivity(f.topology)
    eig_R = np.linalg.eigvalsh(R)
    eig_X = np.linalg.eigvalsh(X)
    assert eig_R.min() > -1e-8
    assert eig_X.min() > -1e-8


def test_distflow_zero_injection_gives_v0():
    """With zero net injections, voltage equals v0 everywhere."""
    f = IEEE33BusFeeder()
    df = LinearizedDistFlow(f.topology, v0=1.0)
    p = np.zeros(f.N_BUSES)
    q = np.zeros(f.N_BUSES)
    v = df.forward(p, q)
    np.testing.assert_allclose(v, 1.0, atol=1e-12)


def test_distflow_residual_zero_at_consistent_state():
    """If v matches the forward prediction, the residual is zero."""
    f = IEEE33BusFeeder()
    df = LinearizedDistFlow(f.topology)
    rng = np.random.default_rng(0)
    p = rng.standard_normal(f.N_BUSES) * 0.001
    q = rng.standard_normal(f.N_BUSES) * 0.001
    v = df.forward(p, q)
    r = df.residual(v, p, q)
    np.testing.assert_allclose(r, 0.0, atol=1e-12)


def test_distflow_residual_detects_inconsistency():
    """If we perturb v, the residual reflects the perturbation."""
    f = IEEE33BusFeeder()
    df = LinearizedDistFlow(f.topology)
    rng = np.random.default_rng(0)
    p = rng.standard_normal(f.N_BUSES) * 0.001
    q = rng.standard_normal(f.N_BUSES) * 0.001
    v = df.forward(p, q)
    delta = rng.standard_normal(f.N_BUSES) * 0.01
    r = df.residual(v + delta, p, q)
    np.testing.assert_allclose(r, delta, atol=1e-10)


def test_simple_two_bus_topology():
    """A 2-bus radial system: v_1 = v_0 + 2*r*p_1 + 2*x*q_1."""
    topo = RadialTopology(n_buses=2, branches=[(0, 1, 0.1, 0.05)])
    df = LinearizedDistFlow(topo, v0=1.0)
    p = np.array([0.0, 0.5])
    q = np.array([0.0, 0.2])
    v = df.forward(p, q)
    expected_v1 = 1.0 + 2 * 0.1 * 0.5 + 2 * 0.05 * 0.2
    np.testing.assert_allclose(v[1], expected_v1, atol=1e-12)


def test_load_total_matches_paper():
    """Total active load in the IEEE 33-bus feeder ≈ 3.715 MW (Baran-Wu standard)."""
    f = IEEE33BusFeeder()
    total_kw = f.total_load_kw()
    # Standard Baran-Wu loading is 3715 kW total
    assert 3700 < total_kw < 3800, f"Got {total_kw} kW; expected ~3715 kW"


def test_rejects_non_radial_topology():
    """Two parents on the same bus should raise."""
    with pytest.raises(ValueError, match="already has parent"):
        RadialTopology(
            n_buses=3,
            branches=[(0, 1, 0.1, 0.05), (0, 2, 0.1, 0.05), (1, 2, 0.1, 0.05)],
        )
