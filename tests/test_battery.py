"""Tests for the battery digital twin."""

from __future__ import annotations

import numpy as np
import pytest

from pcrl_microgrid.battery.aging import SOH_EOL, CoupledAgingModel
from pcrl_microgrid.battery.ecm import (
    ECMParameters,
    ECMState,
    SecondOrderECM,
    open_circuit_voltage,
)
from pcrl_microgrid.battery.thermal import ThermalState, TwoStateThermalModel
from pcrl_microgrid.battery.ukf import JointStateParameterUKF, UKFConfig


# ----- ECM -----


def test_ocv_monotonic_in_soc():
    """OCV should be (mostly) monotonically increasing in SOC."""
    socs = np.linspace(0.0, 1.0, 50)
    ocvs = open_circuit_voltage(socs)
    diffs = np.diff(ocvs)
    # LFP has a flat plateau, so allow small dips, but generally increasing
    assert (diffs > -1e-3).mean() > 0.95


def test_ecm_discharge_lowers_soc():
    """Positive (discharge) current monotonically decreases SOC."""
    ecm = SecondOrderECM(q_nom_ah=100.0, initial_state=ECMState(soc=0.5))
    soc_initial = ecm.state.soc
    for _ in range(100):
        ecm.step(current_a=10.0, t_c_kelvin=298.15, soh=1.0, dt_s=10.0)
    assert ecm.state.soc < soc_initial


def test_ecm_charge_raises_soc():
    """Negative (charge) current monotonically increases SOC."""
    ecm = SecondOrderECM(q_nom_ah=100.0, initial_state=ECMState(soc=0.5))
    soc_initial = ecm.state.soc
    for _ in range(100):
        ecm.step(current_a=-10.0, t_c_kelvin=298.15, soh=1.0, dt_s=10.0)
    assert ecm.state.soc > soc_initial


def test_ecm_soc_clipped_to_unit_interval():
    """SOC must stay in [0, 1] regardless of current."""
    ecm = SecondOrderECM(q_nom_ah=1.0, initial_state=ECMState(soc=0.99))
    for _ in range(1000):
        ecm.step(current_a=-100.0, t_c_kelvin=298.15, soh=1.0, dt_s=10.0)
    assert ecm.state.soc <= 1.0


def test_ecm_terminal_voltage_decreases_with_load_current():
    """For the same SOC, higher discharge current gives lower terminal voltage."""
    ecm = SecondOrderECM(q_nom_ah=100.0, initial_state=ECMState(soc=0.5))
    v_low = ecm.predict_terminal_voltage(ecm.state, current_a=1.0, t_c_kelvin=298.15, soh=1.0)
    v_high = ecm.predict_terminal_voltage(ecm.state, current_a=20.0, t_c_kelvin=298.15, soh=1.0)
    assert v_high < v_low


# ----- Thermal -----


def test_thermal_heating_under_high_current():
    """High current heats the cell."""
    thermal = TwoStateThermalModel()
    t0 = thermal.state.t_core_k
    for _ in range(60):
        thermal.step(current_a=50.0, r0_ohm=0.012, t_ambient_k=298.15, dt_s=1.0)
    assert thermal.state.t_core_k > t0


def test_thermal_cooling_at_zero_current():
    """At zero current, the cell cools toward ambient."""
    thermal = TwoStateThermalModel(
        initial=ThermalState(t_core_k=320.0, t_surface_k=315.0)
    )
    for _ in range(3000):
        thermal.step(current_a=0.0, r0_ohm=0.012, t_ambient_k=298.15, dt_s=10.0)
    # Should approach ambient (with some tolerance)
    assert thermal.state.t_core_k < 305.0


def test_thermal_clipped_to_safe_bounds():
    """Cell temperature must stay within physical safe-operating bounds."""
    thermal = TwoStateThermalModel()
    for _ in range(10000):
        thermal.step(current_a=500.0, r0_ohm=1.0, t_ambient_k=298.15, dt_s=10.0)
    assert 233.15 <= thermal.state.t_core_k <= 343.15


# ----- Aging -----


def test_aging_soh_decreases_monotonically():
    """SOH must decrease over time under non-zero current."""
    aging = CoupledAgingModel()
    for _ in range(1000):
        aging.step(current_a=20.0, dod=0.5, t_core_k=298.15, v_avg=3.4, dt_s=900.0)
    assert aging.state.soh < 1.0


def test_aging_higher_current_faster_fade():
    """Higher C-rate should accelerate aging."""
    a1 = CoupledAgingModel()
    a2 = CoupledAgingModel()
    for _ in range(500):
        a1.step(current_a=5.0, dod=0.3, t_core_k=298.15, v_avg=3.4, dt_s=900.0)
        a2.step(current_a=50.0, dod=0.3, t_core_k=298.15, v_avg=3.4, dt_s=900.0)
    assert a2.state.q_loss_ah > a1.state.q_loss_ah


def test_aging_higher_temp_faster_fade():
    """Arrhenius dependence: higher core temp should fade faster."""
    a_cold = CoupledAgingModel()
    a_hot = CoupledAgingModel()
    for _ in range(500):
        a_cold.step(current_a=20.0, dod=0.3, t_core_k=283.15, v_avg=3.4, dt_s=900.0)
        a_hot.step(current_a=20.0, dod=0.3, t_core_k=313.15, v_avg=3.4, dt_s=900.0)
    assert a_hot.state.q_loss_ah > a_cold.state.q_loss_ah


def test_predict_rul_finite_under_normal_use():
    """Predicted RUL should be a finite positive number under non-zero current."""
    aging = CoupledAgingModel()
    rul = aging.predict_rul(avg_current_a=10.0, avg_dod=0.5, avg_t_core_k=298.15, avg_v=3.4)
    assert 0 < rul < float("inf")


def test_eol_threshold_is_080():
    """End-of-life is by industry convention 80% capacity."""
    assert SOH_EOL == 0.80


# ----- UKF -----


def test_ukf_one_step_consistency():
    """A trivial linear UKF should track a noisy random walk."""

    def proc(x, u, dt):
        return x  # static

    def meas(x):
        return x

    ukf = JointStateParameterUKF(
        process_fn=proc,
        measurement_fn=meas,
        initial_mean=np.array([0.0, 0.0]),
        initial_cov=np.eye(2),
        process_noise=0.01 * np.eye(2),
        measurement_noise=0.1 * np.eye(2),
        config=UKFConfig(),
    )
    rng = np.random.default_rng(0)
    truth = np.array([1.5, -0.5])
    for _ in range(50):
        ukf.predict(np.array([]), dt=1.0)
        ukf.update(truth + 0.1 * rng.standard_normal(2))
    assert np.linalg.norm(ukf.x - truth) < 0.2


def test_ukf_covariance_stays_psd():
    """The error covariance must remain PSD."""
    def proc(x, u, dt):
        return x

    def meas(x):
        return x

    ukf = JointStateParameterUKF(
        process_fn=proc,
        measurement_fn=meas,
        initial_mean=np.zeros(3),
        initial_cov=np.eye(3),
        process_noise=0.01 * np.eye(3),
        measurement_noise=0.1 * np.eye(3),
    )
    rng = np.random.default_rng(0)
    for _ in range(20):
        ukf.predict(np.array([]), dt=1.0)
        ukf.update(rng.standard_normal(3))
        eigvals = np.linalg.eigvalsh(ukf.P)
        assert eigvals.min() > -1e-6
