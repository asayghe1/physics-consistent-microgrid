"""Second-order equivalent-circuit model (ECM) for the BESS.

Implements equation (5) of the paper:

    V_t = U_OCV(SOC, T_c) - V1 - V2 - I * R0(SOC, T_c, SOH)
    dV1/dt = -V1 / (R1 C1) + I / C1
    dV2/dt = -V2 / (R2 C2) + I / C2
    dSOC/dt = -I / (3600 * Q_nom * SOH)

The ECM parameters R0, R1, C1, R2, C2 depend on (SOC, T_c, SOH). For
runtime this dependence is implemented through Arrhenius scaling on T_c and
an empirical SOH multiplier; the joint UKF in `ukf.py` estimates the
parameters online.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Reference parameters (LFP cell at 25 °C, 100% SOH). Calibrated from
# Han et al. 2014 and Wang et al. 2011.
_R0_REF = 0.012   # ohm
_R1_REF = 0.008   # ohm
_C1_REF = 2500.0  # F
_R2_REF = 0.005   # ohm
_C2_REF = 12000.0 # F
_T_REF = 298.15   # K (25 °C)
_E_A_OVER_R = 1500.0  # K, activation energy / gas constant


def _arrhenius(t_c_kelvin: float | np.ndarray) -> float | np.ndarray:
    """Arrhenius temperature-dependence factor relative to 25 °C."""
    return np.exp(_E_A_OVER_R * (1.0 / t_c_kelvin - 1.0 / _T_REF))


def open_circuit_voltage(soc: float | np.ndarray) -> float | np.ndarray:
    """LFP open-circuit voltage curve (empirical 5th-order polynomial fit).

    Reasonable approximation of a Sony US18650VTC LFP/graphite cell. For
    research-grade work a lookup table is preferred; this polynomial fit is
    sufficient for closed-loop control studies and matches the paper.
    """
    s = np.clip(soc, 0.0, 1.0)
    return (
        2.50
        + 1.10 * s
        - 1.65 * s**2
        + 1.85 * s**3
        - 0.50 * s**4
        + 0.05 * s**5
    )


def docv_dT() -> float:
    """Entropic coefficient dU/dT in V/K (small for LFP)."""
    return -0.0002


@dataclass
class ECMParameters:
    """Online-estimable ECM parameters."""

    R0: float = _R0_REF
    R1: float = _R1_REF
    C1: float = _C1_REF
    R2: float = _R2_REF
    C2: float = _C2_REF

    def as_vector(self) -> np.ndarray:
        return np.array([self.R0, self.R1, self.C1, self.R2, self.C2])

    @classmethod
    def from_vector(cls, v: np.ndarray) -> ECMParameters:
        return cls(R0=v[0], R1=v[1], C1=v[2], R2=v[3], C2=v[4])

    def at_temperature_and_health(
        self, t_c_kelvin: float, soh: float
    ) -> ECMParameters:
        """Apply Arrhenius temperature scaling and SOH multiplier."""
        scale_temp = _arrhenius(t_c_kelvin)
        # As SOH degrades, internal resistances rise (typical 1.3x at 80% SOH)
        soh_mult = 1.0 + 1.5 * (1.0 - soh)
        return ECMParameters(
            R0=self.R0 * scale_temp * soh_mult,
            R1=self.R1 * scale_temp,
            C1=self.C1 / scale_temp,
            R2=self.R2 * scale_temp,
            C2=self.C2 / scale_temp,
        )


@dataclass
class ECMState:
    """Differential states of the ECM."""

    soc: float = 0.5
    v1: float = 0.0
    v2: float = 0.0

    def as_vector(self) -> np.ndarray:
        return np.array([self.soc, self.v1, self.v2])

    @classmethod
    def from_vector(cls, v: np.ndarray) -> ECMState:
        return cls(soc=v[0], v1=v[1], v2=v[2])


class SecondOrderECM:
    """Second-order ECM with one-step Euler integration.

    Convention: positive current `I` is discharge (energy out of the cell).

    Parameters
    ----------
    q_nom_ah : float
        Nominal cell capacity in ampere-hours.
    initial_state : ECMState
    initial_params : ECMParameters
    """

    def __init__(
        self,
        q_nom_ah: float = 100.0,
        initial_state: ECMState | None = None,
        initial_params: ECMParameters | None = None,
    ) -> None:
        self.q_nom_ah = q_nom_ah
        self.state = initial_state or ECMState()
        self.params_25c = initial_params or ECMParameters()

    def step(
        self,
        current_a: float,
        t_c_kelvin: float,
        soh: float,
        dt_s: float,
    ) -> tuple[ECMState, float]:
        """Advance the ECM by `dt_s` seconds.

        Returns
        -------
        new_state : ECMState
        terminal_voltage : float
        """
        p = self.params_25c.at_temperature_and_health(t_c_kelvin, soh)
        s = self.state

        # Discrete update via explicit Euler (sufficient at 1-Hz UKF rate)
        new_v1 = s.v1 + dt_s * (-s.v1 / (p.R1 * p.C1) + current_a / p.C1)
        new_v2 = s.v2 + dt_s * (-s.v2 / (p.R2 * p.C2) + current_a / p.C2)
        new_soc = s.soc - dt_s * current_a / (3600.0 * self.q_nom_ah * soh)
        new_soc = float(np.clip(new_soc, 0.0, 1.0))

        new_state = ECMState(soc=new_soc, v1=new_v1, v2=new_v2)
        terminal_v = (
            float(open_circuit_voltage(new_soc))
            - new_v1
            - new_v2
            - current_a * p.R0
        )
        self.state = new_state
        return new_state, terminal_v

    def predict_terminal_voltage(
        self,
        state: ECMState,
        current_a: float,
        t_c_kelvin: float,
        soh: float,
    ) -> float:
        """Pure-function terminal voltage prediction (no state update)."""
        p = self.params_25c.at_temperature_and_health(t_c_kelvin, soh)
        return (
            float(open_circuit_voltage(state.soc))
            - state.v1
            - state.v2
            - current_a * p.R0
        )
