"""Coupled cycle/calendar aging for LFP cells.

Implements equations (7)-(10) of the paper:

    dQ_loss/dt = k_cyc |I|^β1 DOD^β2 exp(-Ea/RT_c)              (cycle)
                + k_cal exp(-Ea/RT_c) f_cal(V_avg)              (calendar)
    dR0/dt    = k_R dQ_loss / Q_nom
    SOH        = 1 - Q_loss / Q_nom

Stress factors and rate constants are calibrated to LFP/graphite cells from
Wang et al. 2011 and Han et al. 2014. RUL prediction extrapolates the ODE
forward under the policy's empirical duty-cycle distribution (see
`predict_rul`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# Default rate constants (LFP, calibrated to Wang 2011 cycle data)
_K_CYC = 1.5e-7
_K_CAL = 5.0e-9
_BETA_1 = 0.55  # current-magnitude exponent
_BETA_2 = 0.87  # depth-of-discharge exponent
_E_A_OVER_R = 1500.0  # K
_T_REF = 298.15

# End-of-life: 80% of nominal capacity by industry convention
SOH_EOL: float = 0.80


@dataclass
class AgingState:
    """Aggregated aging state."""

    q_loss_ah: float = 0.0      # cumulative capacity loss
    soh: float = 1.0            # = 1 - q_loss / q_nom
    delta_r0: float = 0.0       # internal-resistance growth in ohms

    def as_vector(self) -> np.ndarray:
        return np.array([self.q_loss_ah, self.soh, self.delta_r0])


def _f_calendar(v_avg: float) -> float:
    """Calendar-aging voltage stress factor (Wang 2011 fit)."""
    # Higher mean voltage accelerates calendar aging; reference at 3.6 V
    return float(np.exp(0.85 * (v_avg - 3.6)))


class CoupledAgingModel:
    """Cycle + calendar aging with Arrhenius temperature dependence.

    Parameters
    ----------
    q_nom_ah : float
        Nominal cell capacity in ampere-hours.
    k_resistance_growth : float
        Coupling factor: `dR0 = k_resistance_growth * dQ_loss / Q_nom`.
    """

    def __init__(
        self,
        q_nom_ah: float = 100.0,
        k_resistance_growth: float = 0.05,
    ) -> None:
        self.q_nom_ah = q_nom_ah
        self.k_R = k_resistance_growth
        self.state = AgingState()

    def step(
        self,
        current_a: float,
        dod: float,
        t_core_k: float,
        v_avg: float,
        dt_s: float,
    ) -> AgingState:
        """Integrate the aging ODE one step.

        Parameters
        ----------
        current_a : float
            Instantaneous cell current in amperes (sign-agnostic; we use |I|).
        dod : float
            Depth of discharge of the most recent cycle in [0, 1].
        t_core_k : float
            Core temperature in K.
        v_avg : float
            Time-averaged terminal voltage over the recent window in volts.
        dt_s : float
            Step length in seconds.
        """
        arrh = float(np.exp(-_E_A_OVER_R * (1.0 / t_core_k - 1.0 / _T_REF)))
        cycle = _K_CYC * abs(current_a) ** _BETA_1 * max(dod, 1e-3) ** _BETA_2 * arrh
        cal = _K_CAL * arrh * _f_calendar(v_avg)
        dq = (cycle + cal) * dt_s

        new_q_loss = self.state.q_loss_ah + dq
        new_soh = 1.0 - new_q_loss / self.q_nom_ah
        new_dr0 = self.state.delta_r0 + self.k_R * dq / self.q_nom_ah

        self.state = AgingState(
            q_loss_ah=new_q_loss, soh=float(new_soh), delta_r0=new_dr0
        )
        return self.state

    def monetized_degradation_rate(
        self, current_a: float, dod: float, t_core_k: float, v_avg: float,
        replacement_cost_per_kwh: float = 200.0,
        nominal_kwh: float = 200.0,
    ) -> float:
        """Eq. (9): monetized degradation in $/s.

        D_batt = C_repl * dQ_loss/dt / [(1 - SOH_EOL) * Q_nom]
        """
        arrh = float(np.exp(-_E_A_OVER_R * (1.0 / t_core_k - 1.0 / _T_REF)))
        dq_dt = (
            _K_CYC * abs(current_a) ** _BETA_1 * max(dod, 1e-3) ** _BETA_2 * arrh
            + _K_CAL * arrh * _f_calendar(v_avg)
        )
        c_repl_total = replacement_cost_per_kwh * nominal_kwh
        return c_repl_total * dq_dt / ((1.0 - SOH_EOL) * self.q_nom_ah)

    def predict_rul(
        self,
        avg_current_a: float,
        avg_dod: float,
        avg_t_core_k: float,
        avg_v: float,
    ) -> float:
        """Predict remaining useful life in seconds, eq. (10).

        Extrapolates the aging rate at the current duty cycle until SOH
        reaches `SOH_EOL`. Returns infinity if the rate is non-positive.

        WARNING: this is an extrapolation under stationary duty-cycle
        assumption. For long horizons the result has compounding uncertainty.
        Report alongside a confidence band from Monte-Carlo over duty cycles.
        """
        arrh = float(np.exp(-_E_A_OVER_R * (1.0 / avg_t_core_k - 1.0 / _T_REF)))
        dq_dt = (
            _K_CYC * abs(avg_current_a) ** _BETA_1 * max(avg_dod, 1e-3) ** _BETA_2 * arrh
            + _K_CAL * arrh * _f_calendar(avg_v)
        )
        if dq_dt <= 0.0:
            return float("inf")
        q_remaining = (self.state.soh - SOH_EOL) * self.q_nom_ah
        if q_remaining <= 0.0:
            return 0.0
        return q_remaining / dq_dt
