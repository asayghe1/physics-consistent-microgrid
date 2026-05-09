"""Two-state core/surface thermal model.

Implements equation (6) of the paper:

    C_c dT_c/dt = I^2 R0 + |I| T_c dU/dT - (T_c - T_s) / R_cs
    C_s dT_s/dt = (T_c - T_s) / R_cs - (T_s - T_a) / R_sa

where the first term in dT_c/dt is ohmic heating, the second is the entropic
heating term (small but non-negligible for LFP), and the remaining terms are
conduction (core->surface) and convection (surface->ambient).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pcrl_microgrid.battery.ecm import docv_dT


@dataclass
class ThermalState:
    """Battery thermal state in Kelvin."""

    t_core_k: float = 298.15
    t_surface_k: float = 298.15

    def as_vector(self) -> np.ndarray:
        return np.array([self.t_core_k, self.t_surface_k])

    @classmethod
    def from_vector(cls, v: np.ndarray) -> ThermalState:
        return cls(t_core_k=v[0], t_surface_k=v[1])


class TwoStateThermalModel:
    """Two-state core/surface lumped thermal model.

    Parameters
    ----------
    c_core : float
        Core thermal capacitance in J/K.
    c_surface : float
        Surface thermal capacitance in J/K.
    r_cs : float
        Core-to-surface conduction resistance in K/W.
    r_sa : float
        Surface-to-ambient convection resistance in K/W.
    initial : ThermalState
    """

    def __init__(
        self,
        c_core: float = 240.0,
        c_surface: float = 80.0,
        r_cs: float = 1.5,
        r_sa: float = 5.0,
        initial: ThermalState | None = None,
    ) -> None:
        self.c_core = c_core
        self.c_surface = c_surface
        self.r_cs = r_cs
        self.r_sa = r_sa
        self.state = initial or ThermalState()

    def step(
        self,
        current_a: float,
        r0_ohm: float,
        t_ambient_k: float,
        dt_s: float,
    ) -> ThermalState:
        """Advance the thermal model by `dt_s` seconds (explicit Euler)."""
        s = self.state
        ohmic = current_a**2 * r0_ohm  # always non-negative
        entropic = abs(current_a) * s.t_core_k * docv_dT()
        q_core = ohmic + entropic
        q_cs = (s.t_core_k - s.t_surface_k) / self.r_cs
        q_sa = (s.t_surface_k - t_ambient_k) / self.r_sa

        new_t_core = s.t_core_k + dt_s * (q_core - q_cs) / self.c_core
        new_t_surface = (
            s.t_surface_k + dt_s * (q_cs - q_sa) / self.c_surface
        )

        # Physical clipping: cell temperature cannot exceed safe-operating bounds
        new_t_core = float(np.clip(new_t_core, 233.15, 343.15))   # -40 to 70 °C
        new_t_surface = float(np.clip(new_t_surface, 233.15, 343.15))

        self.state = ThermalState(t_core_k=new_t_core, t_surface_k=new_t_surface)
        return self.state
