"""IEEE 33-bus distribution test feeder (Baran & Wu 1989).

Line and load data reproduced from:

    M. E. Baran and F. F. Wu, "Network reconfiguration in distribution
    systems for loss reduction and load balancing," IEEE Trans. Power Del.,
    vol. 4, no. 2, pp. 1401–1407, 1989.

Base values: 12.66 kV, 10 MVA. The feeder is a single radial branch with
laterals; we modify it for the paper by adding two PV systems (buses 8, 22),
one wind turbine (bus 18), one BESS (bus 14), and an EV cluster (bus 25).
"""

from __future__ import annotations

import numpy as np

from pcrl_microgrid.microgrid.topology import RadialTopology

# Per-unit base
V_BASE_KV = 12.66
S_BASE_MVA = 10.0
Z_BASE = (V_BASE_KV**2) / S_BASE_MVA

# Branch table: (from_bus, to_bus, r_ohm, x_ohm)
# 32 branches connecting 33 buses (0-indexed; original paper used 1-indexed)
_BRANCHES_OHM: list[tuple[int, int, float, float]] = [
    (0, 1, 0.0922, 0.0470),
    (1, 2, 0.4930, 0.2511),
    (2, 3, 0.3660, 0.1864),
    (3, 4, 0.3811, 0.1941),
    (4, 5, 0.8190, 0.7070),
    (5, 6, 0.1872, 0.6188),
    (6, 7, 0.7114, 0.2351),
    (7, 8, 1.0300, 0.7400),
    (8, 9, 1.0440, 0.7400),
    (9, 10, 0.1966, 0.0650),
    (10, 11, 0.3744, 0.1238),
    (11, 12, 1.4680, 1.1550),
    (12, 13, 0.5416, 0.7129),
    (13, 14, 0.5910, 0.5260),
    (14, 15, 0.7463, 0.5450),
    (15, 16, 1.2890, 1.7210),
    (16, 17, 0.7320, 0.5740),
    (1, 18, 0.1640, 0.1565),
    (18, 19, 1.5042, 1.3554),
    (19, 20, 0.4095, 0.4784),
    (20, 21, 0.7089, 0.9373),
    (2, 22, 0.4512, 0.3083),
    (22, 23, 0.8980, 0.7091),
    (23, 24, 0.8960, 0.7011),
    (5, 25, 0.2030, 0.1034),
    (25, 26, 0.2842, 0.1447),
    (26, 27, 1.0590, 0.9337),
    (27, 28, 0.8042, 0.7006),
    (28, 29, 0.5075, 0.2585),
    (29, 30, 0.9744, 0.9630),
    (30, 31, 0.3105, 0.3619),
    (31, 32, 0.3410, 0.5302),
]

# Load table: (bus, P_kW, Q_kVAr) for the standard loading case
_LOADS_KW: list[tuple[int, float, float]] = [
    (1, 100.0, 60.0), (2, 90.0, 40.0), (3, 120.0, 80.0), (4, 60.0, 30.0),
    (5, 60.0, 20.0), (6, 200.0, 100.0), (7, 200.0, 100.0), (8, 60.0, 20.0),
    (9, 60.0, 20.0), (10, 45.0, 30.0), (11, 60.0, 35.0), (12, 60.0, 35.0),
    (13, 120.0, 80.0), (14, 60.0, 10.0), (15, 60.0, 20.0), (16, 60.0, 20.0),
    (17, 90.0, 40.0), (18, 90.0, 40.0), (19, 90.0, 40.0), (20, 90.0, 40.0),
    (21, 90.0, 40.0), (22, 90.0, 50.0), (23, 420.0, 200.0), (24, 420.0, 200.0),
    (25, 60.0, 25.0), (26, 60.0, 25.0), (27, 60.0, 20.0), (28, 120.0, 70.0),
    (29, 200.0, 600.0), (30, 150.0, 70.0), (31, 210.0, 100.0), (32, 60.0, 40.0),
]


class IEEE33BusFeeder:
    """Modified IEEE 33-bus feeder used in the paper.

    DER placements:
        - PV at bus 8  (50 kW)
        - PV at bus 22 (50 kW)
        - Wind at bus 18 (50 kW)
        - BESS at bus 14 (200 kWh / 100 kW)
        - EV cluster at bus 25 (100 kW peak)

    All electrical quantities are in per-unit on the (12.66 kV, 10 MVA) base
    unless explicitly suffixed otherwise.
    """

    N_BUSES: int = 33
    PV_BUSES: tuple[int, ...] = (8, 22)
    WIND_BUSES: tuple[int, ...] = (18,)
    BESS_BUSES: tuple[int, ...] = (14,)
    EV_BUSES: tuple[int, ...] = (25,)

    PV_CAPACITY_KW: float = 50.0
    WIND_CAPACITY_KW: float = 50.0
    BESS_POWER_KW: float = 100.0
    BESS_ENERGY_KWH: float = 200.0

    V_MIN_PU: float = 0.95
    V_MAX_PU: float = 1.05

    def __init__(self) -> None:
        # Convert ohms to per-unit
        self.topology = RadialTopology(
            n_buses=self.N_BUSES,
            branches=[
                (i, j, r / Z_BASE, x / Z_BASE) for (i, j, r, x) in _BRANCHES_OHM
            ],
        )

        # Convert loads to per-unit
        self.p_load_pu = np.zeros(self.N_BUSES)
        self.q_load_pu = np.zeros(self.N_BUSES)
        for bus, p_kw, q_kvar in _LOADS_KW:
            self.p_load_pu[bus] = p_kw / 1000.0 / S_BASE_MVA
            self.q_load_pu[bus] = q_kvar / 1000.0 / S_BASE_MVA

        # Inverter capacity per controllable bus, per-unit
        self.s_max_pu = np.zeros(self.N_BUSES)
        for b in self.PV_BUSES:
            self.s_max_pu[b] = self.PV_CAPACITY_KW / 1000.0 / S_BASE_MVA
        for b in self.WIND_BUSES:
            self.s_max_pu[b] = self.WIND_CAPACITY_KW / 1000.0 / S_BASE_MVA
        for b in self.BESS_BUSES:
            self.s_max_pu[b] = self.BESS_POWER_KW / 1000.0 / S_BASE_MVA

    @property
    def controllable_buses(self) -> tuple[int, ...]:
        """All buses with controllable inverter setpoints."""
        return self.PV_BUSES + self.WIND_BUSES + self.BESS_BUSES

    def total_load_kw(self) -> float:
        """Total active load in kW (for sanity-check printouts)."""
        return float(self.p_load_pu.sum() * S_BASE_MVA * 1000.0)
