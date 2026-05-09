"""Linearized DistFlow on a radial feeder.

The full DistFlow recursion of Baran & Wu (1989) reads, in lifted variables
`v_i = V_i^2`, `ell_ij = |I_ij|^2`:

    P_ij = p_j + sum_{k: (j,k) in E} P_jk + r_ij * ell_ij           (1a)
    Q_ij = q_j + sum_{k: (j,k) in E} Q_jk + x_ij * ell_ij           (1b)
    v_j  = v_i - 2(r_ij P_ij + x_ij Q_ij) + (r_ij^2 + x_ij^2) ell   (1c)
    ell_ij * v_i = P_ij^2 + Q_ij^2                                  (1d)

The linearized form drops the quadratic loss term `(r_ij^2 + x_ij^2) ell`
and the angle-related coupling. We retain (1a)-(1c) without the loss term;
this is the form embedded in the SMPC and used as the policy regularizer
(eq. (2) in the paper).

For the input-space CBF we additionally need the closed-form sensitivity

    v(u) = 1 * v0 + 2 R p(u) + 2 X q(u)                              (20)

where R and X are the augmented impedance matrices defined by

    R[i, j] = sum_{(a,b) in path(0->i) cap path(0->j)} r_{ab}
    X[i, j] = sum_{(a,b) in path(0->i) cap path(0->j)} x_{ab}

(Turitsyn et al., 2011). We assemble R and X by topological sort.
"""

from __future__ import annotations

import numpy as np

from pcrl_microgrid.microgrid.topology import RadialTopology


def _path_to_root(topology: RadialTopology, bus: int) -> list[int]:
    """Return the list of branch indices on the path from `bus` up to PCC."""
    path = []
    j = bus
    while topology.parent[j] >= 0:
        i = topology.parent[j]
        path.append(topology.branch_index[(i, j)])
        j = i
    return path


def voltage_sensitivity(topology: RadialTopology) -> tuple[np.ndarray, np.ndarray]:
    """Build the augmented impedance matrices R, X.

    For a radial feeder, `v_i = v_0 + 2 sum_j R[i, j] p_j + 2 sum_j X[i, j] q_j`
    where the sum is over all buses j and (R, X) capture the shared-path
    impedance from PCC.

    Returns
    -------
    R, X : np.ndarray of shape (n_buses, n_buses)
        Symmetric positive-semi-definite augmented impedance matrices in p.u.
    """
    n = topology.n_buses
    r = topology.r_vec()
    x = topology.x_vec()

    R = np.zeros((n, n))
    X = np.zeros((n, n))

    # Precompute paths
    paths = [set(_path_to_root(topology, i)) for i in range(n)]

    for i in range(n):
        for j in range(n):
            shared = paths[i] & paths[j]
            if shared:
                R[i, j] = r[list(shared)].sum()
                X[i, j] = x[list(shared)].sum()

    return R, X


def distflow_residual(
    topology: RadialTopology,
    v: np.ndarray,
    p_inj: np.ndarray,
    q_inj: np.ndarray,
    v0: float = 1.0,
) -> np.ndarray:
    """Compute the linearized DistFlow residual.

    Given measured/estimated bus voltages `v` (squared p.u.) and net active
    and reactive injections `p_inj`, `q_inj` (p.u., load convention so `p > 0`
    means generation exceeds load), return the residual

        r_v = v - (1*v0 + 2 R p + 2 X q)

    A small residual indicates the voltages are consistent with the injections
    under the linearized DistFlow approximation. Large residuals indicate
    either modeling error or measurement compromise (the paper uses this as a
    cyber-attack signature).

    Parameters
    ----------
    topology : RadialTopology
    v : np.ndarray of shape (n_buses,)
        Squared bus voltage magnitudes in p.u.
    p_inj, q_inj : np.ndarray of shape (n_buses,)
        Net active / reactive injections in p.u.
    v0 : float
        PCC voltage (squared p.u.), default 1.0.
    """
    R, X = voltage_sensitivity(topology)
    v_predicted = v0 + 2.0 * R @ p_inj + 2.0 * X @ q_inj
    return v - v_predicted


class LinearizedDistFlow:
    """Cached linearized DistFlow object.

    Builds R, X once at construction so subsequent forward / residual evaluations
    are cheap matrix-vector products.
    """

    def __init__(self, topology: RadialTopology, v0: float = 1.0) -> None:
        self.topology = topology
        self.v0 = v0
        self.R, self.X = voltage_sensitivity(topology)

    def forward(self, p_inj: np.ndarray, q_inj: np.ndarray) -> np.ndarray:
        """Predict squared voltage magnitudes from net injections."""
        return self.v0 + 2.0 * self.R @ p_inj + 2.0 * self.X @ q_inj

    def residual(
        self, v: np.ndarray, p_inj: np.ndarray, q_inj: np.ndarray
    ) -> np.ndarray:
        """Compute the DistFlow residual r_v = v - forward(p, q)."""
        return v - self.forward(p_inj, q_inj)

    def voltage_jacobian_dp(self) -> np.ndarray:
        """Return dv/dp = 2R."""
        return 2.0 * self.R

    def voltage_jacobian_dq(self) -> np.ndarray:
        """Return dv/dq = 2X."""
        return 2.0 * self.X
